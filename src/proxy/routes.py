"""FastAPI route handlers."""

import asyncio
import contextlib
import json
import logging
import time
import uuid
from typing import AsyncIterator

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

from .config import (
    Settings, get_settings, load_profile_settings, load_route_system_extra,
    pick_failover_profile, resolve_model_route,
)
from .bare import (
    OFFLINE_SYSTEM,
    apply_outage_tool_policy,
    make_bare,
    parse_keep,
    route_system,
)
from .claude_context_adapter import ClaudeContextAdapter
from .context_runtime import ContextRuntime, PreparedContext, normalized_request_hash
from .context_store import ContextStore, ContextStoreUnavailable
from .context_tokenizer import ContextLimitError, QwenTokenGate
from .external_context import prepare_external_context
from .failover import FAILOVER_STATUSES, FailoverBreaker, service_reachable
from .provider_errors import is_provider_edge_404
from . import compute_lease, mlx_admin, ollama_admin, tier_lock, working_set
from .models import MessagesRequest, TokenCountRequest, MessagesResponse, TokenCountResponse, Usage
from .client import ProviderClient, ProviderError
from .tokens import count_messages
from .translate import build_nim_payload, nim_response_to_anthropic, start_stream_events, stream_openai_to_anthropic
from .optimizations import (
    is_quota_probe, is_title_generation, is_suggestion_mode,
    is_prefix_detection, extract_prefix,
    is_filepath_extraction, extract_filepaths,
)

logger = logging.getLogger(__name__)
router = APIRouter()

_client: ProviderClient | None = None
_claude_context_runtime: ContextRuntime | None = None
_claude_context_runtime_config: tuple[object, ...] | None = None


class _UnavailableContextStore:
    """Let the runtime use its stateless fallback when SQLite cannot open."""

    @staticmethod
    def _raise(*_args, **_kwargs):
        raise ContextStoreUnavailable("private transcript archive is unavailable")

    archive = _raise
    prune_if_needed = _raise
    search = _raise
    segments = _raise
    put_cached_response = _raise
    get_cached_response = _raise


def _context_config(settings: Settings) -> tuple[object, ...]:
    return (
        settings.context_archive_path,
        settings.context_archive_max_bytes,
        settings.context_archive_inactive_days,
        settings.context_tokenizer_executable,
        settings.context_tokenizer_model_path,
        settings.context_response_cache_seconds,
        settings.context_archive_timeout_seconds,
        settings.context_assembly_timeout_seconds,
    )


def _get_claude_context_runtime(settings: Settings) -> ContextRuntime:
    global _claude_context_runtime, _claude_context_runtime_config
    config = _context_config(settings)
    if _claude_context_runtime is not None and _claude_context_runtime_config == config:
        return _claude_context_runtime
    if _claude_context_runtime is not None:
        _claude_context_runtime.close()
    try:
        store = ContextStore(
            settings.context_archive_path,
            max_bytes=settings.context_archive_max_bytes,
            inactive_days=settings.context_archive_inactive_days,
        )
    except ContextStoreUnavailable:
        store = _UnavailableContextStore()
    gate = QwenTokenGate(
        executable=settings.context_tokenizer_executable,
        model_path=settings.context_tokenizer_model_path,
    )
    _claude_context_runtime = ContextRuntime(store, gate, settings)  # type: ignore[arg-type]
    _claude_context_runtime_config = config
    return _claude_context_runtime


def _profile_context_settings(profile: Settings, router_settings: Settings) -> Settings:
    """Carry router-level context controls into a selected local profile."""
    names = (
        "context_virtualization",
        "context_target_input_tokens",
        "context_hard_input_tokens",
        "context_archive_path",
        "context_archive_max_bytes",
        "context_archive_inactive_days",
        "context_response_cache_seconds",
        "context_archive_timeout_seconds",
        "context_assembly_timeout_seconds",
        "context_tokenizer_executable",
        "context_tokenizer_model_path",
    )
    return profile.model_copy(
        update={name: getattr(router_settings, name) for name in names}
    )


async def _prepare_claude_local(
    req: MessagesRequest,
    settings: Settings,
    failed_over: bool,
) -> PreparedContext:
    """Prepare a bounded Claude request after routing has selected local Qwen."""
    if not settings.context_virtualization:
        return PreparedContext(
            payload=req,
            request_hash=normalized_request_hash("claude", req),
            lineage_id=None,
            token_count=count_messages(req.messages, req.system, req.tools),
            used_store=False,
        )
    if failed_over:
        req = apply_outage_tool_policy(req)
    adapter = ClaudeContextAdapter()
    context = adapter.normalize(req)
    runtime = _get_claude_context_runtime(settings)
    estimate = count_messages(req.messages, req.system, req.tools)
    if estimate > settings.context_hard_input_tokens:
        return await runtime.prepare_local(context, adapter, settings)
    runtime.archive_cloud(context)
    return PreparedContext(
        payload=req,
        request_hash=normalized_request_hash(context.client_kind, context.native),
        lineage_id=None,
        token_count=estimate,
        used_store=False,
    )


def _archive_claude_cloud(body: bytes, settings: Settings) -> None:
    """Queue one accepted cloud request without changing the relayed bytes."""
    if not settings.context_virtualization:
        return
    try:
        adapter = ClaudeContextAdapter()
        context = adapter.normalize(MessagesRequest.model_validate_json(body))
        _get_claude_context_runtime(settings).archive_cloud(context)
    except Exception:
        logger.exception("Claude cloud context archive skipped")


def set_provider_client(c: ProviderClient):
    global _client
    _client = c


def get_provider_client() -> ProviderClient:
    if _client is None:
        raise RuntimeError("Provider client not initialised")
    return _client


# ── Hybrid-mode plumbing ─────────────────────────────────────────────────────
# Lazily-built clients for the local profiles MODEL_ROUTES points at, plus a
# raw passthrough client for the real Anthropic API.

_profile_clients: dict[str, ProviderClient] = {}
_upstream_client: httpx.AsyncClient | None = None


async def close_route_clients() -> None:
    """Close the lazily-built hybrid clients at shutdown.

    The profile-mode client is closed by the lifespan; these two pools were
    created on first use and never released, which only mattered while the
    process lived forever — but a restart during a deploy leaked them.
    """
    global _upstream_client
    for client in _profile_clients.values():
        await client.aclose()
    _profile_clients.clear()
    if _upstream_client is not None:
        await _upstream_client.aclose()
        _upstream_client = None


def _get_profile_client(profile: str, psettings: Settings) -> ProviderClient:
    if profile not in _profile_clients:
        _profile_clients[profile] = ProviderClient(psettings)
    return _profile_clients[profile]


def _new_upstream_client(settings: Settings) -> httpx.AsyncClient:
    # connect=30: connect covers DNS + TCP + TLS over a path we do not control.
    # 2026-08-20 a VPN detour (~264ms/hop, high jitter) pushed setup past the
    # old 10s limit 572 times in one evening, each one a user-visible retry
    # banner. Claude Code talking to Anthropic directly just waits out a slow
    # connect, so the router must extend the same tolerance.
    return httpx.AsyncClient(
        base_url=settings.anthropic_upstream,
        timeout=httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=5.0),
    )


def _get_upstream(settings: Settings) -> httpx.AsyncClient:
    global _upstream_client
    if _upstream_client is None:
        _upstream_client = _new_upstream_client(settings)
    return _upstream_client


def _rotate_upstream(
    settings: Settings,
    poisoned: httpx.AsyncClient,
) -> tuple[httpx.AsyncClient, bool]:
    """Replace one exhausted shared pool without racing concurrent requests."""
    global _upstream_client
    if _upstream_client is poisoned:
        _upstream_client = _new_upstream_client(settings)
        return _upstream_client, True
    return _get_upstream(settings), False


# Hop-by-hop / transport headers we must not forward. Note accept-encoding IS
# forwarded (and content-encoding kept on the response): we stream the raw
# upstream bytes, so the encoding headers stay truthful and the client's own
# decompression applies. If the client sent none, we pin identity — otherwise
# httpx injects its own accept-encoding and the client gets unannounced gzip.
_HOP_HEADERS = {
    "host", "content-length", "connection", "keep-alive", "transfer-encoding",
    "te", "upgrade", "proxy-authorization", "proxy-authenticate",
}
_SKIP_RESP_HEADERS = {"content-length", "transfer-encoding", "connection"}
# Additional headers to drop when we hand the client an ALREADY-DECODED body.
# httpx's .aread()/.aiter_bytes() undo content-encoding, so keeping the upstream
# content-encoding would make a gzip-negotiating client try to gunzip plaintext
# and raise "Error -3 while decompressing data: incorrect header check".
# content-length is already stripped above; Starlette recomputes it.
_DECODED_SKIP_HEADERS = _SKIP_RESP_HEADERS | {"content-encoding"}
# The only transport failures safe to replay. A connect or pool failure means
# nothing reached Anthropic, so a second attempt cannot duplicate anything. A
# read, write or protocol error carries no such promise: the request may already
# be on their side, and replaying it can bill and run the turn twice.
_RETRYABLE_PRE_SEND_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
)


def _decoded_relay_headers(uresp: httpx.Response) -> dict[str, str]:
    """Response headers safe to forward alongside an already-decoded body."""
    return {k: v for k, v in uresp.headers.items() if k.lower() not in _DECODED_SKIP_HEADERS}


async def _upstream_send(request: Request, body: bytes, settings: Settings) -> httpx.Response:
    """Open a byte-faithful streaming request against the real Anthropic API
    (auth headers and all) and return it at the headers-received stage."""
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS}
    headers.setdefault("accept-encoding", "identity")
    url = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    upstream = _get_upstream(settings)
    for attempt in range(2):
        ureq = upstream.build_request(request.method, url, content=body, headers=headers)
        try:
            uresp = await upstream.send(ureq, stream=True)
            if uresp.status_code >= 400:
                # The relay is byte-faithful, and the call sites log only that a
                # passthrough happened — so a 500 Anthropic returned looked
                # exactly like a 200 in the log. On 2026-09-03 21:24 a session
                # showed `API Error: 500 Internal server error` and the router
                # had logged `→ passthrough [claude-opus-5] /v1/messages` for
                # it, indistinguishable from the 2,000 turns that worked. One
                # WARNING here makes every relayed error greppable, whichever
                # handler relayed it, without adding a line per healthy turn.
                logger.warning(
                    "upstream %s %s → %d (relayed verbatim)",
                    request.method, url, uresp.status_code,
                )
            return uresp
        except httpx.TransportError as exc:
            if attempt or not isinstance(exc, _RETRYABLE_PRE_SEND_ERRORS):
                raise
            if isinstance(exc, httpx.PoolTimeout):
                poisoned = upstream
                upstream, rotated = _rotate_upstream(settings, poisoned)
                if rotated:
                    logger.warning(
                        "Anthropic connection pool exhausted; rotated pool and retrying once"
                    )
                    await poisoned.aclose()
            else:
                logger.warning(
                    "Anthropic transport failed (%s); retrying once before failover",
                    type(exc).__name__,
                )
    raise RuntimeError("unreachable")


async def _relay_body(uresp: httpx.Response, settings: Settings) -> AsyncIterator[bytes]:
    """Stream the upstream body through, counting a mid-stream death.

    `_try_upstream` only guards up to the headers-received stage. Once headers
    are on the wire the response is committed: FastAPI has sent 200 and the
    client is reading a body, so there is no longer anything to substitute — the
    local model cannot take over a turn the client is already halfway through.
    That part is unavoidable, and the connection still dies.

    What was avoidable is that it died SILENTLY. `aiter_raw()` went straight
    into StreamingResponse, so a transport error inside it escaped to uvicorn,
    whose only answer mid-response is to tear the connection down — rendered by
    Claude Code as `The response stopped arriving. The response above may be
    incomplete.` — and it never reached :meth:`FailoverBreaker.record_failure`.

    That is the same two-part bug `_guarded_passthrough` was written for on
    2026-08-24, one layer further downstream, and it cost a 2026-08-26 23:17
    incident its entire diagnostic trail: the router logged NOTHING for the
    failed turn, because the only code that logs and counts had already
    returned successfully three minutes earlier.

    Counting it matters even though this request is lost. A truncated stream is
    a strong signal that the next request is about to fail the same way, and the
    client retries within seconds; feeding it to the breaker is what lets that
    retry be served locally instead of truncating again. The breaker still
    decides on its own terms — `record_failure` runs the connectivity probe, so
    a stream Anthropic dropped while this host is online relays the failure
    rather than claiming the GPU.

    A client disconnect must NOT be counted: that is `asyncio.CancelledError` /
    `GeneratorExit`, neither of which is an `httpx.TransportError`, so both pass
    through untouched.
    """
    try:
        async for chunk in uresp.aiter_raw():
            yield chunk
    except httpx.TransportError as exc:
        logger.warning(
            "upstream stream died mid-response after %d byte(s) (%s): %s — "
            "headers were already sent, so this turn cannot be failed over",
            uresp.num_bytes_downloaded, type(exc).__name__, exc,
        )
        await _record_failure(get_breaker(settings), type(exc).__name__)
        raise


def _relay_upstream(uresp: httpx.Response, settings: Settings) -> StreamingResponse:
    resp_headers = {k: v for k, v in uresp.headers.items() if k.lower() not in _SKIP_RESP_HEADERS}
    return StreamingResponse(
        _relay_body(uresp, settings),
        status_code=uresp.status_code,
        headers=resp_headers,
        background=BackgroundTask(uresp.aclose),
    )


async def _guarded_passthrough(request: Request, body: bytes, settings: Settings):
    """Forward a request byte-faithfully to the real Anthropic API and stream
    the response back untouched (auth headers, SSE framing and all), catching
    and counting a transport failure instead of raising it.

    Returns the relayed response, or None when upstream could not be reached
    and the caller must decide what to serve instead.

    Guards rather than raises because the plain passthrough this replaces was
    reachable from three handlers that had no `except` around it. A
    ConnectTimeout there escaped as an unhandled ASGI exception, and uvicorn's
    only answer to that mid-response is to tear the client connection down —
    which Claude Code renders as `Connection dropped (ECONNRESET)`, the
    2026-08-24 incident. The client then retried into the same unguarded
    handler, so the banner counted to 10 while the router logged tracebacks
    instead of the one line that says what failed.

    The second half of the bug was quieter and worse: those failures never
    reached :meth:`FailoverBreaker.record_failure`. /v1/messages/count_tokens
    fires on nearly every turn, so during a real outage most of the evidence
    that Anthropic was unreachable was raised and discarded — the breaker
    counted a fraction of the failures and took correspondingly longer to open,
    or never reached the threshold inside its window at all. Recording here is
    evidence-gathering only; the breaker still decides on its own terms, and
    :func:`internet_usable` still has the final say on opening.

    Deliberately does NOT call record_success. Closing the breaker obliges the
    caller to release the local tiers it claimed (see `_try_upstream`), and only
    the /v1/messages path knows how to do that; a bare success here would close
    the breaker and leave a qwen tier resident with nothing to unload it.
    """
    try:
        uresp = await _upstream_send(request, body, settings)
    except httpx.TransportError as e:
        logger.warning("upstream transport failure (%s): %s", type(e).__name__, e)
        await _record_failure(get_breaker(settings), type(e).__name__)
        return None
    return _relay_upstream(uresp, settings)


# ── Cloud→local failover ─────────────────────────────────────────────────────
# One breaker for the process (hybrid mode has a single upstream). Lazily
# built from settings so env overrides apply.

# How long a turn may be held while the breaker decides, on top of the breaker's
# own `min_outage` gate. The grace covers the probe `record_failure` runs plus
# the retry cadence below, so a verdict that lands right on the gate is not
# missed by a fraction of a second.
_HOLD_GRACE_SECONDS = 5.0
# Cadence for re-attempting upstream during a hold. Short enough that a blip
# clearing in a second or two costs the turn about that much, long enough that a
# held turn is not re-running the connectivity probe continuously.
_HOLD_RETRY_SECONDS = 0.5

def _request_never_left(exc: BaseException) -> bool:
    """True only when `exc` proves no request reached Anthropic.

    The hold re-sends, and a POST to /v1/messages is NOT idempotent: Anthropic
    may have accepted it and begun generating before the transport died, so a
    re-send bills a second turn nobody asked for. `_upstream_send` already
    settled which failures are replayable for its own internal retry, and the
    answer is the same one — reuse it rather than keep a second list that can
    drift out of agreement with the first.
    """
    return isinstance(exc, _RETRYABLE_PRE_SEND_ERRORS)

_breaker: FailoverBreaker | None = None
# Serialises every breaker verdict. See `_record_failure`.
_breaker_failure_lock = asyncio.Lock()


async def _record_failure(
    br: FailoverBreaker,
    reason: str,
    *,
    transport_error: bool = True,
    confirmed_service_failure: bool = False,
) -> bool:
    """Record a failure without freezing the router, and without racing.

    `record_failure` runs `internet_usable`, a blocking socket probe against a
    public address plus a bounded DNS lookup. Called straight from a coroutine it runs ON the event
    loop, so every failed turn stalls every other session for the length of the
    probe — worst at exactly the moment the router is busiest, an outage.

    The lock is the second half. Off-loop alone, a slow probe can still land
    after a NEWER request has already succeeded and closed the breaker, writing
    its stale verdict over that success. Serialising failure against success
    means the breaker sees them in the order the requests actually resolved.

    Cancellation cannot stop a worker thread, only stop waiting for it. So a
    cancelled caller holds the lock until the probe it started finishes;
    releasing early would let that thread mutate the breaker behind whoever
    took the lock next.
    """
    async with _breaker_failure_lock:
        probe = asyncio.create_task(
            asyncio.to_thread(
                br.record_failure,
                reason,
                transport_error=transport_error,
                confirmed_service_failure=confirmed_service_failure,
            )
        )
        try:
            return await asyncio.shield(probe)
        except asyncio.CancelledError:
            await asyncio.shield(probe)
            raise


async def _record_success(br: FailoverBreaker) -> None:
    """Close the breaker in order with any failure probe still running."""
    async with _breaker_failure_lock:
        br.record_success()


def get_breaker(settings: Settings) -> FailoverBreaker:
    global _breaker
    if _breaker is None:
        _breaker = FailoverBreaker(
            threshold=settings.failover_threshold,
            window=settings.failover_window_seconds,
            probe_interval=settings.failover_probe_seconds,
            min_outage=settings.failover_min_outage_seconds,
            notify_cooldown=settings.failover_notify_cooldown_seconds,
            require_offline=False,
            service_fn=lambda: service_reachable(settings.anthropic_upstream),
        )
    return _breaker


async def failover_recovery_loop(
    settings: Settings, targets=None, sleep=asyncio.sleep
) -> None:
    """Close an open breaker once its upstream is reachable, without a rider.

    The breaker's own half-open path needs an upstream-bound request to carry
    it, and an outage is exactly what stops those arriving: sessions served by a
    local tier generate far less traffic, and a user who walks away from a
    degraded session generates none. On 2026-09-02 that left the breaker open
    for 77 minutes on a network that had recovered — every routed session
    silently on qwen — until unrelated traffic finally closed it. This loop is
    the ticker that outage cannot switch off.

    `targets` is a list of `(breaker, release)` pairs, `release` being an async
    callable taking the breaker. It defaults to both breakers this router owns:
    the Claude one here and the Codex one in codex_routes, each with its own
    tier-release path. Each breaker runs the probe that matches its policy.

    Cheap by construction: it does nothing at all while the breakers are closed,
    which is essentially always. The probe itself is blocking socket work, so it
    goes to a worker thread rather than stalling the event loop the router is
    serving requests on.
    """
    if targets is None:
        # Imported here rather than at module scope: codex_routes is a peer that
        # pulls in the whole Codex relay, and this is the only thing here that
        # needs it.
        from .codex_routes import _release_claims as _release_codex_claims
        from .codex_routes import get_codex_breaker

        targets = [
            (get_breaker(settings), lambda br: _release_claims(br, settings)),
            (get_codex_breaker(settings), _release_codex_claims),
        ]

    # Each breaker rations its own probe by its own interval, so the tick only
    # has to be fast enough for the shorter of the two.
    interval = max(
        1.0,
        min(settings.failover_probe_seconds, settings.codex_failover_probe_seconds),
    )
    # Logged once, at INFO, so a deploy can be confirmed from the log rather than
    # by waiting for an outage: this line and the min-outage value it prints are
    # the cheapest proof that the new failover policy is the one running.
    logger.info(
        "failover recovery ticker armed — every %.0fs, min-outage %.0fs/%.0fs "
        "(claude/codex), notify cooldown %.0fs",
        interval,
        settings.failover_min_outage_seconds,
        settings.codex_failover_min_outage_seconds,
        settings.failover_notify_cooldown_seconds,
    )
    while True:
        await sleep(interval)
        for breaker, release in targets:
            if not breaker.open:
                continue
            try:
                closed = await asyncio.to_thread(breaker.maybe_recover)
            except Exception:  # a failed probe must never kill the ticker
                logger.exception("failover recovery probe failed")
                continue
            if closed:
                try:
                    await release(breaker)
                except Exception:
                    logger.exception("failover recovery could not release tiers")


# Locally served responses still being generated, and the tiers whose release
# is waiting on them. See _release_claims for why the two cannot be independent.
#
# The count covers EVERY response this router serves from a local tier, not
# just failover ones. A deliberate `/model qwen` route holds the same GPU as a
# breaker claim does, and since 2026-09-05 a route escalation asks for the
# outgoing tier to be evicted (see _evict_outgoing_tier). Counting only
# failover responses would let an escalation evict a model a route stream was
# mid-generation on, which is the 2026-08-26 bug reached by a second door.
_local_inflight: int = 0
_deferred_unloads: set[tuple[str, str]] = set()

# Tiers a route escalation stopped using, waiting for the last local response
# to finish before they can be freed. Kept separate from _deferred_unloads
# because the two are released under different conditions: a breaker claim must
# not be released into a re-opened outage, while an escalation's eviction has
# no breaker to consult — the tier simply is not serving this session any more.
_deferred_evictions: set[tuple[str, str]] = set()


async def _release_claims(br: FailoverBreaker, settings: Settings) -> None:
    """Hand back the local tiers a closing breaker no longer needs.

    Releasing on close is precise where Ollama's global 5m idle timer is not,
    and the timer is refreshed by every request an outage generates, so a busy
    outage releases LATER than a quiet one. That is why this exists.

    But "the breaker closed" is not the same as "nothing is using the tier". The
    breaker closes on the first upstream SUCCESS, and that success is a
    different, newer request than the failover streams still running — a local
    tier prefilling a large session emits nothing for minutes, so a stream
    dispatched during the outage is routinely still open when the outage ends.
    Unloading underneath it evicts the model that stream is mid-generation on.

    Observed 2026-08-26: a failover stream opened at 23:10:34 was still running
    when the breaker closed at 23:14:17 and unloaded `qwen3.5:4b-256k` in the
    same 62ms window; the stream then produced nothing until it died on the
    600-second read timeout at 23:20:38.

    So the unload waits for the last in-flight LOCAL response — failover or a
    deliberate `/model qwen` route, since 2026-09-05 both hold the same GPU —
    and is dropped entirely if a FRESH outage re-opened the breaker while it
    waited, because that tier is claimed again and releasing it would evict a
    model now in use.
    """
    claims = br.drain_claims()
    if not claims:
        return
    if _local_inflight:
        # Deferred, not backgrounded: a detached task cannot see a later
        # re-open, and would unload a tier the next outage had re-claimed.
        _deferred_unloads.update(claims)
        logger.info(
            "breaker closed with %d failover response(s) still streaming — "
            "deferring release of %s",
            _local_inflight, ", ".join(sorted(m for _, m in claims)),
        )
        return
    for base_url, model in claims:
        await ollama_admin.unload(base_url, model)


def _local_stream_started() -> None:
    global _local_inflight
    _local_inflight += 1


def _local_stream_ended() -> set[tuple[str, str]]:
    """Drop this response from the in-flight count; return any tiers now due.

    Split from the unloading itself, and deliberately free of `await`, because
    the only caller is a `finally` inside an async generator: entered on normal
    completion, on error, and on the `aclose()` a client disconnect triggers.
    Decrementing before any suspension point means a cancellation landing on the
    release cannot leave the count permanently elevated — and an elevated count
    would defer every future unload forever, which is a worse failure than the
    race this fixes.
    """
    global _local_inflight, _deferred_unloads
    _local_inflight = max(0, _local_inflight - 1)
    if _local_inflight or not _deferred_unloads:
        return set()
    claims, _deferred_unloads = _deferred_unloads, set()
    return claims


_TRIM_NOTE = (
    " Earlier turns of this conversation were omitted to fit the local window; "
    "the client still holds the full transcript and the cloud model still sees it."
)

_LOCAL_CONTEXT_OVERFLOW = (
    "local inference could not fit this turn; retry when the cloud route recovers"
)


# Chat template, role markers and the injected memory block are not in the
# router's count and come to roughly this much at the provider.
_TEMPLATE_SLACK = 1_500


def _window_guard(settings: Settings) -> int:
    """The largest router-side estimate that still fits the provider's window.

    (window - output reserve - template slack) / estimate ratio. For the 27B at
    32,768 with a 4,096 reserve and the measured 1.15 ratio that is 23,627 —
    under the configured 22K working ceiling only for oversized tails, which is
    the case the ceiling alone could not catch.

    The ratio has to cover the TOP of the measured range, not its average. At
    1.0 this returned 27,172, above ROUTE_MAX_INPUT_TOKENS (27,000), so the
    guard never bound at all: a 27,000-token estimate is ~30,240 provider
    tokens at the observed 1.12, and with the 4,096 reply reserve that is 34,336
    against a 32,768 window. Ollama truncates the overflow from the front
    without saying so, and the symptom is a model that answers nothing.
    """
    # A local tier's window is a property of this machine and its Modelfile.
    # A hosted provider's is neither known here nor ours to second-guess.
    if not ollama_admin.is_ollama(settings.provider_base_url):
        return 0
    window = max(0, settings.provider_context_tokens)
    reserve = settings.provider_max_tokens if 0 < settings.provider_max_tokens < window else 4_096
    ratio = max(1.0, float(settings.local_token_estimate_ratio or 1.0))
    return max(0, int((window - reserve - _TEMPLATE_SLACK) / ratio))


def _local_input_limit(settings: Settings) -> int:
    """Return the effective router estimate limit for a local Ollama tier."""
    if not ollama_admin.is_ollama(settings.provider_base_url):
        return 0
    limits = []
    if settings.route_max_input_tokens:
        limits.append(settings.route_max_input_tokens)
    guard = _window_guard(settings)
    if guard:
        limits.append(guard)
    return min(limits) if limits else 0


def _note_provider_count(provider: str, estimate: int, real: int | None, settings: Settings) -> None:
    """Make an overflow loud. The provider's count is the truth; log the ratio
    every time so the estimate can be tuned from evidence, and warn when the
    prompt reached the window — Ollama truncates from the front without saying
    so, and the symptom is a model that answers nothing."""
    if not real:
        return
    ratio = real / estimate if estimate else 0.0
    window = settings.provider_context_tokens
    reserve = settings.provider_max_tokens if 0 < settings.provider_max_tokens < window else 4_096
    if window and real >= window - reserve:
        logger.warning(
            "%s prompt reached the window: %d provider tokens against %d (estimate %d, "
            "ratio %.2f) — expect truncation from the front; raise "
            "LOCAL_TOKEN_ESTIMATE_RATIO or lower the working set",
            provider, real, window - reserve, estimate, ratio,
        )
    else:
        logger.info("%s prompt: %d provider tokens for an estimate of %d (ratio %.2f)",
                    provider, real, estimate, ratio)


def _bound_working_set(req, profile: str, settings: Settings):
    """Trim the transcript to a sticky local window. Returns (request, tokens).

    Returns the request unchanged when it already fits, when bounding is off,
    or when even the tail is over the ceiling — that last case is what the
    ladder is still for. See working_set.py for the measurements.
    """
    est = count_messages(req.messages, req.system, req.tools)
    if not settings.local_working_set:
        return req, est
    guard = _window_guard(settings)
    ceiling = min(settings.local_working_set_max_tokens, guard) if guard else settings.local_working_set_max_tokens
    target = min(settings.local_working_set_target_tokens, int(ceiling * 0.8))
    res = working_set.bound(
        req.messages,
        req.system,
        req.tools,
        profile=profile,
        target=target,
        ceiling=ceiling,
    )
    if res.keep_from == 0 or res.overflow:
        if res.overflow:
            logger.warning(
                "working set for %s cannot reach %s tokens (tail alone is %s) — "
                "leaving it to the ladder",
                profile, ceiling, res.tokens,
            )
        return req, est
    trimmed = req.model_copy(deep=False)
    trimmed.messages = res.messages
    # Appended to the system prompt rather than injected as a message: the note
    # has to be identical on every turn or it moves the prefix it is meant to
    # keep still, and the system block is already rebuilt verbatim each time.
    if isinstance(trimmed.system, str) and _TRIM_NOTE not in trimmed.system:
        trimmed.system = trimmed.system + _TRIM_NOTE
    logger.warning(
        "⇢ WORKING SET [%s] kept %d/%d messages in≈%s (%s)",
        profile, len(res.messages), len(req.messages), res.tokens,
        "rebuilt" if res.rebuilt else "stable",
    )
    return trimmed, res.tokens


async def _evict_outgoing_tier(base_url: str, model: str) -> None:
    """Free the tier a route escalation just stopped using.

    A `/model qwen` session that outgrows the 27B escalates to the 256K 4B
    (see the ROUTE ESCALATE branch). Until 2026-09-05 nothing evicted the tier
    it left: MODEL_ROUTES sessions never claimed a tier, so no breaker close
    would ever release one, and Ollama holds a model for OLLAMA_KEEP_ALIVE
    after its last request. The two therefore overlap by design.

    On this host they do not fit. Measured 2026-09-05 with the 27B alone
    resident: 22.0 GB wired of a ~27 GB ceiling on 36 GB of RAM. The 256K 4B
    adds ~13 GB, so the escalation asks for ~35 GB and Ollama has to evict
    something to serve it — with `OLLAMA_MAX_LOADED_MODELS=3` it is entitled to
    try holding both first. `mlx_admin.resolve_profile` already guards the
    MLX-versus-Ollama version of this collision for the same reason and cites
    the same two kernel panics; the Ollama-to-Ollama ladder had no equivalent.

    Evicting is skipped, not forced, while a local response is generating.
    Unloading a tier mid-generation is what stalled a stream for six minutes on
    2026-08-26, and a memory risk is the better trade against a certain outage.
    """
    if _local_inflight:
        _deferred_evictions.add((base_url, model))
        logger.info(
            "escalation left %s resident with %d local response(s) still "
            "streaming — deferring its eviction",
            model, _local_inflight,
        )
        return
    await ollama_admin.unload(base_url, model)


async def _drain_deferred_evictions() -> None:
    """Evict tiers whose escalation waited for the last local response."""
    global _deferred_evictions
    if _local_inflight or not _deferred_evictions:
        return
    due, _deferred_evictions = _deferred_evictions, set()
    for base_url, model in due:
        await ollama_admin.unload(base_url, model)


async def _release_deferred(
    claims: set[tuple[str, str]], settings: Settings
) -> None:
    """Unload tiers whose release waited for the last failover response."""
    if get_breaker(settings).open:
        # Re-opened while we waited: the tier is claimed again, and the new
        # outage's own close is what should release it.
        logger.info("failover re-opened while releasing — leaving tiers resident")
        return
    for base_url, model in claims:
        await ollama_admin.unload(base_url, model)


# What the real API sends to keep a slow stream alive, byte for byte. Claude
# Code already tolerates these mid-stream from Anthropic itself, which is what
# makes it the safe frame to inject: an unknown one would have to be guessed at.
_PING_EVENT = 'event: ping\ndata: {"type": "ping"}\n\n'
# Gap after which a local stream sends one. Five seconds is far under any
# plausible client idle timeout and costs ~30 bytes, so the cheap side of the
# trade is also the safe one.
_LOCAL_STREAM_PING_SECONDS = 5.0


async def _locked_events(
    inner: AsyncIterator[str],
    tier: tuple[str, str] | None,
    lock_timeout: float,
) -> AsyncIterator[str]:
    """`inner`, with the tier's serialization lock held across the whole run.

    Split out of `_tracked_local_stream` so the lock WAIT sits inside the
    iterator rather than around it. That is what lets one heartbeat cover both
    slow phases: waiting for the tier and waiting for the first token are both
    just a slow first `__anext__` from here.
    """
    if tier is None:
        async for event in inner:
            yield event
        return
    async with tier_lock.hold(tier[0], tier[1], timeout=lock_timeout):
        async for event in inner:
            yield event


async def _with_heartbeat(inner: AsyncIterator[str], interval: float) -> AsyncIterator[str]:
    """Emit a ping whenever `inner` has produced nothing for `interval`.

    A local turn commits to its response early: FastAPI puts 200 and the SSE
    headers on the wire as soon as the StreamingResponse starts, and only then
    does the work begin. Two phases of that work produce no bytes at all, and
    both can run to a minute or more:

      * waiting for the tier lock, when another session is already generating
      * the cold prefill, before the first token exists

    Until 2026-09-08 the client got headers and then silence for as long as
    that took, which it renders as `API Error: The response stopped arriving.
    The response above may be incomplete.` — indistinguishable from a dead
    connection, and it lands on the turn that failover was supposed to rescue.
    Measured that night at 01:20:38: a failed-over turn queued behind a live
    one and did not acquire the tier for 75.2 seconds, 47 of them after
    Anthropic was already reachable again.

    So the fix is not to make the wait shorter — a single GPU cannot serve two
    17K-token prefills at once, and serializing them is the right call (see
    tier_lock) — but to stop the wait looking like a failure. A ping every few
    seconds says "still here" in the one dialect the client already speaks.
    """
    if interval <= 0:
        async for event in inner:
            yield event
        return
    it = inner.__aiter__()
    pending: asyncio.Task[str] | None = None
    try:
        while True:
            pending = asyncio.ensure_future(it.__anext__())
            while True:
                done, _ = await asyncio.wait({pending}, timeout=interval)
                if done:
                    break
                yield _PING_EVENT
            try:
                event = pending.result()
            except StopAsyncIteration:
                pending = None
                return
            pending = None
            yield event
    finally:
        # The consumer can vanish mid-wait (client hung up). Cancelling the
        # in-flight pull raises into `inner` at its await point, which is what
        # runs the `async with` in `_locked_events` and hands the tier back;
        # aclose() covers the case where it was parked between yields instead.
        if pending is not None:
            pending.cancel()
            with contextlib.suppress(BaseException):
                await pending
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(BaseException):
                await aclose()


async def _tracked_local_stream(
    inner: AsyncIterator[str],
    settings: Settings,
    *,
    tier: tuple[str, str] | None = None,
    lock_timeout: float = 0.0,
    keep_alive: str = "",
) -> AsyncIterator[str]:
    """Hold a local response's tier open for as long as it generates.

    Wrapped around every locally served stream, failover or deliberate route.
    A failover stream additionally holds a breaker CLAIM; a route stream holds
    only the in-flight count, which is enough to stop an escalation evicting
    the model underneath it.

    `tier` also takes the serialization lock, acquired HERE rather than in the
    handler: a client that hangs up before the first chunk never starts this
    generator, and a lock taken in the handler would then be released by
    nobody. Acquiring inside means the lock's lifetime is exactly the
    generator's.

    Everything it produces goes out through :func:`_with_heartbeat`, because
    the two slowest parts of a local turn both happen AFTER the response is
    committed — headers are already on the wire, and the client is waiting on a
    body that has not started. See that function for the incident.
    """
    _local_stream_started()
    try:
        async for event in _with_heartbeat(
            _locked_events(inner, tier, lock_timeout), _LOCAL_STREAM_PING_SECONDS
        ):
            yield event
    finally:
        due = _local_stream_ended()
        try:
            if due:
                await _release_deferred(due, settings)
            await _drain_deferred_evictions()
            # Re-clamped AFTER the response as well as before it. The clamp
            # before is what the tests exercise; this one is what a session
            # measured on 2026-09-05 needed, when the residency timer read the
            # global default right after a routed stream finished.
            if tier is not None and keep_alive:
                ollama_admin.clamp_soon(tier[0], tier[1], keep_alive)
        except Exception:  # release is housekeeping; never mask the response
            logger.exception("deferred tier release failed")


async def _try_upstream(request: Request, body: bytes, settings: Settings):
    """Attempt the real Anthropic API for a /v1/messages passthrough.

    Returns a response to relay, or None when the caller should serve the
    request from the local failover profile instead. Mid-stream failures after
    headers are NOT intercepted — the client's retry then hits the breaker.

    A transport failure while the breaker is still DECIDING is held, not
    answered. `min_outage` deliberately makes the breaker wait out a brief blip
    before claiming the GPU, and until 2026-09-08 every request that failed
    inside that gate was answered with a 502. That is the one status Claude Code
    treats as "retry later", so the gate's cost was paid in client backoff: at
    00:50:44 seven consecutive requests took a 502 in the 20s before the breaker
    opened at 00:51:04, and the session was still counting down `will retry in
    2m 29s` at 01:01:24 — 13 seconds after the SECOND outage had fully closed.
    The router recovered in 26 seconds and the session stayed frozen for
    minutes, which is the whole bug: recovery of the router did not recover the
    client.

    Holding converts that window into latency the client already tolerates. Both
    exits serve a real answer — upstream comes back and the response relays, or
    the breaker opens and the turn is served locally — so a blip shorter than
    `min_outage` never reaches the client as a retryable error at all. The hold
    is bounded by the breaker's own gate plus a grace, because that is the
    longest a pending verdict can legitimately take; past it the 502 stands,
    which is the honest answer to an upstream that is genuinely down while this
    host is online."""
    br = get_breaker(settings)
    if not br.allow_upstream():
        return None
    hold_deadline: float | None = None
    # Cleared by the first failure that might already have been delivered. From
    # then on the turn holds for the verdict without asking upstream again.
    resend_is_safe = True
    last_exc: BaseException | None = None
    while True:
        if not resend_is_safe:
            # Holding without re-sending. The breaker's own recovery probe, not
            # this request, is what notices upstream coming back.
            now = time.monotonic()
        else:
            try:
                if hold_deadline is None:
                    uresp = await _upstream_send(request, body, settings)
                else:
                    # Bound the attempt by what is LEFT of the hold, not by the
                    # client's own timeout. Checking the deadline only between
                    # sends let an attempt that started a tick before it run a
                    # full timeout past it, so the turn could be held for the
                    # first attempt plus the gate plus another whole attempt —
                    # the long freeze this hold exists to prevent. The first
                    # attempt is deliberately unbounded: that one is ordinary
                    # upstream latency, not time the hold added.
                    uresp = await asyncio.wait_for(
                        _upstream_send(request, body, settings),
                        timeout=max(0.0, hold_deadline - time.monotonic()),
                    )
                break
            except (httpx.TransportError, asyncio.TimeoutError) as e:
                # Below the breaker threshold this becomes a bare 502 with no other
                # trace, yet the client renders a retry banner for it — the 2026-08-20
                # VPN diagnosis meant correlating banners against a log that never
                # mentioned them. Every transport failure gets a line.
                #
                # Only the FIRST gets a WARNING. A held turn re-attempts every
                # `_HOLD_RETRY_SECONDS`, so warning on each one would put ~50 lines
                # per turn into the log at exactly the moment several turns are
                # holding at once — burying the transitions the log exists to show.
                # The guarantee the 2026-08-20 incident asked for is that a failure
                # is never invisible, and the first line delivers it.
                last_exc = e
                logger.log(
                    logging.DEBUG if hold_deadline is not None else logging.WARNING,
                    "upstream transport failure (%s): %s", type(e).__name__, e,
                )
                if await _record_failure(br, type(e).__name__):
                    held = compute_lease.foreign_exclusive_lease()
                    if held is not None:
                        # Another process already owns the local GPU -- a
                        # deliberate `qwen` session holds the 27B at ~17 GB on a
                        # 36 GB host. Failing over would load a SECOND model on
                        # top of it. Serving this turn is not worth wedging the
                        # machine the session is running on, so the transport
                        # error stands.
                        logger.warning(
                            "declining failover: %s (pid %s) holds an exclusive "
                            "lease on %s; a second local model would not fit",
                            held.get("source", "?"), held.get("pid", "?"),
                            held.get("model", "?"),
                        )
                        raise HTTPException(
                            status_code=502,
                            detail=(f"Anthropic unreachable: {e}. Local failover "
                                    f"declined: {held.get('source','another process')} "
                                    f"holds {held.get('model','the local GPU')}."),
                        ) from e
                    return None
                if not br.deciding:
                    # A delivered verdict, not a pending one: the breaker ruled that
                    # this host is online and the error should reach the client.
                    raise HTTPException(
                        status_code=502, detail=f"Anthropic unreachable: {e}"
                    ) from e
                if not _request_never_left(e):
                    # Might already be generating upstream. Keep holding for the
                    # verdict, but never ask twice.
                    if resend_is_safe:
                        logger.warning(
                            "not re-sending this turn: %s can occur after Anthropic "
                            "accepted the request, and /v1/messages is not idempotent",
                            type(e).__name__,
                        )
                    resend_is_safe = False
                now = time.monotonic()
                if hold_deadline is None:
                    hold_deadline = now + br.min_outage + _HOLD_GRACE_SECONDS
                    logger.warning(
                        "holding this turn while the breaker decides (%s) rather "
                        "than answering 502 — a 502 costs the client minutes of "
                        "backoff for a blip that may last seconds",
                        type(e).__name__,
                    )
        if now >= hold_deadline:
            logger.warning(
                "breaker still undecided after %.0fs of holding; "
                "surfacing the transport failure to the client",
                br.min_outage + _HOLD_GRACE_SECONDS,
            )
            raise HTTPException(
                status_code=502, detail=f"Anthropic unreachable: {last_exc}"
            ) from last_exc
        await asyncio.sleep(_HOLD_RETRY_SECONDS)
        if not br.allow_upstream():
            # Another request opened the breaker while this one waited.
            # Serve this turn locally rather than spending the hold on an
            # upstream the router has already given up on.
            return None
    if uresp.status_code in FAILOVER_STATUSES or uresp.status_code == 404:
        err_body = await uresp.aread()  # decoded: content-encoding is undone here
        err_headers = _decoded_relay_headers(uresp)
        await uresp.aclose()
        edge_404 = is_provider_edge_404(uresp.status_code, uresp.headers, err_body)
        if uresp.status_code in FAILOVER_STATUSES or edge_404:
            reason = "HTTP 404 provider edge" if edge_404 else f"HTTP {uresp.status_code}"
            if edge_404:
                logger.warning(
                    "Anthropic provider edge returned an unstructured 404; "
                    "counting it as outage evidence"
                )
            if await _record_failure(
                br, reason, transport_error=False, confirmed_service_failure=edge_404
            ):
                return None
            # Below the threshold: relay the error verbatim so the client's own
            # retry/backoff logic still runs (a lone 429 is normal backpressure).
            return Response(content=err_body, status_code=uresp.status_code, headers=err_headers)

        # A structured API 404 is a valid response (for example, an invalid
        # model). Keep it visible and let it close a half-open breaker.
        was_open = br.open
        await _record_success(br)
        if was_open:
            await _release_claims(br, settings)
        return Response(content=err_body, status_code=uresp.status_code, headers=err_headers)
    was_open = br.open
    await _record_success(br)
    if was_open:
        # The breaker just closed, so every tier it caused to be loaded is now
        # dead weight — unless a failover response is still generating from one.
        await _release_claims(br, settings)
    return _relay_upstream(uresp, settings)


def _model_from_body(body: bytes) -> str:
    try:
        return json.loads(body).get("model", "") or ""
    except Exception:
        return ""


async def _read_bounded_body(request: Request, settings: Settings) -> bytes:
    """Read the request body with a hard size cap, like the Codex relay does.

    `await request.body()` buffers the whole payload with no ceiling, so a
    loopback client could grow the router without bound. Content-Length is
    trusted for the fast path and the stream is counted as it arrives, which
    also catches chunked lies.
    """
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > settings.max_request_bytes:
        raise HTTPException(
            status_code=413, detail="request exceeds the size limit"
        )
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > settings.max_request_bytes:
            raise HTTPException(
                status_code=413, detail="request exceeds the size limit"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _mock_response(req: MessagesRequest, text: str) -> MessagesResponse:
    return MessagesResponse(
        id=f"msg_{uuid.uuid4().hex}",
        model=req.model,
        content=[{"type": "text", "text": text}],
        stop_reason="end_turn",
        usage=Usage(input_tokens=10, output_tokens=len(text.split())),
    )


def _check_optimizations(req: MessagesRequest, settings: Settings) -> MessagesResponse | None:
    if settings.skip_quota_probes and is_quota_probe(req):
        logger.debug("intercepted quota probe")
        return _mock_response(req, "ok")

    if settings.skip_title_generation and is_title_generation(req):
        logger.debug("intercepted title generation")
        return _mock_response(req, "Conversation")

    if settings.skip_suggestion_mode and is_suggestion_mode(req):
        logger.debug("intercepted suggestion mode")
        return _mock_response(req, "")

    if settings.mock_prefix_detection:
        hit, cmd = is_prefix_detection(req)
        if hit:
            logger.debug("intercepted prefix detection")
            return _mock_response(req, extract_prefix(cmd))

    if settings.mock_filepath_extraction:
        hit, cmd, output = is_filepath_extraction(req)
        if hit:
            logger.debug("intercepted filepath extraction")
            return _mock_response(req, extract_filepaths(output))

    return None


@router.post("/v1/messages")
async def create_message(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    body = await _read_bounded_body(request, settings)
    client: ProviderClient | None = None
    # Set only when the failover path successfully stripped the harness; it then
    # replaces the parsed request below so the stripped version is what is sent.
    bare_req: MessagesRequest | None = None
    # `settings` is rebound to the PROFILE's settings further down, and a profile
    # file does not carry the router's mode. Keep the router's own view so the
    # profile-mode guard below cannot misread a hybrid request as a direct one.
    router_settings = settings
    # Large fetched documents are compacted once, before bare mode gets a chance
    # to discard their full text. Kept separately for non-bare Qwen profiles.
    prepared_req: MessagesRequest | None = None
    # True only for requests the BREAKER diverted, never for a deliberate
    # `/model qwen`. Decides whether the tier this request loads is one the
    # router may clamp and later evict on its own — see ollama_admin.
    failed_over = False
    # Set by the two early bounding sites so the backstop below does not bound
    # the same request twice — harmless but it would log twice and re-count.
    bounded = False
    context_prepared: PreparedContext | None = None

    if settings.router_mode == "hybrid":
        model = _model_from_body(body)
        profile = resolve_model_route(model)
        if profile is None:
            if not settings.failover_to_local:
                logger.info("→ passthrough [%s] %s", model or "?", request.url.path)
                relayed = await _guarded_passthrough(request, body, settings)
                if relayed is None:
                    raise HTTPException(status_code=502, detail="Anthropic unreachable")
                _archive_claude_cloud(body, settings)
                return relayed
            relay = await _try_upstream(request, body, settings)
            if relay is not None:
                logger.info("→ passthrough [%s] %s", model or "?", request.url.path)
                _archive_claude_cloud(body, settings)
                return relay
            # Failed over. Strip the harness FIRST, then size the tier: what the
            # local model has to prefill is the STRIPPED request, so that is what
            # should choose the profile. Sizing on the raw body would escalate to
            # a big-window tier for a session that, once bare, fits the default
            # one comfortably.
            failed_over = True
            profile = settings.failover_profile
            est = raw_est = None
            try:
                fr = MessagesRequest.model_validate_json(body)
                raw_est = count_messages(fr.messages, fr.system, fr.tools)
                context_settings = _profile_context_settings(
                    load_profile_settings(profile), router_settings
                )
                # The router-level QWEN_MEMORY=0 escape hatch must survive the
                # profile load, including true offline failover.
                if not settings.qwen_memory:
                    context_settings.qwen_memory = False
                prepared_req = await prepare_external_context(fr, context_settings)
                fr = prepared_req
                if settings.failover_bare:
                    stripped = make_bare(
                        fr,
                        keep=parse_keep(settings.failover_keep_tools),
                        system=OFFLINE_SYSTEM,
                        tool_result_chars=settings.failover_tool_result_chars,
                    )
                    bare_req = stripped  # only on success: make_bare is pure
                    fr = stripped
                # Two ways to decide what the local model is shown, and the
                # flag picks. `context_virtualization` is OFF by default, so the
                # untouched path below is what every session runs today and its
                # behaviour is unchanged.
                if context_settings.context_virtualization:
                    context_prepared = await _prepare_claude_local(
                        fr, context_settings, failed_over=True
                    )
                    fr = context_prepared.payload
                    est = context_prepared.token_count
                else:
                    # Bound before sizing: a session trimmed to the working set
                    # usually fits the strong tier, and picking the tier from the
                    # untrimmed count would send it to the wide 4B for tokens the
                    # local model is never going to be shown.
                    fr, est = _bound_working_set(fr, profile, settings)
                    bounded = True
                # Write the result back to whichever object the dispatch below
                # actually sends: bare mode's copy when stripping ran, the
                # external-context copy when it did not.
                if bare_req is not None:
                    bare_req = fr
                else:
                    prepared_req = fr
                profile = pick_failover_profile(est)
            except ContextLimitError:
                logger.warning("Claude failover context cannot fit the local hard limit")
                return _mock_response(fr, _LOCAL_CONTEXT_OVERFLOW)
            except Exception:
                # Never let stripping break the failover itself — an unstripped
                # answer beats no answer. The floor profile still serves it.
                logger.exception("bare-mode/sizing failed; falling back to %s", profile)
            logger.warning(
                "⇢ FAILOVER [%s → %s in≈%s (raw %s)] %s (%s)",
                model or "?", profile, est, raw_est, request.url.path,
                get_breaker(settings).reason,
            )
        settings = _profile_context_settings(
            load_profile_settings(profile), router_settings
        )

        # An explicit `/model <name>` hit MODEL_ROUTES and so skipped the
        # failover branch above — the only place that stripped. Tiers whose
        # window assumes bare mode declare ROUTE_BARE; without this a deliberate
        # `/model qwen` sends a full harness session at a 32K window.
        # `not failed_over` keeps this branch exclusive to a deliberate route;
        # failover_bare remains an effective operator escape hatch.
        if not failed_over and bare_req is None and settings.route_bare:
            try:
                fr = MessagesRequest.model_validate_json(body)
                raw_est = count_messages(fr.messages, fr.system, fr.tools)
                prepared_req = await prepare_external_context(fr, settings)
                fr = prepared_req
                stripped = make_bare(
                    fr,
                    keep=parse_keep(settings.failover_keep_tools),
                    # NOT the failover text: nothing has failed on this path, and
                    # the operator rules ride along because the strip above just
                    # deleted the only copy the session had.
                    system=route_system(
                        load_route_system_extra(
                            settings.route_system_file, settings.route_system_private_file
                        )
                    ),
                    tool_result_chars=settings.failover_tool_result_chars,
                )
                stripped, est = _bound_working_set(stripped, profile, settings)
                bounded = True
                bare_req = stripped  # only on success: make_bare is pure

                if settings.context_virtualization:
                    context_prepared = await _prepare_claude_local(
                        stripped, settings, failed_over=False
                    )
                    stripped = context_prepared.payload
                    bare_req = stripped
                    est = context_prepared.token_count

                # Size the tier AFTER stripping, the same ordering and the same
                # ladder the failover branch uses. Stripping bounds the prompt but
                # not the transcript, so a long-lived route session outgrows its
                # window; MODEL_ROUTES is static and would keep sending it there
                # forever. Escalate instead of failing.
                limit = settings.route_max_input_tokens
                guard = _window_guard(settings)
                if guard:
                    limit = min(limit, guard) if limit else guard
                if limit and est > limit:
                    escalated = pick_failover_profile(est)
                    if escalated != profile:
                        logger.warning(
                            "⇢ ROUTE ESCALATE [%s → %s] in≈%s over %s",
                            profile, escalated, est, settings.route_max_input_tokens,
                        )
                        # Captured BEFORE the swap: this is the tier the session
                        # has been using, and the one that must go before the
                        # bigger-window tier loads beside it.
                        outgoing = (settings.provider_base_url, settings.provider_model)
                        profile = escalated
                        settings = _profile_context_settings(
                            load_profile_settings(profile), router_settings
                        )
                        if outgoing != (settings.provider_base_url, settings.provider_model):
                            try:
                                await _evict_outgoing_tier(*outgoing)
                            except Exception:
                                # Its own guard: this sits inside the bare-mode
                                # try, and a failure here is not a stripping
                                # failure — reporting it as one would send the
                                # request unstripped for no reason.
                                logger.exception(
                                    "could not evict %s after escalation", outgoing[1]
                                )

                logger.info(
                    "→ local [%s → %s] bare in≈%s (raw %s)",
                    model, profile, est, raw_est,
                )
            except ContextLimitError as exc:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "Local Qwen cannot fit the current instruction. "
                        "Start a fresh task with a shorter instruction."
                    ),
                ) from exc
            except Exception:
                # Same rule as failover: stripping must never break the request.
                # Unstripped may overflow the window, but that surfaces as an
                # honest provider error rather than a request we dropped here.
                logger.exception("route bare-mode failed; sending unstripped to %s", profile)

        # Built last: the escalation above can change which profile serves this
        # request, and the client must follow the profile actually chosen.
        client = _get_profile_client(profile, settings)

    if bare_req is not None:
        req = bare_req
    elif prepared_req is not None:
        req = prepared_req
    else:
        req = await prepare_external_context(MessagesRequest.model_validate_json(body), settings)

    # Profile mode is a direct path too (`bd switch ...; bd claude`). It bypasses
    # MODEL_ROUTES entirely, so the hybrid branch above never ran and nothing has
    # honored this profile's bare contract yet. The `qwen` wrapper launches Claude
    # Code with --bare, but the server has to stay safe when a caller skips the
    # wrapper — which is the whole gap this closes.
    #
    # Ported from PR #61, which predates `route_system`: the strip must carry the
    # operator rules for exactly the reason the hybrid path does, since replacing
    # the system prompt deletes the only copy the session had.
    #
    # Both extra conditions were paid for by a regression this port caused and its
    # tests caught. `router_settings` because `settings` is the PROFILE's by now,
    # and a profile carries no router mode, so a plain `settings.router_mode`
    # read "profile" on hybrid requests and fired on every one of them.
    # `bare_req is None` because failover already stripped with OFFLINE_SYSTEM,
    # and re-stripping replaced "you have lost your network" with the route text
    # that says nothing failed — telling an offline model it is online.
    if (
        router_settings.router_mode != "hybrid"
        and settings.route_bare
        and bare_req is None
    ):
        try:
            req = make_bare(
                req,
                keep=parse_keep(settings.failover_keep_tools),
                system=route_system(
                    load_route_system_extra(
                        settings.route_system_file, settings.route_system_private_file
                    )
                ),
                tool_result_chars=settings.failover_tool_result_chars,
            )
        except Exception:
            # Same rule as the other two strip sites: stripping never becomes a
            # new request failure. Unstripped may overflow the window, but that
            # surfaces as an honest provider error rather than one we invented.
            logger.exception("profile bare-mode failed; sending unstripped")

    if (
        context_prepared is None
        and settings.context_virtualization
        and "qwen" in settings.provider_model.lower()
    ):
        try:
            context_prepared = await _prepare_claude_local(
                req, settings, failed_over=failed_over
            )
        except ContextLimitError as exc:
            if failed_over:
                return _mock_response(req, _LOCAL_CONTEXT_OVERFLOW)
            raise HTTPException(
                status_code=413,
                detail=(
                    "Local Qwen cannot fit the current instruction. "
                    "Start a fresh task with a shorter instruction."
                ),
            ) from exc
        req = context_prepared.payload

    fast = _check_optimizations(req, settings)
    if fast:
        return fast

    if client is None:
        client = get_provider_client()

    # Backstop for every local path the two early call sites do not cover —
    # profile mode (which is what the `qwen` wrapper runs, so it is the common
    # case in daily use) and any profile whose ROUTE_BARE is off. Gated on the
    # provider being a local Ollama tier: the ceiling is a property of this
    # machine's GPU, and applying it to a hosted provider would throw away
    # context for nothing.
    if not bounded and ollama_admin.is_ollama(settings.provider_base_url):
        try:
            req, _ = _bound_working_set(
                req, settings.provider_model or "profile", settings
            )
        except Exception:
            logger.exception("working set failed; sending the request untrimmed")

    est_in = count_messages(req.messages, req.system, req.tools)

    # Last-resort tier guard, deliberately placed AFTER every routing branch so
    # no path can skip it. The hybrid branch above already sizes MODEL_ROUTES
    # hits, but "profile" mode never enters that branch at all: it translates
    # every request to the single active profile, with no ladder and no size
    # check anywhere. That is the mode the `qwen` wrapper runs on :8082, and it
    # is the mode the 2026-08-12 pile-up went through — 143,490 tokens sent at a
    # 32K window 87 times over ~17 hours, each attempt reloading the tier.
    # Guarding only the hybrid path fixed a real gap but not that one.
    #
    # Escalation is by MODEL, not profile name, so this stays correct however
    # the tier was chosen and cannot bounce a request to a profile serving the
    # same model. Tiers that opt out (route_max_input_tokens unset, i.e. the
    # wide 64K/256K ones) are unaffected, which also stops a second escalation
    # firing on top of the hybrid branch's.
    evicting: tuple[str, str] | None = None
    tier_limit = _local_input_limit(settings)
    if tier_limit and est_in > tier_limit:
        try:
            escalated = pick_failover_profile(est_in)
            esettings = _profile_context_settings(
                load_profile_settings(escalated), router_settings
            )
            if esettings.provider_model != settings.provider_model:
                logger.warning(
                    "⇢ TIER ESCALATE [%s → %s] in≈%s over %s",
                    settings.provider_model, esettings.provider_model,
                    est_in, tier_limit,
                )
                evicting = (settings.provider_base_url, settings.provider_model)
                settings = esettings
                client = _get_profile_client(escalated, esettings)
        except Exception:
            # A failed escalation must never take the request with it. Sending
            # it to the original tier reproduces the old behaviour — an honest
            # provider error — which beats dropping it here.
            logger.exception("tier escalation failed; staying on %s", settings.provider_model)
            evicting = None

        # The ladder's final tier is intentionally unbounded as a selector so
        # existing sessions can still be classified. It is not permission to
        # send a prompt beyond that tier's physical context window. The old
        # path did exactly that during an outage, keeping Ollama busy for ten
        # concurrent 389K-499K-token prefills until each request timed out.
        tier_limit = _local_input_limit(settings)
        if tier_limit and est_in > tier_limit:
            logger.warning(
                "local request exceeds widest tier: in≈%s over %s (%s); "
                "returning continuity response",
                est_in,
                tier_limit,
                settings.provider_model,
            )
            if failed_over:
                return _mock_response(req, _LOCAL_CONTEXT_OVERFLOW)
            raise HTTPException(
                status_code=413,
                detail=(
                    "Local Qwen cannot fit the current instruction. "
                    "Start a fresh task with a shorter instruction."
                ),
            )

    # Outside the try above so a failure here cannot be mistaken for a failed
    # escalation, and outside the branch so the swap is already committed: the
    # tier being freed is one this request has stopped using either way.
    if evicting is not None:
        try:
            await _evict_outgoing_tier(*evicting)
        except Exception:  # freeing memory must not cost the request
            logger.exception("could not evict %s after escalation", evicting[1])

    # Runtime supervision must sit after BOTH router-mode branches and after
    # size escalation. The qwen wrapper uses profile mode on :8082, so keeping
    # this inside the hybrid branch lets its first real request bypass the
    # MLX/Ollama memory interlock whenever direct warmup was skipped.
    if settings.runtime_profile:
        served_by = await mlx_admin.resolve_profile(settings.runtime_profile)
        if served_by != settings.runtime_profile:
            logger.warning(
                "⇢ RUNTIME FALLBACK [%s → %s] %s",
                settings.runtime_profile, served_by, request.url.path,
            )
            settings = load_profile_settings(served_by)
            client = _get_profile_client(served_by, settings)

    if settings.provider_model == "qwen3.8:27b-obliterated":
        compute_lease.claim_exclusive_model(
            settings.provider_model,
            source="claude-failover" if failed_over else "claude-explicit",
            ttl_seconds=600,
        )

    payload = build_nim_payload(req, settings)
    msg_id = f"msg_{uuid.uuid4().hex}"
    last_user = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
    preview = (last_user if isinstance(last_user, str) else str(last_user))[:80]
    mode = "stream" if req.stream else "complete"
    provider = settings.provider_model
    logger.info("→ %s [%s] tools=%s in≈%s | %r", provider, mode, len(req.tools or []), est_in, preview)

    if failed_over:
        # Placed after every escalation branch, so the tier recorded is the one
        # actually about to serve — a TIER ESCALATE above can swap the model out
        # from under the profile chosen at the top, and unloading the wrong name
        # would leave the real 13 GB tier resident.
        br = get_breaker(get_settings())
        br.note_claim(settings.provider_base_url, provider)


    # Residency is clamped for EVERY local tier that declares it, not only the
    # failover ones. Re-clamped per request because Ollama resets the timer to
    # the global OLLAMA_KEEP_ALIVE on every inference call, so setting it once
    # at load would be undone by the next turn.
    #
    # A failover tier uses this to be released EARLY (45s: nobody asked for it).
    # A route tier uses it for the opposite reason. The working set keeps a
    # session's prefix byte-stable so each turn is a 5-10s append, but that
    # only holds while Ollama still has the cache — and the global timer is 5
    # minutes, so any think-time longer than that silently re-imposes a cold
    # prefill of 70-100s at 18K. Extending residency past ordinary think-time
    # is what makes the stable prefix worth having.
    # Scheduled, not awaited: the clamp queues behind this model's cold load or
    # its in-flight turn, so awaiting it would put minutes of Ollama queue time
    # in front of the user's request. See ollama_admin.clamp_soon.
    if settings.provider_keep_alive and ollama_admin.is_ollama(settings.provider_base_url):
        ollama_admin.clamp_soon(
            settings.provider_base_url, provider, settings.provider_keep_alive
        )

    if req.stream:
        input_tokens = est_in
        # The engine wraps the stream; it does not replace what guards it.
        # `_tracked_local_stream` and the window settings arrived after this
        # branch forked, and dropping them would let an escalation on a second
        # session evict the tier this one is still generating on.
        def _open_stream():
            return _stream(client, payload, msg_id, req, input_tokens, provider,
                           settings.provider_strip_inline_thinking,
                           window_settings=settings)

        if context_prepared is not None:
            runtime = _get_claude_context_runtime(settings)
            body = runtime.stream_once(context_prepared.request_hash, _open_stream)
        else:
            body = _open_stream()
        # Every local stream, not only the failover ones. A deliberate
        # `/model qwen` route holds no breaker claim — closing must not release
        # a tier it never claimed — but it does hold the GPU, and an escalation
        # on a second session must not evict the model this one is generating
        # on. The claim and the in-flight count answer different questions.
        body = _tracked_local_stream(
            body,
            get_settings(),
            tier=(
                (settings.provider_base_url, provider)
                if ollama_admin.is_ollama(settings.provider_base_url)
                else None
            ),
            lock_timeout=settings.local_tier_lock_timeout_seconds,
            keep_alive=settings.provider_keep_alive,
        )
        return StreamingResponse(
            body,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Non-streaming responses hold the tier just as a stream does; a completion
    # that takes minutes to prefill is exactly when an escalation elsewhere
    # would like to evict the model it is prefilling on.
    _local_stream_started()
    try:
        # Same shape as the streaming path: the engine wraps the call, the
        # tier lock still guards it. `tier_lock.hold` landed after this branch
        # forked and stops a concurrent escalation swapping the model out from
        # under an in-flight completion.
        async def _complete():
            if context_prepared is not None:
                runtime = _get_claude_context_runtime(settings)
                return await runtime.run_complete_once(
                    context_prepared.request_hash,
                    lambda: client.complete(payload),
                )
            return await client.complete(payload)

        if ollama_admin.is_ollama(settings.provider_base_url):
            async with tier_lock.hold(
                settings.provider_base_url,
                provider,
                timeout=settings.local_tier_lock_timeout_seconds,
            ):
                resp = await _complete()
        else:
            resp = await _complete()
    except ProviderError as e:
        logger.error("Provider error %s: %s", e.status_code, e.message)
        raise HTTPException(status_code=e.status_code, detail=e.message)
    except httpx.TransportError as e:
        # `except ProviderError` covers only a status the provider actually
        # returned. A transport failure against the LOCAL provider matched
        # nothing and escaped to uvicorn, whose only answer is a bare 500 —
        # rendered by Claude Code as `API Error: 500 Internal server error`,
        # with no line in the router log naming the tier or the timeout. It
        # fired 62 times between 2026-08-26 and 2026-09-02, almost all of them
        # `ReadTimeout` on a tier still prefilling past the 600s read budget.
        #
        # 504 for a timeout, 502 otherwise: both are truthful about a gateway
        # that could not reach its backend, and both keep the client's own
        # retry logic running instead of surfacing a server-side mystery.
        status = 504 if isinstance(e, httpx.TimeoutException) else 502
        logger.warning(
            "Provider transport failure on %s (%s): %s", provider, type(e).__name__, e,
        )
        raise HTTPException(
            status_code=status, detail=f"local provider {provider} unreachable: {e}"
        ) from e
    else:
        result = nim_response_to_anthropic(
            resp, req, msg_id, settings.provider_strip_inline_thinking
        )
        usage = result.get("usage", {})
        logger.info(
            "← %s [%s] stop=%s out_tokens=%s in_tokens=%s",
            provider, mode,
            result.get("stop_reason"),
            usage.get("output_tokens"),
            usage.get("input_tokens"),
        )
        _note_provider_count(provider, est_in, usage.get("input_tokens"), settings)
        if settings.provider_keep_alive and ollama_admin.is_ollama(settings.provider_base_url):
            ollama_admin.clamp_soon(
                settings.provider_base_url, provider, settings.provider_keep_alive
            )
        return result
    finally:
        due = _local_stream_ended()
        try:
            if due:
                await _release_deferred(due, get_settings())
            await _drain_deferred_evictions()
        except Exception:  # housekeeping must not mask the response
            logger.exception("deferred tier release failed")


async def _stream(
    client: ProviderClient,
    payload: dict,
    msg_id: str,
    req: MessagesRequest,
    input_tokens: int,
    provider: str,
    strip_inline_thinking: bool = False,
    window_settings: Settings | None = None,
) -> AsyncIterator[str]:
    # Backends that leave <think> tags in `content` rather than filling
    # `reasoning`; see Settings.provider_strip_inline_thinking.
    state: dict = {"strip_inline_thinking": strip_inline_thinking}
    pending: asyncio.Task | None = None
    try:
        # Open the SSE conversation immediately and heartbeat while waiting:
        # a local model prefilling a big prompt (e.g. 50K-token full-harness
        # session) emits NOTHING for minutes, and a byte-silent stream gets
        # killed + retried by the client at ~120s, doubling every cold prefill.
        for event in start_stream_events(state, msg_id, req, input_tokens):
            yield event

        aiter = client.stream(payload).__aiter__()
        while True:
            if pending is None:
                pending = asyncio.ensure_future(aiter.__anext__())
            try:
                chunk = await asyncio.wait_for(asyncio.shield(pending), timeout=15.0)
            except asyncio.TimeoutError:
                yield 'event: ping\ndata: {"type": "ping"}\n\n'
                continue
            except StopAsyncIteration:
                pending = None
                break
            pending = None
            if isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
                state["provider_prompt_tokens"] = chunk["usage"].get("prompt_tokens")
            for event in stream_openai_to_anthropic(chunk, state, msg_id, req, input_tokens):
                yield event
        logger.info("← %s [stream] done in_tokens=%s provider_in=%s", provider, input_tokens,
                    state.get("provider_prompt_tokens"))
        if window_settings is not None:
            _note_provider_count(provider, input_tokens, state.get("provider_prompt_tokens"), window_settings)
    except ProviderError as e:
        logger.error("Provider stream error %s: %s", e.status_code, e.message)
        yield f"event: error\ndata: {json.dumps({'type':'error','error':{'type':'api_error','message':e.message}})}\n\n"
    except httpx.TransportError as e:
        # The streaming twin of the `client.complete` gap below. Headers went
        # out with the first heartbeat, so there is no status left to send —
        # but an error EVENT still fits the SSE conversation, and letting the
        # exception escape the generator instead makes uvicorn tear the
        # connection down (`The response stopped arriving`) with the tier and
        # the timeout named nowhere.
        logger.warning(
            "Provider stream transport failure on %s (%s): %s",
            provider, type(e).__name__, e,
        )
        message = f"local provider {provider} unreachable: {e}"
        yield f"event: error\ndata: {json.dumps({'type':'error','error':{'type':'api_error','message':message}})}\n\n"
    finally:
        if pending is not None:
            pending.cancel()


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request, settings: Settings = Depends(get_settings)):
    body = await _read_bounded_body(request, settings)
    # `resolve_model_route`, not a raw MODEL_ROUTES lookup: the completions path
    # resolves case-insensitively, so a plain membership test here disagreed with
    # it. `/model Qwen` then ran its COMPLETIONS locally while relaying every
    # count_tokens body — the whole transcript, on nearly every turn — to
    # Anthropic. A session that is locally served, and says it is, must not
    # mirror its conversation to a third party.
    if (settings.router_mode == "hybrid"
            and resolve_model_route(_model_from_body(body)) is None):
        # While the failover breaker is open, count locally instead of failing.
        if not (settings.failover_to_local and get_breaker(settings).open):
            relayed = await _guarded_passthrough(request, body, settings)
            if relayed is not None:
                return relayed
            # Upstream is unreachable. Fall through to the local counter rather
            # than failing the request: counting is arithmetic over the body, so
            # unlike a completion it needs no model, no tier and no GPU. This is
            # the one passthrough that can always answer offline, and answering
            # keeps a session usable through a blip the breaker has not yet
            # opened on.
    req = TokenCountRequest.model_validate_json(body)
    return TokenCountResponse(input_tokens=count_messages(req.messages, req.system, req.tools))


@router.get("/health")
async def health(request: Request, settings: Settings = Depends(get_settings)):
    from .release_health import REVISION
    from .config import load_profile_settings, resolve_model_route
    return {
        "status": "ok", "revision": REVISION,
        "active_requests": getattr(request.app.state, "active_requests", 0),
        "default_qwen_model": load_profile_settings(resolve_model_route("qwen")).provider_model,
        "explicit_27b_model": load_profile_settings(resolve_model_route("Qwen 27b")).provider_model,
        "failover_model": load_profile_settings(settings.failover_profile).provider_model,
        "codex_local_model": settings.codex_local_model,
    }


# Catch-all LAST: in hybrid mode any endpoint we don't handle locally
# (/v1/models, future API surfaces, …) forwards to the real Anthropic API so
# the proxy is transparent to Claude Code.
@router.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
async def passthrough_any(path: str, request: Request, settings: Settings = Depends(get_settings)):
    if settings.router_mode != "hybrid":
        raise HTTPException(status_code=404, detail="Not found")
    # /backend-api is ChatGPT's namespace. codex_routes serves the few paths Codex
    # needs; anything else there carries a ChatGPT login that must not be relayed
    # to Anthropic. This also catches a known path called with the wrong method.
    if path.lstrip("/").split("/", 1)[0].lower() == "backend-api":
        raise HTTPException(status_code=404, detail="Unsupported ChatGPT route")
    relayed = await _guarded_passthrough(
        request, await _read_bounded_body(request, settings), settings
    )
    if relayed is None:
        # No local equivalent for an arbitrary endpoint, so the failure has to
        # surface — but as a 502 the client can retry, not a dropped connection.
        raise HTTPException(status_code=502, detail="Anthropic unreachable")
    return relayed
