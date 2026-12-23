#!/usr/bin/env python3
"""Weekly usage and savings report for Claude, Codex, and local models.

Measures usage over the trailing window from Claude and Codex transcript JSONLs
with OpenRouter-routed turns identified from their provider/model IDs:

  local routing   turns served by qwen* through the :8083 router — zero cloud
                  tokens; counterfactual uses comparable OpenRouter rates for
                  Codex and Claude separately.
  prompt caching  cache_read tokens billed at 0.1x input, net of the 1.25x/2x
                  write premium actually paid.
  OpenRouter      measured Claude and Codex transcript usage, kept separate
                  from local open-source routing and subscription savings.
  Codex           measured token usage from ~/.codex/sessions, valued at
                  configurable metered API rates and net of the weekly plan.
  time            per-session active hours (gaps <= ACTIVE_GAP_MIN count as
                  work), summed across sessions, vs the wall-clock union.

Every number that rests on an assumption says so in the report. A week with no
usage reports zeros — silence is indistinguishable from a broken job.

Usage: claude-savings-report.py [--days N] [--dry-run] [--no-notify] [--email]
"""
import glob, json, os, re, subprocess, sys, time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

HOME          = os.path.expanduser("~")
PROJECTS_DIR  = os.path.join(HOME, ".claude", "projects")
CODEX_SESSIONS_DIR = os.path.join(HOME, ".codex", "sessions")
REPORT_DIR    = os.environ.get("SAVINGS_REPORT_DIR",
                               os.path.join(HOME, "projects", "docs", "reports", "claude-savings"))
ENV_FILE      = os.path.join(HOME, "projects", ".env")
EMAIL_FROM    = os.environ.get("SAVINGS_EMAIL_FROM_ACCOUNT", "")  # connected Gmail account id
EMAIL_TO      = os.environ.get("SAVINGS_EMAIL_TO", "")

# --- assumptions, all overridable by env ------------------------------------
DAYS               = 7
ACTIVE_GAP_MIN     = float(os.environ.get("SAVINGS_ACTIVE_GAP_MIN", 10))
# Counterfactual model for locally-served turns (sessions default to Opus 5).
COUNTERFACTUAL     = os.environ.get("SAVINGS_COUNTERFACTUAL", "claude-opus-5")
# Human needs at least as long as the agent's active time to do the same work.
HOURS_MULTIPLIER   = float(os.environ.get("SAVINGS_HOURS_MULTIPLIER", 1.0))
CODEX_INPUT_PER_MTOK = float(os.environ.get("SAVINGS_CODEX_INPUT_PER_MTOK", 2.5))
CODEX_CACHED_INPUT_PER_MTOK = float(os.environ.get("SAVINGS_CODEX_CACHED_INPUT_PER_MTOK", 0.25))
CODEX_OUTPUT_PER_MTOK = float(os.environ.get("SAVINGS_CODEX_OUTPUT_PER_MTOK", 15.0))
CODEX_PLAN_COST_MO = float(os.environ.get("SAVINGS_CODEX_PLAN_COST_MO", 200))
# OpenRouter GPT-5.6 Sol listed rates at 2026-09-26. These are a comparison
# for local Codex turns, not a claim that those turns would use OpenRouter.
OPENROUTER_CODEX_INPUT_PER_MTOK = float(os.environ.get("SAVINGS_OPENROUTER_CODEX_INPUT_PER_MTOK", 2.0))
OPENROUTER_CODEX_CACHED_INPUT_PER_MTOK = float(os.environ.get("SAVINGS_OPENROUTER_CODEX_CACHED_INPUT_PER_MTOK", 0.2))
OPENROUTER_CODEX_OUTPUT_PER_MTOK = float(os.environ.get("SAVINGS_OPENROUTER_CODEX_OUTPUT_PER_MTOK", 10.0))
# --- the $200 plan benchmark ------------------------------------------------
PLAN_COST_MO       = float(os.environ.get("SAVINGS_PLAN_COST_MO", 200))
# Anthropic's published guidance for Max 20x: ~24-40 Opus-hours/week.
PLAN_OPUS_HRS_LO   = float(os.environ.get("SAVINGS_PLAN_OPUS_HRS_LO", 24))
PLAN_OPUS_HRS_HI   = float(os.environ.get("SAVINGS_PLAN_OPUS_HRS_HI", 40))
LIMIT_PHRASES      = ("Claude usage limit reached",)

# $ per MTok (input, output). Anthropic first-party rates.
# Cache: reads 0.1x input; writes 1.25x (5m TTL) / 2x (1h TTL).
PRICES = {
    "claude-fable-5":   (10.0, 50.0),
    "claude-mythos-5":  (10.0, 50.0),
    "claude-opus-5":    (5.0, 25.0),
    "claude-opus-4-8":  (5.0, 25.0),
    "claude-opus-4-7":  (5.0, 25.0),
    "claude-opus-4-6":  (5.0, 25.0),
    "claude-sonnet-5":  (3.0, 15.0),   # intro 2/10 through 2026-08-31, handled below
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
SONNET5_INTRO_UNTIL = datetime(2026, 8, 31, tzinfo=timezone.utc)
ALIASES = {"opus": "claude-opus-5", "sonnet": "claude-sonnet-5", "haiku": "claude-haiku-4-5"}
SKIP_MODELS = {"<synthetic>", "PAY_PER_EVENT", ""}
LOCAL_PREFIXES = ("qwen", "gemma", "llama", "phi")

# Send is one shot a week, so a transport blip costs the whole report. Retry a
# few times with backoff — but GMAIL_SEND_EMAIL is NOT idempotent, so only
# failures that prove no request was ever submitted may be repeated. See
# _transient_send for why the ambiguous ones are excluded.
# llm-jury's frontier ladder spends on OpenRouter, and none of it appears in a
# Claude or Codex transcript — llm-jury runs its own process. It reaches this
# report as a ledger llm-jury appends, never as its API key: backdoor holding
# another system's credential is what got the old integration removed
# (2026-08-26), and an account-wide total could not be attributed anyway.
LLMJURY_SPEND_LEDGER = os.environ.get(
    "LLMJURY_SPEND_LEDGER", os.path.join(HOME, ".llmjury", "spend.jsonl"))

SEND_ATTEMPTS = int(os.environ.get("SAVINGS_SEND_ATTEMPTS", 4))
SEND_BACKOFF_SECONDS = float(os.environ.get("SAVINGS_SEND_BACKOFF_SECONDS", 15))
# Matched against the CLI's stderr. These are all "never reached the server".
# Every one of these happens BEFORE a request is put on the wire: DNS could not
# be resolved, or the TCP connection was refused outright. Repeating them cannot
# duplicate a message because none was ever sent.
#
# Deliberately absent: ECONNRESET, "socket hang up", ETIMEDOUT and any generic
# timeout. Those can all occur AFTER Gmail accepted the send and before the
# client saw the response, so retrying them can mail the same weekly report
# twice. A duplicate report is a worse failure than a late one, and the outage
# that actually took this job down was `getaddrinfo ENOTFOUND` — squarely in
# the safe set.
_TRANSIENT_MARKERS = ("enotfound", "eai_again", "econnrefused", "getaddrinfo")


def price_for(model, now):
    if model == "claude-sonnet-5" and now <= SONNET5_INTRO_UNTIL:
        return (2.0, 10.0)
    if model in PRICES:
        return PRICES[model]
    # date-suffixed ids (claude-haiku-4-5-20251001) and unknown claude models
    for known in PRICES:
        if model.startswith(known):
            return price_for(known, now)
    return (5.0, 25.0)  # unknown claude-* fallback, opus-tier


def is_local(model):
    """True for a turn served by local weights, however the id is spelled.

    Two spellings reach the transcript. A bare tag (`qwen`, `gemma3:12b`) is
    matched by prefix. A CATALOG ALIAS is not: Claude Code validates the session
    model against its compiled catalog, so the `qwen` launcher registers local
    weights under a claude-* name (`ollama cp`) and the transcript records
    `claude-qwen-27b`. A prefix test misses that, `price_for` then falls through
    to its unknown-claude opus-tier fallback, and a turn that cost nothing is
    billed as cloud spend — which both invents cost and hides the saving.

    So also accept the alias shape the launcher owns — `claude-<local family>` —
    and ONLY that shape. Matching a local family anywhere in the id swept up
    hosted routing like `openrouter-meta-llama-3.1-70b`, which costs real money;
    booking that as free local inference would hide OpenRouter spend and inflate
    the saving, the same error this rule exists to remove, pointing the other
    way. `claude-haiku-4-5-20251001` has no local family after `claude-` and
    stays cloud.
    """
    lowered = model.lower()
    if lowered.startswith(LOCAL_PREFIXES):
        return True
    if not lowered.startswith("claude-"):
        return False
    return lowered[len("claude-"):].startswith(LOCAL_PREFIXES)


def llmjury_spend(days, now=None):
    """Sum llm-jury's metered spend over the window from its ledger.

    Returns `available: False` rather than zero when the ledger is absent. The
    two are different claims — "llm-jury spent nothing" and "nobody told us" —
    and reporting the second as the first is how a broken producer becomes an
    invisible one.
    """
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    if not os.path.exists(LLMJURY_SPEND_LEDGER):
        return {"available": False, "usd": 0.0, "calls": 0, "by_model": {},
                "avoided_usd": 0.0, "subscription_calls": 0}
    usd, calls, by_model = 0.0, 0, defaultdict(float)
    # Metered spend and avoided spend are summed apart and never added: one is
    # money that left, the other is money that did not. llm-jury tags the second
    # kind `billing: "subscription"` with cost_usd 0.0 and an estimated
    # avoided_usd (its CLIs return text, not token counts).
    avoided, sub_calls = 0.0, 0
    try:
        with open(LLMJURY_SPEND_LEDGER) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    ts = datetime.fromisoformat(rec["ts"])
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if ts < cutoff or ts > now:
                        continue
                    # Inside the guard: a well-formed line can still carry an
                    # unusable value, and `float("unknown")` raising here used
                    # to abort the whole weekly report over one bad record.
                    cost = float(rec.get("cost_usd") or 0.0)
                    model = str(rec.get("model", "unknown"))
                except Exception:
                    # A partial append or a hand-edit must not lose the rest of
                    # the file: one bad line is not a broken ledger.
                    continue
                if str(rec.get("billing", "")).lower() == "subscription":
                    avoided += float(rec.get("avoided_usd") or 0.0)
                    sub_calls += 1
                elif rec.get("backend") == "ollama":
                    continue
                else:
                    usd += cost
                    calls += 1
                    by_model[model] += cost
    except OSError:
        return {"available": False, "usd": 0.0, "calls": 0, "by_model": {},
                "avoided_usd": 0.0, "subscription_calls": 0}
    return {"available": True, "usd": usd, "calls": calls, "by_model": dict(by_model),
            "avoided_usd": avoided, "subscription_calls": sub_calls}


def openrouter_usage(per_model):
    """Return transcript usage whose model ID includes an OpenRouter provider."""
    return {model: usage for model, usage in per_model.items()
            if "/" in model and not is_local(model)}


def count_real_limit_hits(line):
    """A genuine 'Claude usage limit reached' throttle, not the phrase echoed
    back inside a tool_result/tool_use blob (e.g. this script's own grep
    output, or a file a session happened to read)."""
    try:
        d = json.loads(line)
    except Exception:
        return 0
    if d.get("type") == "system":
        text = str(d.get("content") or "")
        return sum(text.count(p) for p in LIMIT_PHRASES)
    if d.get("type") in ("user", "assistant"):
        content = (d.get("message") or {}).get("content")
        if isinstance(content, str):
            return sum(content.count(p) for p in LIMIT_PHRASES)
        if isinstance(content, list):
            n = 0
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") in ("tool_result", "tool_use"):
                    continue  # echoed shell/tool output, not a real throttle
                text = str(block.get("text") or "")
                n += sum(text.count(p) for p in LIMIT_PHRASES)
            return n
    return 0


def parse_ts(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def cost_usd(tok, now):
    """Cloud cost of a token bucket dict at its model's prices."""
    inp, outp = price_for(tok["model"], now)
    return (tok["input"] * inp
            + tok["output"] * outp
            + tok["cache_read"] * inp * 0.1
            + tok["cache_w5m"] * inp * 1.25
            + tok["cache_w1h"] * inp * 2.0) / 1e6


def counterfactual_usd(tok, now):
    """Same turns billed to the counterfactual cloud model, same cache behavior."""
    t = dict(tok); t["model"] = COUNTERFACTUAL
    return cost_usd(t, now)


def scan(days, now=None, strict=False, cutoff=None):
    now = now or datetime.now(timezone.utc)
    cutoff = cutoff or now - timedelta(days=days)
    per_model = defaultdict(lambda: {"model": "", "input": 0, "output": 0, "cache_read": 0,
                                     "cache_w5m": 0, "cache_w1h": 0, "turns": 0})
    seen = set()
    limit_events = 0
    session_ts = defaultdict(list)   # transcript file -> [datetime]
    files = glob.glob(os.path.join(PROJECTS_DIR, "**", "*.jsonl"), recursive=True)
    scanned = 0
    for path in files:
        try:
            if datetime.fromtimestamp(os.path.getmtime(path), timezone.utc) < cutoff:
                continue
        except OSError:
            continue
        scanned += 1
        with open(path, errors="replace") as fh:
            for line in fh:
                if any(p in line for p in LIMIT_PHRASES):
                    limit_events += count_real_limit_hits(line)
                if '"assistant"' not in line or '"usage"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    if strict:
                        raise ValueError(f"invalid Claude usage line in {path}")
                    continue
                if d.get("type") != "assistant":
                    continue
                ts = parse_ts(d.get("timestamp", ""))
                if ts is None or ts < cutoff or ts >= now:
                    continue
                msg = d.get("message") or {}
                usage = msg.get("usage") or {}
                if not usage:
                    continue
                model = ALIASES.get(msg.get("model", ""), msg.get("model", ""))
                if model in SKIP_MODELS:
                    continue
                key = (msg.get("id") or d.get("uuid"), d.get("requestId"))
                if key in seen:
                    continue
                seen.add(key)
                cc = usage.get("cache_creation") or {}
                t = per_model[model]
                t["model"] = model
                t["input"]      += usage.get("input_tokens", 0) or 0
                t["output"]     += usage.get("output_tokens", 0) or 0
                t["cache_read"] += usage.get("cache_read_input_tokens", 0) or 0
                w5 = cc.get("ephemeral_5m_input_tokens")
                w1 = cc.get("ephemeral_1h_input_tokens")
                if w5 is None and w1 is None:
                    w5 = usage.get("cache_creation_input_tokens", 0) or 0
                t["cache_w5m"] += w5 or 0
                t["cache_w1h"] += w1 or 0
                t["turns"] += 1
                session_ts[path].append(ts)
    return now, per_model, session_ts, scanned, limit_events


def scan_codex(cutoff, sessions_dir=CODEX_SESSIONS_DIR, end=None, strict=False):
    """Read incremental Codex usage without double-counting repeated snapshots."""
    per_model = defaultdict(lambda: {"model": "", "input": 0, "output": 0,
                                     "cache_read": 0, "cache_w5m": 0,
                                     "cache_w1h": 0, "turns": 0})
    scanned = 0
    patterns = [os.path.join(sessions_dir, "**", "*.jsonl")]
    if sessions_dir == CODEX_SESSIONS_DIR:
        patterns.append(os.path.join(HOME, ".codex", "archived_sessions", "*.jsonl"))
    paths = set().union(*(glob.glob(pattern, recursive=True) for pattern in patterns))
    for path in paths:
        try:
            if datetime.fromtimestamp(os.path.getmtime(path), timezone.utc) < cutoff:
                continue
        except OSError:
            continue
        scanned += 1
        model = "unknown-codex"
        seen_totals = set()
        with open(path, errors="replace") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except Exception:
                    if strict:
                        raise ValueError(f"invalid Codex transcript line in {path}")
                    continue
                ts = parse_ts(record.get("timestamp", ""))
                if ts is None or (end is not None and ts >= end):
                    continue
                payload = record.get("payload") or {}
                if record.get("type") == "turn_context":
                    model = payload.get("model") or model
                    continue
                if record.get("type") != "event_msg" or payload.get("type") != "token_count":
                    continue
                info = payload.get("info") or {}
                usage = info.get("last_token_usage") or {}
                total = info.get("total_token_usage") or {}
                if not usage:
                    continue
                total_key = json.dumps(total, sort_keys=True)
                if total_key in seen_totals:
                    continue
                seen_totals.add(total_key)
                if ts < cutoff:
                    continue
                bucket = per_model[model]
                bucket["model"] = model
                bucket["input"] += usage.get("input_tokens", 0) or 0
                bucket["output"] += usage.get("output_tokens", 0) or 0
                bucket["cache_read"] += usage.get("cached_input_tokens", 0) or 0
                bucket["turns"] += 1
    return per_model, scanned


def codex_plan_savings(per_model, input_per_mtok=CODEX_INPUT_PER_MTOK,
                       cached_input_per_mtok=CODEX_CACHED_INPUT_PER_MTOK,
                       output_per_mtok=CODEX_OUTPUT_PER_MTOK,
                       weekly_plan_cost=None):
    """Return Codex metered API value and savings after the subscription."""
    if weekly_plan_cost is None:
        weekly_plan_cost = CODEX_PLAN_COST_MO * 12 / 52
    value = 0.0
    for usage in per_model.values():
        cached = min(usage["cache_read"], usage["input"])
        uncached = usage["input"] - cached
        value += (uncached * input_per_mtok + cached * cached_input_per_mtok
                  + usage["output"] * output_per_mtok) / 1e6
    return value, max(0.0, value - weekly_plan_cost)


def merge_usage(*groups):
    merged = defaultdict(lambda: {"model": "", "input": 0, "output": 0,
                                  "cache_read": 0, "cache_w5m": 0,
                                  "cache_w1h": 0, "turns": 0})
    for group in groups:
        for model, usage in group.items():
            bucket = merged[model]
            bucket["model"] = model
            for field in ("input", "output", "cache_read", "cache_w5m", "cache_w1h", "turns"):
                bucket[field] += usage[field]
    return merged


def active_hours(session_ts, gap_min):
    """(sum of per-session active hours, wall-clock union hours)."""
    gap = timedelta(minutes=gap_min)
    per_session_total = 0.0
    intervals = []
    for ts_list in session_ts.values():
        ts_list.sort()
        start = prev = ts_list[0]
        for ts in ts_list[1:]:
            if ts - prev > gap:
                per_session_total += (prev - start).total_seconds()
                start = ts
            prev = ts
        per_session_total += (prev - start).total_seconds()
        intervals.append((ts_list[0], ts_list[-1]))
    # wall-clock union of session spans
    union_secs = 0.0
    cur_s = cur_e = None
    for s, e in sorted(intervals):
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            union_secs += (cur_e - cur_s).total_seconds()
            cur_s, cur_e = s, e
    if cur_s is not None:
        union_secs += (cur_e - cur_s).total_seconds()
    return per_session_total / 3600.0, union_secs / 3600.0


def md_to_html(md):
    """Minimal markdown -> HTML: headers, bold, pipe tables, hr, paragraphs.
    No external dependency for a script that only ever renders its own output."""
    lines = md.splitlines()
    html, i, in_table = [], 0, False
    def inline(s):
        while "**" in s:
            s = s.replace("**", "<b>", 1).replace("**", "</b>", 1)
        return s
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            html.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>")
        elif line.strip() == "---":
            html.append("<hr>")
        elif line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                i += 1; continue  # separator row
            if not in_table:
                html.append('<table style="border-collapse:collapse;width:100%">'); in_table = True
            tag = "th" if not html or "<table" in html[-1] else "td"
            row = "".join(f'<{tag} style="border:1px solid #ddd;padding:4px 8px;text-align:left">{inline(c)}</{tag}>' for c in cells)
            html.append(f"<tr>{row}</tr>")
        else:
            if in_table:
                html.append("</table>"); in_table = False
            if line.strip():
                html.append(f"<p>{inline(line)}</p>")
        i += 1
    if in_table:
        html.append("</table>")
    return ('<div style="font-family:-apple-system,Helvetica,Arial,sans-serif;font-size:14px;'
           'line-height:1.5;color:#1a1a1a">' + "\n".join(html) + "</div>")


def build_savings_email_md(s, week_of, today):
    """Savings-only email body with each model path shown separately."""
    def llmjury_row():
        j = s.get("llmjury") or {}
        if not j.get("available"):
            # Say which producer is silent, so a stopped ledger is a visible
            # fact rather than a quiet zero.
            return "| llm-jury (OpenRouter) | Ledger unavailable | Ledger unavailable |"
        return (f"| llm-jury (OpenRouter) | {j['calls']} calls | "
                f"${j['usd']:,.2f} metered |")

    def openrouter_row(client):
        turns = s[f"openrouter_{client}_turns"]
        tokens = s[f"openrouter_{client}_tokens"]
        label = client.title()
        if turns:
            return f"| OpenRouter via {label} | {turns} | {fmt_tok(tokens)} |"
        return f"| OpenRouter via {label} | 0 | 0 |"

    lines = [
        f"# ${s['usd_saved']:,.2f} not spent this week ({week_of} to {today})",
        "",
        "| Source | $ saved | How |",
        "|---|---|---|",
        f"| Local agents via Codex | ${s['local_codex_saved']:,.2f} | "
        f"{s['local_codex_turns']} measured turns; OpenRouter GPT-5.6 Sol rate snapshot |",
        f"| Local agents via Claude | ${s['local_claude_saved']:,.2f} | "
        f"{s['local_claude_turns']} measured turns; OpenRouter {COUNTERFACTUAL} rate snapshot |",
        (f"| Subscription frontier calls | ${s['llmjury']['avoided_usd']:,.2f} | "
         f"{s['llmjury']['subscription_calls']} estimated llm-jury calls that avoided OpenRouter billing |"
         if (s.get('llmjury') or {}).get('available') else
         "| Subscription frontier calls | Unknown | llm-jury ledger unavailable |"),
        "",
        f"**Estimated total not spent: ${s['usd_saved']:,.2f}.**",
        f"Codex plan value: ${s['codex_saved']:,.2f}; this is separate from savings.",
        "",
        f"(Not counted above: {s['cache_rate']:.1f}% of input tokens ran from cache this week — "
        f"real efficiency, but not $ saved, since the plan is flat-rate with no per-token bill.)",
        "",
        "## Local-agent usage",
        "",
        "| Client | Turns | Tokens |",
        "|---|---|---|",
        f"| Local models via Claude | {s['local_claude_turns']} | "
        f"{fmt_tok(s['local_claude_tokens'])} |",
        f"| Local models via Codex | {s['local_codex_turns']} | "
        f"{fmt_tok(s['local_codex_tokens'])} |",
        "",
        "## OpenRouter usage",
        "",
        "| Client | Turns | Tokens |",
        "|---|---|---|",
        openrouter_row("claude"),
        openrouter_row("codex"),
        llmjury_row(),
        "",
        "OpenRouter usage stays outside the savings total because only transcript-attributed "
        "usage is available here.",
        "",
        "---",
        "*Full weekly breakdown (usage, plan value, working time) is in the saved report.*",
        "",
    ]
    return "\n".join(lines)


def _transient_send(result):
    """True only when the request provably never reached Composio.

    Three outcomes, and only one is safe to repeat:

      answered rejection  the server replied "no" (bad recipient, revoked
                          account). It will reply identically next time, so a
                          retry only delays an honest failure.
      ambiguous failure   the connection died mid-flight, or the client gave
                          up waiting. Gmail may already have accepted the
                          message. GMAIL_SEND_EMAIL is not idempotent, so
                          retrying risks a duplicate report.
      unsubmitted failure DNS did not resolve, or the connection was refused.
                          Nothing was sent, so the next attempt is a clean
                          first try.

    `result is None` means the call raised — a client timeout — which is
    ambiguous, not safe.
    """
    if result is None:
        return False
    if result.returncode == 0:
        return False
    blob = f"{result.stdout}\n{result.stderr}".lower()
    return any(marker in blob for marker in _TRANSIENT_MARKERS)


def send_weekly_email(savings, week_of, today, dry):
    if not (EMAIL_FROM and EMAIL_TO):
        print("email skipped: set SAVINGS_EMAIL_FROM_ACCOUNT and SAVINGS_EMAIL_TO", file=sys.stderr)
        return False
    key = None
    try:
        with open(ENV_FILE) as fh:
            key = next((l.split("=", 1)[1].strip() for l in fh
                       if l.startswith("TMN_COMPOSIO_API_KEY=")), None)
    except OSError:
        pass
    if not key:
        print("email skipped: TMN_COMPOSIO_API_KEY not found", file=sys.stderr)
        return False
    subject = (f"${savings['usd_saved']:,.2f} not spent this week — AI model report "
               f"({week_of} to {today})")
    body_html = md_to_html(build_savings_email_md(savings, week_of, today))
    if dry:
        print(f"\n[dry-run] would email '{subject}' to {EMAIL_TO} from {EMAIL_FROM}", file=sys.stderr)
        return True
    env = dict(os.environ, COMPOSIO_API_KEY=key)
    payload = json.dumps({"recipient_email": EMAIL_TO, "subject": subject,
                          "body": body_html, "is_html": True})
    last = ""
    for attempt in range(1, SEND_ATTEMPTS + 1):
        result = None
        try:
            result = subprocess.run(["composio", "execute", "GMAIL_SEND_EMAIL",
                                     "--account", EMAIL_FROM, "-d", payload],
                                    capture_output=True, text=True, timeout=60, env=env)
        except subprocess.TimeoutExpired:
            last = "composio execute timed out after 60s"
        else:
            try:
                if json.loads(result.stdout).get("successful", False):
                    if attempt > 1:
                        print(f"email sent on attempt {attempt}", file=sys.stderr)
                    return True
            except Exception:
                pass
            last = f"{result.stdout}\n{result.stderr}".strip()
        if not _transient_send(result):
            why = ("the server answered" if result is not None and result.returncode == 0
                   else "delivery is ambiguous, so a retry could duplicate the report")
            print(f"email send not retried ({why}): {last}", file=sys.stderr)
            return False
        if attempt < SEND_ATTEMPTS:
            delay = SEND_BACKOFF_SECONDS * (2 ** (attempt - 1))
            print(f"email send attempt {attempt}/{SEND_ATTEMPTS} hit a transport "
                  f"error, retrying in {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)
    print(f"email send failed after {SEND_ATTEMPTS} attempts: {last}", file=sys.stderr)
    return False


def fmt_tok(n):
    if n >= 1e9: return f"{n/1e9:.2f}B"
    if n >= 1e6: return f"{n/1e6:.1f}M"
    if n >= 1e3: return f"{n/1e3:.0f}K"
    return str(n)


def main():
    days = DAYS
    if "--days" in sys.argv:
        days = int(sys.argv[sys.argv.index("--days") + 1])
    dry = "--dry-run" in sys.argv
    notify = "--no-notify" not in sys.argv and not dry
    # The scheduled email uses a complete local snapshot. A manual run must
    # opt in explicitly so this narrower transcript report cannot mail an
    # undercount when standalone Qwen has run.
    send_email = "--email" in sys.argv and "--no-email" not in sys.argv
    sent = False

    now, per_model, session_ts, scanned, limit_events = scan(days)
    cutoff = now - timedelta(days=days)
    codex_models, codex_scanned = scan_codex(cutoff)
    claude_openrouter = openrouter_usage(per_model)
    codex_openrouter = openrouter_usage(codex_models)
    cloud = {m: t for m, t in per_model.items()
             if not is_local(m) and m not in claude_openrouter}
    claude_local = {m: t for m, t in per_model.items() if is_local(m)}
    codex_cloud = {m: t for m, t in codex_models.items()
                   if not is_local(m) and m not in codex_openrouter}
    codex_local = {m: t for m, t in codex_models.items() if is_local(m)}
    local = merge_usage(claude_local, codex_local)

    # 1. local routing savings
    local_tokens = sum(t["input"] + t["output"] + t["cache_read"] + t["cache_w5m"] + t["cache_w1h"]
                       for t in local.values())
    local_claude_saved = sum(counterfactual_usd(t, now) for t in claude_local.values())
    local_codex_saved = codex_plan_savings(
        codex_local, input_per_mtok=OPENROUTER_CODEX_INPUT_PER_MTOK,
        cached_input_per_mtok=OPENROUTER_CODEX_CACHED_INPUT_PER_MTOK,
        output_per_mtok=OPENROUTER_CODEX_OUTPUT_PER_MTOK,
        weekly_plan_cost=0)[0]
    local_saved = local_claude_saved + local_codex_saved
    local_turns = sum(t["turns"] for t in local.values())
    local_claude_turns = sum(t["turns"] for t in claude_local.values())
    local_claude_tokens = sum(t["input"] + t["output"] + t["cache_read"]
                              + t["cache_w5m"] + t["cache_w1h"]
                              for t in claude_local.values())
    local_codex_turns = sum(t["turns"] for t in codex_local.values())
    local_codex_tokens = sum(t["input"] + t["output"] + t["cache_read"]
                             + t["cache_w5m"] + t["cache_w1h"]
                             for t in codex_local.values())

    # 2. OpenRouter usage from Claude and Codex transcripts.
    openrouter_claude_turns = sum(t["turns"] for t in claude_openrouter.values())
    openrouter_claude_tokens = sum(t["input"] + t["output"] + t["cache_read"]
                                   for t in claude_openrouter.values())
    openrouter_codex_turns = sum(t["turns"] for t in codex_openrouter.values())
    openrouter_codex_tokens = sum(t["input"] + t["output"] + t["cache_read"]
                                  for t in codex_openrouter.values())
    # 3. Codex plan savings from transcript token counts
    codex_value, codex_saved = codex_plan_savings(codex_cloud)
    codex_turns = sum(t["turns"] for t in codex_cloud.values())
    codex_tokens = sum(t["input"] + t["output"] for t in codex_cloud.values())
    codex_plan_wk = CODEX_PLAN_COST_MO * 12 / 52

    # 4. cache savings (net of write premium actually paid)
    cache_read_tok = sum(t["cache_read"] for t in cloud.values())
    cache_saved = cache_premium = 0.0
    for t in cloud.values():
        inp, _ = price_for(t["model"], now)
        cache_saved   += t["cache_read"] * inp * 0.9 / 1e6
        cache_premium += (t["cache_w5m"] * 0.25 + t["cache_w1h"] * 1.0) * inp / 1e6
    cache_net = cache_saved - cache_premium
    # full-price input tokens effectively avoided
    cache_tok_equiv = int(cache_read_tok * 0.9)

    # 5. actual Claude cloud spend for context
    cloud_cost = sum(cost_usd(t, now) for t in cloud.values())
    cloud_turns = sum(t["turns"] for t in cloud.values())
    cloud_tokens = sum(t["input"] + t["output"] + t["cache_read"]
                       + t["cache_w5m"] + t["cache_w1h"] for t in cloud.values())

    # 6. Claude working time
    agent_hours, wall_hours = active_hours(session_ts, ACTIVE_GAP_MIN) if session_ts else (0.0, 0.0)
    human_hours = agent_hours * HOURS_MULTIPLIER
    parallelism = (agent_hours / wall_hours) if wall_hours else 0.0

    # Caching is deliberately excluded from $ saved: on a flat-rate Max plan
    # there is no per-token bill for cache to discount off of, so a cache-read
    # counterfactual against API list price isn't money that ever left (or
    # would have left) your account. It's tracked separately as an efficiency
    # stat (more work fit in the same session/quota), never as dollars.
    tokens_saved = local_tokens + codex_tokens
    # Three different claims, deliberately NOT one number.
    #
    #   measured    money that would have been spent and was not, because local
    #               weights served the turn. Counterfactual pricing, but the
    #               tokens are measured.
    #   avoided     frontier escalations a subscription absorbed instead of
    #               OpenRouter billing them. Real, but ESTIMATED -- the CLIs
    #               return text, not token counts (see llm-jury's ledger).
    #   plan value  metered API value of Codex work, less the subscription. That
    #               is what the plan is WORTH, not money saved: the plan is paid
    #               either way and no per-token bill existed to avoid.
    #
    # They were previously summed under "saved this week", where plan value
    # dominated: $976.38 of it against $24.63 genuinely saved, overstating the
    # measured figure roughly 40x. A headline nobody can substantiate is worse
    # than three smaller ones that each survive being questioned.
    jury = llmjury_spend(days)
    avoided_usd = float(jury.get("avoided_usd") or 0.0)
    usd_saved = local_saved + avoided_usd
    plan_value_usd = codex_saved

    # plan benchmark
    plan_wk = PLAN_COST_MO * 12 / 52
    leverage = cloud_cost / plan_wk if plan_wk else 0.0
    opus_turns = sum(t["turns"] for m, t in cloud.items()
                     if "opus" in m or "fable" in m or "mythos" in m)
    opus_share = opus_turns / cloud_turns * 100 if cloud_turns else 0.0
    total_input = sum(t["input"] + t["cache_read"] + t["cache_w5m"] + t["cache_w1h"]
                      for t in cloud.values())
    cache_rate = cache_read_tok / total_input * 100 if total_input else 0.0
    hrs_lo = agent_hours / PLAN_OPUS_HRS_HI if PLAN_OPUS_HRS_HI else 0.0
    hrs_hi = agent_hours / PLAN_OPUS_HRS_LO if PLAN_OPUS_HRS_LO else 0.0
    off_plan_usd = local_saved + codex_saved

    week_of = (now - timedelta(days=days)).strftime("%Y-%m-%d")
    today = now.strftime("%Y-%m-%d")

    lines = [
        f"# AI model savings report — week of {week_of} to {today}",
        "",
        f"**${usd_saved:,.2f} not spent this week** — ${local_saved:,.2f} measured "
        f"(local models) + ${avoided_usd:,.2f} estimated (frontier escalations a "
        f"subscription absorbed). Separately: **${plan_value_usd:,.2f} of Codex plan "
        f"value** and **${cloud_cost:,.2f} of API-equivalent Claude work on a "
        f"${plan_wk:,.0f}/wk plan ({leverage:,.0f}x)** — value delivered, not money saved.",
        "",
        f"## The ${PLAN_COST_MO:,.0f} plan vs what you actually got",
        "",
        f"- Plan cost: **${plan_wk:,.2f}/week** (${PLAN_COST_MO:,.0f}/mo Max 20x). Anthropic's "
        f"guidance for this tier: ~{PLAN_OPUS_HRS_LO:g}-{PLAN_OPUS_HRS_HI:g} Opus-hours/week.",
        f"- Delivered: **{agent_hours:,.1f} agent-hours** ({opus_share:.0f}% of turns on "
        f"Opus-class models) — **{hrs_lo:,.1f}-{hrs_hi:,.1f}x the plan's Opus-hour band**.",
        f"- API-equivalent value pushed through the plan: **${cloud_cost:,.2f}** across "
        f"{cloud_turns} turns → **{leverage:,.0f}x** the subscription price.",
        f"- What makes Claude fit inside one plan: **{cache_rate:.1f}% of input tokens came from "
        f"cache** ({fmt_tok(cache_read_tok)} reads), and **${off_plan_usd:,.2f}** of "
        f"estimated savings came from the two paths below.",
        f"- Recorded plan-limit hits in transcripts this week: **{limit_events}** "
        f"(undercount — the CLI does not log every throttle).",
        "",
        "## Money not spent",
        "",
        "| Source | Tokens | $ | Basis |",
        "|---|---|---|---|",
        f"| Open-source models (local) | {fmt_tok(local_tokens)} | ${local_saved:,.2f} | "
        f"{local_turns} Claude/Codex turns served locally; Claude uses OpenRouter "
        f"{COUNTERFACTUAL} and Codex uses OpenRouter GPT-5.6 Sol rate snapshots |",
        (f"| Frontier escalations on a subscription | — | ${avoided_usd:,.2f} | "
         f"{jury['subscription_calls']} llm-jury escalation(s) the Codex/Claude CLI absorbed "
         f"instead of OpenRouter billing them (estimated: the CLIs return text, not token counts) |"
         if jury.get("available") else
         "| Frontier escalations on a subscription | — | Ledger unavailable | "
         "llm-jury has written no spend ledger yet |"),
        f"| **Total not spent** | | **${usd_saved:,.2f}** | |",
        "",
        "## Value delivered — not money saved",
        "",
        "These are what the subscriptions were *worth* this week. The plan is paid either way "
        "and there was no per-token bill to avoid, so counting them as savings would overstate "
        "the figure above by roughly 40x — which this report used to do.",
        "",
        "| Source | Tokens | $ value | Basis |",
        "|---|---|---|---|",
        f"| Codex plan | {fmt_tok(codex_tokens)} | ${plan_value_usd:,.2f} | "
        f"${codex_value:,.2f} metered API value across {codex_turns} responses, less "
        f"${codex_plan_wk:,.2f}/wk plan cost (measured tokens; configurable rates) |",
        f"| Claude plan | {fmt_tok(cloud_tokens)} | ${cloud_cost:,.2f} | "
        f"API-equivalent value across {cloud_turns} turns on a ${plan_wk:,.2f}/wk plan |",
        "",
        f"**Note on caching:** {cache_rate:.1f}% of input tokens this week came from cache "
        f"({fmt_tok(cache_read_tok)} reads, worth ${cache_net:,.2f} against API list price). "
        f"That's **not counted as $ saved** — you're on a flat ${PLAN_COST_MO:,.0f}/mo plan with "
        f"no per-token bill, so there was no charge for caching to discount off of. What caching "
        f"actually buys you is efficiency: more work fits in the same session and weekly limits.",
        "",
        "## Claude working time",
        "",
        f"- Agent active time, summed per session: **{agent_hours:,.1f} h** "
        f"(events ≤ {ACTIVE_GAP_MIN:.0f} min apart count as continuous work)",
        f"- Wall-clock coverage: **{wall_hours:,.1f} h** → {parallelism:.1f} parallel agents on average",
        f"- Estimated human time to do the same work: **{human_hours:,.1f} h** "
        f"(assumes a human needs ≥ {HOURS_MULTIPLIER:g}x the agent's active time)",
        "",
        "## Local-agent usage by client",
        "",
        "| Client | Turns | Tokens |",
        "|---|---|---|",
        f"| Claude | {local_claude_turns} | {fmt_tok(local_claude_tokens)} |",
        f"| Codex | {local_codex_turns} | {fmt_tok(local_codex_tokens)} |",
        "",
        "## OpenRouter usage by client",
        "",
        "| Client | Turns | Tokens | Models |",
        "|---|---|---|---|",
        (f"| Claude | {openrouter_claude_turns} | {fmt_tok(openrouter_claude_tokens)} | "
         f"{', '.join(sorted(claude_openrouter))} |")
        if openrouter_claude_turns else
        "| Claude | 0 | 0 | none |",
        (f"| Codex | {openrouter_codex_turns} | {fmt_tok(openrouter_codex_tokens)} | "
         f"{', '.join(sorted(codex_openrouter))} |")
        if openrouter_codex_turns else
        "| Codex | 0 | 0 | none |",
        "",
        "OpenRouter usage is not included in savings because this report only has "
        "transcript-attributed usage, not governed spend data.",
        "",
        "## Cloud usage by model",
        "",
        "| Model | Turns | Input | Output | Cache read | Cache write | Cost |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, t in sorted(cloud.items(), key=lambda kv: -cost_usd(kv[1], now)):
        lines.append(f"| {m} | {t['turns']} | {fmt_tok(t['input'])} | {fmt_tok(t['output'])} | "
                     f"{fmt_tok(t['cache_read'])} | {fmt_tok(t['cache_w5m'] + t['cache_w1h'])} | "
                     f"${cost_usd(t, now):,.2f} |")
    if local:
        lines += ["", "## Open-source model usage (zero cloud cost)", "",
                  "| Model | Turns | Input | Output |", "|---|---|---|---|"]
        for m, t in sorted(local.items()):
            lines.append(f"| {m} | {t['turns']} | "
                         f"{fmt_tok(t['input'] + t['cache_read'] + t['cache_w5m'] + t['cache_w1h'])} | "
                         f"{fmt_tok(t['output'])} |")
    if codex_cloud:
        lines += ["", "## Codex usage by model", "",
                  "| Model | Responses | Input | Cached input | Output |", "|---|---|---|---|---|"]
        for m, t in sorted(codex_cloud.items()):
            lines.append(f"| {m} | {t['turns']} | {fmt_tok(t['input'])} | "
                         f"{fmt_tok(t['cache_read'])} | {fmt_tok(t['output'])} |")
    lines += ["", "---",
              f"*Scanned {scanned} Claude and {codex_scanned} Codex transcript files; window {days}d; "
              f"generated {now.strftime('%Y-%m-%d %H:%M UTC')}. "
              f"Assumption knobs: SAVINGS_COUNTERFACTUAL, SAVINGS_HOURS_MULTIPLIER, "
              f"SAVINGS_ACTIVE_GAP_MIN, SAVINGS_PLAN_COST_MO, "
              f"SAVINGS_PLAN_OPUS_HRS_LO/HI, "
              f"SAVINGS_CODEX_*_PER_MTOK, SAVINGS_CODEX_PLAN_COST_MO.*", ""]
    report = "\n".join(lines)

    print(report)
    if not dry:
        os.makedirs(REPORT_DIR, exist_ok=True)
        out = os.path.join(REPORT_DIR, f"claude-savings-{today}.md")
        with open(out, "w") as fh:
            fh.write(report)
        latest = os.path.join(REPORT_DIR, "latest.md")
        try:
            if os.path.lexists(latest):
                os.remove(latest)
            os.symlink(out, latest)
        except OSError:
            pass
        print(f"\nwritten: {out}", file=sys.stderr)
    if send_email:
        savings = {"usd_saved": usd_saved, "cache_rate": cache_rate,
                  "local_saved": local_saved, "local_turns": local_turns,
                  "local_claude_saved": local_claude_saved,
                  "local_codex_saved": local_codex_saved,
                  "local_claude_turns": local_claude_turns,
                  "local_claude_tokens": local_claude_tokens,
                  "local_codex_turns": local_codex_turns,
                  "local_codex_tokens": local_codex_tokens,
                  "openrouter_claude_turns": openrouter_claude_turns,
                  "openrouter_claude_tokens": openrouter_claude_tokens,
                  "openrouter_codex_turns": openrouter_codex_turns,
                  "openrouter_codex_tokens": openrouter_codex_tokens,
                  "codex_saved": codex_saved, "codex_turns": codex_turns,
                  "llmjury": llmjury_spend(days)}
        sent = send_weekly_email(savings, week_of, today, dry)
        # Say "would send" on a dry run. This used to print "email sent to
        # <address>" unconditionally, because the dry-run branch returns True
        # before doing anything — so a preview run claimed it had mailed the
        # report to a real person. Nothing was ever sent; the line was a lie.
        if dry:
            print(f"email NOT sent (dry-run) — would go to {EMAIL_TO}", file=sys.stderr)
        else:
            print(f"email {'sent' if sent else 'FAILED'} to {EMAIL_TO}", file=sys.stderr)
    if notify and send_email and not dry and not sent:
        # A silent send failure is how this job went dark: the report was
        # written, the mail never left, and the only evidence was a .err file
        # nobody opens. Say so on screen, where a weekly job's failure is as
        # visible as its success.
        subprocess.run(["osascript", "-e",
                        'display notification "Report written but email FAILED — see '
                        '~/.claude/state/claude-savings-weekly.err" with title '
                        '"AI model savings report"'],
                       capture_output=True)
    elif notify:
        msg = (f"${cloud_cost:,.0f} of API-equivalent work on a ${plan_wk:,.0f}/wk plan "
               f"({leverage:,.0f}x), {agent_hours:,.0f} agent-hours, "
               f"{fmt_tok(tokens_saved)} tokens saved")
        subprocess.run(["osascript", "-e",
                        f'display notification "{msg}" with title "AI model savings report"'],
                       capture_output=True)
    if send_email and not dry and not sent:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
