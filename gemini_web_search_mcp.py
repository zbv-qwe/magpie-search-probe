#!/usr/bin/env python3
"""gemini-web-search: a tiny stdio MCP server for Gemini-native Google Search.

When a client (Antigravity, Claude Code, Codex, ...) needs the web, this MCP
brings its own key and calls a relay's Gemini endpoint directly:

    POST <base>/v1beta/models/<model>:generateContent
    tools: [{"google_search": {}}]

It does NOT go through Magpie's forwarding / proxy-search logic. A result is
only called a search when the response carries groundingMetadata evidence
(webSearchQueries / groundingChunks) — the same evidence standard as the
Gemini row of the websearch-probe tool. An ungrounded 200 answer is reported
as NOT_INVOKED, never as a search result.

Single file, Python 3.9+, standard library only. The key is only ever sent in
a request header; it is never printed (only masked, when needed).

Modes:
    (no args)     run as a stdio MCP server (newline-delimited JSON-RPC 2.0)
    --check       validate required env vars and print a masked config
    --selftest    do one real search against the configured endpoint
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

SERVER_NAME = "gemini-web-search"
SERVER_TITLE = "Gemini Web Search"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL_VERSION = "2025-06-18"

TOOL_NAME = "gemini_web_search"
TOOL_DESCRIPTION = (
    "Search the web through a Gemini API endpoint's native Google Search "
    "grounding (google_search tool). Use it for current facts, news, releases, "
    "docs, prices. Returns a grounded summary with its search queries and "
    "source URLs; fails instead of guessing when the endpoint did not actually "
    "run Google Search."
)
TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "What to search for"},
        "domain": {
            "type": "string",
            "description": "Optional: restrict results to one site, e.g. example.com",
        },
    },
    "required": ["query"],
}

SYSTEM_INSTRUCTION = (
    "You are a web search assistant. Always use Google Search to look up the "
    "user's query. Answer concisely with concrete facts and cite your sources."
)

MAX_BODY = 2_000_000
REQUIRED_VARS = ("GEMINI_API_KEY", "GEMINI_BASE_URL", "GEMINI_MODEL")


# ---------------------------------------------------------------- small helpers

def mask(secret: str) -> str:
    """Mask a key the same way search_probe.mask does: first 6 … last 4."""
    if not secret:
        return "<empty>"
    if len(secret) <= 10:
        return "*" * len(secret)
    return "%s…%s (len=%d)" % (secret[:6], secret[-4:], len(secret))


def short(text: str, n: int = 220) -> str:
    return " ".join(str(text).split())[:n]


def scrub(text: str) -> str:
    """Never let the real key leak into any output, even if a server echoes it."""
    if not text:
        return text
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key and key in text:
        text = text.replace(key, mask(key))
    return text


def gemini_url(base: str, model: str) -> str:
    """Same URL rule as search_probe.gemini_url."""
    b = (base or "").rstrip("/")
    if ":generateContent" in b:
        return b
    quoted = urllib.parse.quote(model, safe="")
    if b.endswith("/v1beta"):
        return "%s/models/%s:generateContent" % (b, quoted)
    return "%s/v1beta/models/%s:generateContent" % (b, quoted)


def parse_body(raw: bytes, ctype: str = "") -> Dict[str, Any]:
    """Parse a JSON object body; otherwise return {"_text": <text>}."""
    text = (raw or b"").decode("utf-8", "replace")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (ValueError, TypeError):
        pass
    return {"_text": text}


def error_summary(body: Any, status: int, limit: int = 200) -> str:
    """Pull a short error message out of a JSON error body (error.message first)."""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type") or ""
            if msg:
                return short(msg, limit)
            return short(json.dumps(err, ensure_ascii=False), limit)
        if err:
            return short(err, limit)
        if "_text" in body:
            return short(body["_text"], limit)
    return ""


def http_post(url: str, headers: Dict[str, str], payload: Dict[str, Any],
              timeout: float) -> Tuple[int, str, bytes]:
    """POST JSON; return (status, content-type, raw). status 0 = transport error."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    # urllib sends "Python-urllib/3.x" by default, which Cloudflare (in front
    # of some relays) answers with 403 "error code: 1010". Send a plain UA.
    headers = dict(headers)
    headers.setdefault("User-Agent", "gemini-web-search-mcp/0.1.0")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_BODY)
            return resp.status, resp.headers.get("content-type", ""), raw
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read(MAX_BODY)
        except Exception:
            raw = b""
        headers_out = exc.headers.get("content-type", "") if exc.headers else ""
        return exc.code, headers_out, raw
    except Exception as exc:  # network / timeout / DNS ...
        return 0, "", str(exc).encode("utf-8", "replace")


# ---------------------------------------------------------------- configuration

class Config:
    def __init__(self) -> None:
        self.key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.base = os.environ.get("GEMINI_BASE_URL", "").strip()
        self.model = os.environ.get("GEMINI_MODEL", "").strip()
        self.timeout = _bounded_int("GEMINI_TIMEOUT", 90, 5, 600)
        self.max_output_tokens = _bounded_int("GEMINI_MAX_OUTPUT_TOKENS", 1024, 128, 8192)

    def missing(self) -> List[str]:
        return [name for name in REQUIRED_VARS
                if not os.environ.get(name, "").strip()]

    def describe(self) -> str:
        return "\n".join([
            "GEMINI_API_KEY: %s" % mask(self.key),
            "GEMINI_BASE_URL: %s" % (self.base or "<unset>"),
            "GEMINI_MODEL: %s" % (self.model or "<unset>"),
            "GEMINI_TIMEOUT: %d" % self.timeout,
            "GEMINI_MAX_OUTPUT_TOKENS: %d" % self.max_output_tokens,
        ])


def _bounded_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(low, min(high, value))


# ---------------------------------------------------------------- search engine

def _build_payload(query: str, domain: str, tool_name: str,
                   cfg: Config) -> Dict[str, Any]:
    q = "%s site:%s" % (query, domain) if domain else query
    return {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": "Search the web for: %s" % q}]}],
        "tools": [{tool_name: {}}],
        "generationConfig": {"maxOutputTokens": cfg.max_output_tokens},
    }


def _collect_sources(chunks: List[Any]) -> List[Tuple[str, str]]:
    """Return [(title, uri), ...] from groundingChunks (web + retrievedContext)."""
    out: List[Tuple[str, str]] = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        for key in ("web", "retrievedContext"):
            item = chunk.get(key)
            if not isinstance(item, dict):
                continue
            uri = item.get("uri") or item.get("url") or ""
            if not uri:
                continue
            title = item.get("title") or urllib.parse.urlparse(uri).netloc or uri
            out.append((str(title), str(uri)))
    return out


def _answer_text(cand: Dict[str, Any]) -> str:
    parts = ((cand.get("content") or {}).get("parts") or [])
    chunks: List[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        text = part.get("text")
        if text:
            chunks.append(str(text))
    return "".join(chunks).strip()


def _success_text(answer: str, queries: List[Any], sources: List[Tuple[str, str]]) -> str:
    lines: List[str] = []
    lines.append(answer or "(no summary text; see sources)")
    lines.append("")
    qparts = [str(q) for q in queries if q]
    lines.append("Search queries: %s" % (" | ".join(qparts) if qparts else "(none)"))
    lines.append("Sources:")
    seen = set()
    count = 0
    for title, uri in sources:
        if uri in seen:
            continue
        seen.add(uri)
        count += 1
        lines.append("[%d] %s — %s" % (count, title, uri))
        if count >= 20:
            break
    if count == 0:
        lines.append("(no sources)")
    return "\n".join(lines)


def run_search(query: str, domain: str, cfg: Config) -> Tuple[str, bool]:
    """Return (text, is_error). Never raises; never leaks the key."""
    try:
        missing = cfg.missing()
        if missing:
            return ("ERROR: missing required environment variable(s): %s"
                    % ", ".join(missing), True)
        url = gemini_url(cfg.base, cfg.model)
        headers = {
            "x-goog-api-key": cfg.key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = _build_payload(query, domain, "google_search", cfg)
        status, ctype, raw = http_post(url, headers, payload, cfg.timeout)
        body = parse_body(raw, ctype)
        attempts = [(status, error_summary(body, status))]

        # Tool-name fallback: only for 400/404/422 (never 401/403).
        if status in (400, 404, 422):
            payload2 = _build_payload(query, domain, "googleSearch", cfg)
            status, ctype, raw = http_post(url, headers, payload2, cfg.timeout)
            body = parse_body(raw, ctype)
            attempts.append((status, error_summary(body, status)))

        if status == 200:
            # Non-JSON body (e.g. an HTML error page served as 200) is a
            # transport/shape error, not an ungrounded answer. Never echo the
            # whole page.
            if "_text" in body:
                return ("ERROR: endpoint returned non-JSON content (likely an "
                        "HTML page), not a Gemini response: %s"
                        % short(body["_text"], 200), True)
            cand = ((body.get("candidates") or [{}])[0]
                    if isinstance(body, dict) else {})
            if not isinstance(cand, dict):
                cand = {}
            gm = cand.get("groundingMetadata") or {}
            if not isinstance(gm, dict):
                gm = {}
            queries = [q for q in (gm.get("webSearchQueries") or []) if q]
            chunks = gm.get("groundingChunks") or []
            if not isinstance(chunks, list):
                chunks = []
            sources = _collect_sources(chunks)
            answer = _answer_text(cand)

            has_evidence = bool(queries) or bool(chunks)
            if has_evidence and sources:
                return (scrub(_success_text(answer, queries, sources)), False)
            if queries and not sources:
                return ("EMPTY: google_search was called (search queries present) "
                        "but the endpoint returned no sources. This is not a "
                        "usable search result.", True)
            # 200 with no groundingMetadata, or queries and sources both empty.
            tail = short(answer, 300) or "(no answer text)"
            return ("NOT_INVOKED: endpoint returned 200 but no groundingMetadata — "
                    "google_search was not executed; this is not a search result.\n"
                    "Ungrounded answer (do not treat as search results): %s" % tail,
                    True)

        if status in (401, 403):
            detail = attempts[-1][1] or "no error message"
            return ("AUTH %d: %s — check that GEMINI_API_KEY belongs to the same "
                    "group as GEMINI_MODEL." % (status, detail), True)

        if status == 0:
            detail = error_summary(body, status) or "network error or timeout"
            return ("ERROR: %s" % detail, True)

        # Non-200 (including 400/404/422 after fallback).
        detail = attempts[-1][1] or "no error message"
        if len(attempts) > 1:
            first = attempts[0]
            first_detail = first[1] or "no error message"
            detail = "google_search: HTTP %d %s; then googleSearch: HTTP %d %s" % (
                first[0], first_detail, attempts[1][0], detail)
        else:
            detail = "HTTP %d: %s" % (status, detail)
        return (scrub(detail), True)
    except Exception as exc:  # never crash the server on a tool call
        return ("ERROR: %s" % scrub(short(exc, 200)), True)


# ------------------------------------------------------------------ MCP protocol

def _text_result(text: str, is_error: bool) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": text}],
        "isError": bool(is_error),
    }


def _handle_tools_call(params: Any) -> Dict[str, Any]:
    if not isinstance(params, dict):
        return _text_result("ERROR: invalid tools/call params", True)
    name = params.get("name")
    if name != TOOL_NAME:
        return _text_result("unknown tool: %s" % name, True)
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        return _text_result("ERROR: arguments must be an object with a 'query' string", True)
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return _text_result("ERROR: 'query' is required and must be a non-empty string", True)
    domain = arguments.get("domain", "")
    if domain is not None and not isinstance(domain, str):
        return _text_result("ERROR: 'domain' must be a string when provided", True)
    text, is_error = run_search(query.strip(), (domain or "").strip(), Config())
    return _text_result(text, is_error)


def dispatch(msg: Any) -> Optional[Dict[str, Any]]:
    """Return a full JSON-RPC response, or None for notifications/silence."""
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None,
                "error": {"code": -32600, "message": "Invalid Request"}}
    is_notification = "id" not in msg
    msgid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params")

    if method == "initialize":
        version = params.get("protocolVersion") if isinstance(params, dict) else None
        if not isinstance(version, str):
            version = DEFAULT_PROTOCOL_VERSION
        result = {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "title": SERVER_TITLE,
                           "version": SERVER_VERSION},
        }
        return None if is_notification else {"jsonrpc": "2.0", "id": msgid, "result": result}

    if isinstance(method, str) and method.startswith("notifications/"):
        return None

    if method == "ping":
        return None if is_notification else {"jsonrpc": "2.0", "id": msgid, "result": {}}

    if method == "tools/list":
        result = {"tools": [{
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "inputSchema": TOOL_SCHEMA,
        }]}
        return None if is_notification else {"jsonrpc": "2.0", "id": msgid, "result": result}

    if method == "tools/call":
        try:
            result = _handle_tools_call(params)
        except Exception as exc:  # belt and braces
            result = _text_result("ERROR: %s" % scrub(short(exc, 200)), True)
        return None if is_notification else {"jsonrpc": "2.0", "id": msgid, "result": result}

    if is_notification:
        return None
    return {"jsonrpc": "2.0", "id": msgid,
            "error": {"code": -32601, "message": "Method not found"}}


def serve() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            resp = {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": "Parse error"}}
        else:
            try:
                resp = dispatch(msg)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32603,
                                  "message": scrub(short(exc, 200))}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


# -------------------------------------------------------------------------- CLI

def cmd_check() -> int:
    cfg = Config()
    missing = cfg.missing()
    print(cfg.describe())
    if missing:
        print("missing required environment variable(s): %s" % ", ".join(missing))
        return 2
    print("OK: all required variables are set")
    return 0


def cmd_selftest(argv: List[str]) -> int:
    query = "latest news"
    if "--query" in argv:
        idx = argv.index("--query")
        if idx + 1 < len(argv):
            query = argv[idx + 1]
    cfg = Config()
    text, is_error = run_search(query, "", cfg)
    print(text)
    return 1 if is_error else 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check" in argv:
        return cmd_check()
    if "--selftest" in argv:
        return cmd_selftest(argv)
    return serve()


if __name__ == "__main__":
    sys.exit(main())
