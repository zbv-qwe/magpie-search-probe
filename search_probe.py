#!/usr/bin/env python3
"""search-probe: does this API endpoint + key actually execute native web search?

The probe is organized around OFFICIAL application-layer API protocols
(HTTPS + JSON + SSE), not around agents, clients, vendors, or search tools.
A search tool (web_search, x_search, google_search, ...) is a capability INSIDE
a protocol, never a protocol on its own. A client (Claude Code / Codex /
oh-my-pi (omp) / DSH / ...) is only an example of who uses a protocol.

Whether a search happens depends on FOUR things lining up (never on the name
of the client): the wire protocol, the tool name accepted inside that protocol,
the endpoint that accepts the declaration, and the model that actually calls it.

A row is PASS only when the receipt carries server-side execution evidence:
web_search_call / server_tool_use + web_search_tool_result / groundingMetadata.
HTTP 200 or "the tool was accepted" is NOT evidence that a search ran.

Official protocols this engine knows (each with its own native tools):

  openai-responses   /v1/responses
      tools: web_search (OpenAI standard), deepseek_web_search (DeepSeek vendor)
      opt-in: x_search (xAI, via Responses)
  anthropic-messages /v1/messages  (DeepSeek uses /anthropic/v1/messages)
      tools: web_search_20260318 / 20260209 / 20250305 (Anthropic dated names)
             deepseek_web_search (DeepSeek vendor server tool)
  gemini             /v1beta/models/{model}:generateContent
      tools: google_search (grounding)

Each protocol row tries a candidate list of tool declarations in order and
stops at the first PASS. Only one server-side tool is declared per request:
DeepSeek forbids mixing its tools with web_search_* / web_search, and the
Anthropic dated versions are mutually exclusive too. Vendor-specific paths
(DeepSeek's Anthropic-compat path) are endpoint variants, not protocols.
Client-side search (ordinary function tools + a client's own search service)
is out of scope: this engine only sends protocol-hosted search declarations.

Verdicts:
  pass          tool executed and returned at least one result/source
  empty         tool executed but returned zero results
  not_invoked   request succeeded but no server-side search evidence at all
  rejected      the API rejected the request/tool
  auth          401/403
  error         transport / non-JSON / unexpected response
  no_model      no usable model for this protocol on this endpoint

Single file, Python 3.9+, stdlib only. The API key is never printed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROMPT = (
    "Use your web search tool now. Search for today's latest news about OpenAI. "
    "Do not answer from memory. Return one headline and its URL."
)

MAX_BODY = 8 * 1024 * 1024

# Official application-layer API protocols only. One protocol = one wire
# format. Tool candidates are ordered: standard/latest first, then older
# dated versions, then vendor-specific names. A row tries them in order.
PROTOCOLS = {
    "openai-responses": {
        "name": "OpenAI Responses",
        "path": "/v1/responses",
        "native_search": True,
        "tools": [
            {"id": "web_search", "label": "web_search", "vendor": "OpenAI（协议标准名）"},
            {"id": "deepseek_web_search", "label": "deepseek_web_search", "vendor": "DeepSeek 专用名（Responses 入口只认它）"},
        ],
    },
    "anthropic-messages": {
        "name": "Anthropic Messages",
        "path": "/v1/messages",
        "native_search": True,
        "tools": [
            {"id": "web_search_20260318", "label": "web_search_20260318", "vendor": "Anthropic 当前版"},
            {"id": "web_search_20260209", "label": "web_search_20260209", "vendor": "Anthropic（动态过滤版）"},
            {"id": "web_search_20250305", "label": "web_search_20250305", "vendor": "Anthropic 基础版"},
            {"id": "deepseek_web_search", "label": "deepseek_web_search", "vendor": "DeepSeek 专用名（Anthropic 入口）"},
        ],
    },
    "gemini": {
        "name": "Gemini generateContent",
        "path": "/v1beta/models/{model}:generateContent",
        "native_search": True,
        "tools": [{"id": "google_search", "label": "google_search (grounding)", "vendor": "Google"}],
    },
}

# Tool candidates per protocol. Order is the probe order. One request declares
# exactly one tool: server-side tools are mutually exclusive on these APIs.
# x_search is deliberately absent here: it is an opt-in advanced target.
TOOL_CANDIDATES = {
    "openai-responses": [
        {"tool": "web_search", "name": "web_search", "kind": "standard", "vendor": "OpenAI（协议标准名）"},
        {"tool": "deepseek_web_search", "kind": "vendor", "vendor": "DeepSeek 专用名（Responses 入口只认它）"},
    ],
    "anthropic-messages": [
        {"tool": "web_search_20260318", "name": "web_search", "kind": "standard", "vendor": "Anthropic 当前版"},
        {"tool": "web_search_20260209", "name": "web_search", "kind": "standard", "vendor": "Anthropic（动态过滤版）"},
        {"tool": "web_search_20250305", "name": "web_search", "kind": "standard", "vendor": "Anthropic 基础版"},
        {"tool": "deepseek_web_search", "kind": "vendor", "vendor": "DeepSeek 专用名（Anthropic 入口）"},
    ],
    "gemini": [
        {"tool": "google_search", "kind": "standard", "vendor": "Google"},
    ],
}

# Probe target ids are protocol names now (no tool in the id). The external
# protocol:tool ids remain accepted for API/CLI compatibility and are mapped
# back to their protocol. x_search keeps its opt-in target id.
SEARCH_PROTOCOLS = ["openai-responses", "anthropic-messages", "gemini"]
ALL_PROTOCOLS = list(PROTOCOLS)
PROBE_TARGETS = [
    {"id": "openai-responses", "protocol": "openai-responses"},
    {"id": "anthropic-messages", "protocol": "anthropic-messages"},
    {"id": "gemini", "protocol": "gemini"},
]
X_SEARCH_TARGET = {"id": "openai-responses:x_search", "protocol": "openai-responses", "tool": "x_search"}


def mask(secret: str) -> str:
    if not secret:
        return "<empty>"
    if len(secret) <= 10:
        return "*" * len(secret)
    return f"{secret[:6]}…{secret[-4:]} (len={len(secret)})"


UI_TOKEN_MARK = "__PROBE_TOKEN__"
UI_MAX_TIMEOUT = 900.0
UI_KIND_OF = {
    "openai-responses": "openai",
    "anthropic-messages": "anthropic",
    "gemini": "gemini",
}

# -- Gemini Web Search MCP panel -------------------------------------------
# All paths come from env so tests can inject a temporary HOME/MAGPIE_BIN.
# Magpie's own appdir.Config() rule: XDG_CONFIG_HOME (absolute) -> <xdg>/magpie,
# else ~/.config/magpie (on Windows too: ~ comes from USERPROFILE / Path.home()).
# MAGPIE_CONFIG_DIR is a probe-only override (tests / non-standard setups).
MCP_SERVER_NAME = "gemini-web-search"
MCP_ENV_KEYS = ("GEMINI_API_KEY", "GEMINI_BASE_URL", "GEMINI_MODEL", "GEMINI_TIMEOUT")
PROVIDERS_FILE = "providers.json"
LIBRARY_FILE = "library.json"


def _default_magpie_config_dir(home=None):
    """~/.config/magpie, joined in the same path flavour as `home`."""
    home = Path.home() if home is None else home
    return home / ".config" / "magpie"


def magpie_config_dir() -> Path:
    """Resolve Magpie's config directory (where providers.json/library.json live)."""
    override = (os.environ.get("MAGPIE_CONFIG_DIR") or "").strip()
    if override:
        return Path(os.path.expanduser(override))
    xdg = (os.environ.get("XDG_CONFIG_HOME") or "").strip()
    if xdg:
        xdg = os.path.expanduser(xdg)
        if os.path.isabs(xdg):
            return Path(xdg) / "magpie"
    return _default_magpie_config_dir()


def magpie_config_path(name: str) -> Path:
    """Path to one Magpie config file, e.g. magpie_config_path("providers.json")."""
    return magpie_config_dir() / name


def _windows_magpie_candidates(local_appdata: str, join=os.path.join) -> list:
    """Common per-user install locations on Windows (case variants)."""
    if not local_appdata:
        return []
    return [
        join(local_appdata, "Programs", "magpie", "magpie.exe"),
        join(local_appdata, "Programs", "Magpie", "Magpie.exe"),
        join(local_appdata, "magpie", "magpie.exe"),
    ]


def _magpie_bin_candidates() -> list:
    """Platform-specific fallbacks after env vars and PATH lookup."""
    out = []
    if sys.platform == "darwin":
        out.append("/Applications/magpie.app/Contents/MacOS/magpie")
        out.append(str(Path.home() / "Applications" / "magpie.app" / "Contents" / "MacOS" / "magpie"))
    if os.name == "nt" or sys.platform.startswith("win"):
        out.extend(_windows_magpie_candidates(os.environ.get("LOCALAPPDATA", "")))
        for key in ("ProgramFiles", "ProgramFiles(x86)"):
            root = os.environ.get(key)
            if root:
                out.append(os.path.join(root, "magpie", "magpie.exe"))
                out.append(os.path.join(root, "Magpie", "Magpie.exe"))
    if sys.platform.startswith("linux"):
        out.extend(["/usr/bin/magpie", "/usr/local/bin/magpie"])
    return out


def magpie_bin() -> str:
    """Locate the Magpie CLI: MAGPIE_BIN, MAGPIE_EXE (plugin host), PATH, then
    common install locations; never only a hardcoded macOS path."""
    for env_key in ("MAGPIE_BIN", "MAGPIE_EXE"):
        value = (os.environ.get(env_key) or "").strip()
        if value:
            return value
    for name in ("magpie", "magpie.exe"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in _magpie_bin_candidates():
        if candidate and os.path.isfile(candidate):
            return candidate
    return shutil.which("magpie") or "magpie"


def home_path(rel: str) -> Path:
    return Path(os.path.expanduser("~")) / rel


def python_bin() -> str:
    """Interpreter for helper subprocesses (MCP selftest): MCP_PYTHON_BIN
    override, else the running interpreter, else python3/python on PATH."""
    override = (os.environ.get("MCP_PYTHON_BIN") or "").strip()
    if override:
        return override
    return sys.executable or shutil.which("python3") or shutil.which("python") or "python3"


def _subprocess_hidden_kwargs() -> dict:
    """Keep helper subprocesses from flashing a console window on Windows."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def chrome_bin() -> str:
    """Find a Chrome/Chromium binary for --app mode ('' -> webbrowser fallback)."""
    explicit = (os.environ.get("CHROME") or "").strip()
    if explicit:
        return explicit
    candidates = []
    if sys.platform == "darwin":
        candidates += [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            str(Path.home() / "Applications" / "Google Chrome.app" / "Contents" / "MacOS" / "Google Chrome"),
        ]
    elif os.name == "nt" or sys.platform.startswith("win"):
        for root in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"),
                     os.environ.get("LOCALAPPDATA")):
            if root:
                candidates.append(os.path.join(root, "Google", "Chrome", "Application", "chrome.exe"))
    for name in ("google-chrome", "google-chrome-stable", "chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return ""


def _read_json(path: Path):
    """Return parsed JSON object, or None if missing/unreadable/invalid."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _key_fingerprint(key: str) -> str:
    """Local short fingerprint of a key (never the key itself)."""
    return hashlib.sha256(str(key or "").encode("utf-8")).hexdigest()[:10]


def _short_mask(key: str) -> str:
    """Compact mask for UI rows: drop the (len=N) suffix of mask()."""
    return re.sub(r"\s*\(len=\d+\)$", "", mask(key))


def _provider_keys(provider: dict) -> list:
    """Return Magpie's enabled keys for a provider, in Magpie's KeysOn() order.

    Magpie's KeysOn() = p.Key (the first key, always active) followed by every
    p.Keys entry whose `off` is false; duplicates are dropped. Each entry keeps
    the plaintext only in memory and carries metadata the UI may see:
      {id, name, mask, active, protocol, on, key}
    `id` is a local sha256(key)[:10] fingerprint, never the key.
    `protocol` is Magpie's protocol field: chat / responses / anthropic / gemini
    or "" (usable by every protocol).
    """
    out, seen = [], set()

    def add(raw, name="", protocol="", active=False, on=True):
        k = raw.strip() if isinstance(raw, str) else ""
        if not k or k in seen:
            return
        seen.add(k)
        proto = protocol.strip() if isinstance(protocol, str) else ""
        out.append({
            "id": _key_fingerprint(k),
            "name": name.strip() if isinstance(name, str) and name.strip() else "",
            "mask": _short_mask(k),
            "active": bool(active),
            "protocol": proto,
            "on": bool(on),
            "key": k,
        })

    if not isinstance(provider, dict):
        return out
    add(provider.get("key"), active=True, on=True)
    keys = provider.get("keys")
    if isinstance(keys, list):
        for entry in keys:
            if isinstance(entry, dict):
                if entry.get("off"):
                    continue
                add(entry.get("key"), name=entry.get("name") or "",
                    protocol=entry.get("protocol") or "", active=False, on=True)
            elif isinstance(entry, str):
                add(entry, active=False, on=True)
    return out


def _provider_key(provider: dict) -> str:
    """Return the first enabled plaintext key (Magpie KeysOn() first entry).

    Only ever held in memory; callers must never return or log it.
    """
    keys = _provider_keys(provider)
    return keys[0]["key"] if keys else ""


def _keys_public(keys: list) -> list:
    """Strip plaintext from _provider_keys() entries for API responses."""
    return [{
        "id": k["id"], "name": k["name"], "mask": k["mask"],
        "active": k["active"], "protocol": k["protocol"], "on": k["on"],
    } for k in keys]


def _provider_keys_total(provider: dict) -> int:
    """Total distinct stored keys (p.Key + p.Keys, off ones included)."""
    if not isinstance(provider, dict):
        return 0
    seen = set()
    key = provider.get("key")
    if isinstance(key, str) and key.strip():
        seen.add(key.strip())
    keys = provider.get("keys")
    if isinstance(keys, list):
        for entry in keys:
            k = entry.get("key") if isinstance(entry, dict) else entry
            if isinstance(k, str) and k.strip():
                seen.add(k.strip())
    return len(seen)


# Magpie key protocol field -> the wire protocol it belongs to ("" = any).
_KEY_PROTOCOL_TO_WIRE = {
    "chat": "",
    "responses": "openai-responses",
    "anthropic": "anthropic-messages",
    "gemini": "gemini",
}


def _key_matches_protocol(key_entry: dict, protocol):
    """A key restricted to another protocol does not match `protocol`.

    `protocol` None / "" means "no protocol restriction" (e.g. /models): any
    enabled key matches.
    """
    if not protocol:
        return True
    proto = (key_entry.get("protocol") or "").strip().lower()
    if not proto:
        return True
    mapped = _KEY_PROTOCOL_TO_WIRE.get(proto, proto)
    return mapped in ("", protocol)


def _select_provider_key(keys: list, key_id: str, protocol):
    """Pick the plaintext key for a probe / model request.

    Returns (key_entry, notice). Rules:
      - no key_id: first enabled key (Magpie KeysOn() first).
      - key_id matches an enabled key and it allows `protocol`: use it.
      - key_id matches but is protocol-restricted to another protocol, or
        `protocol` has no matching key at all: fall back to the first enabled
        key that allows `protocol`, with a human `notice`.
      - no key allows `protocol`: (None, notice).
    """
    if not keys:
        return None, "这个供应商没有启用的 key"
    wanted = str(key_id or "").strip()
    chosen = next((k for k in keys if k["id"] == wanted), None) if wanted else keys[0]
    notice = ""
    if chosen is not None and _key_matches_protocol(chosen, protocol):
        return chosen, ""
    usable = [k for k in keys if _key_matches_protocol(k, protocol)]
    if not usable:
        return None, ("供应商的 key 都不适用于 %s 协议" % protocol)
    fallback = usable[0]
    if chosen is not None and chosen["id"] != fallback["id"]:
        notice = ("所选 key（%s）限定用于 %s，与 %s 协议不匹配，已改用 %s（%s）" % (
            chosen["mask"], chosen.get("protocol") or "其他", protocol,
            fallback["name"] or "第一把", fallback["mask"]))
    elif wanted and chosen is None:
        notice = "所选 key 已不在 Magpie 中，已改用 %s（%s）" % (
            fallback["name"] or "第一把", fallback["mask"])
    return fallback, notice


def _provider_key_for(provider: dict, key_id: str, protocol: str):
    """(plaintext key or "", key_entry or None, notice) for one protocol."""
    keys = _provider_keys(provider)
    entry, notice = _select_provider_key(keys, key_id, protocol)
    return (entry["key"] if entry else ""), entry, notice


def gemini_models(provider: dict) -> list:
    """De-duplicated gemini-* model names from pickedFrom + models.

    Only names that contain 'gemini' (case-insensitive) and are not image
    models. Order: pickedFrom first, then models (all screenshots put the
    richer candidate list in pickedFrom).
    """
    out = []
    for field in ("pickedFrom", "models"):
        values = provider.get(field)
        if not isinstance(values, list):
            continue
        for m in values:
            if not isinstance(m, str):
                continue
            name = m.strip()
            low = name.lower()
            if not low.startswith("gemini-") or "image" in low:
                continue
            if name not in out:
                out.append(name)
    return out


def parse_providers(data: dict | None) -> list:
    """Summarise providers that have a non-empty `gemini` base URL.

    Never returns a key in plaintext - only a mask and hasKey flag.
    """
    result = []
    if not isinstance(data, dict):
        return result
    providers = data.get("providers")
    if not isinstance(providers, list):
        return result
    for p in providers:
        if not isinstance(p, dict):
            continue
        gemini = p.get("gemini")
        if not isinstance(gemini, str) or not gemini.strip():
            continue
        key = _provider_key(p)
        result.append({
            "id": str(p.get("id") or ""),
            "name": str(p.get("name") or p.get("id") or ""),
            "gemini": gemini.strip(),
            "models": gemini_models(p),
            "off": bool(p.get("off")),
            "account": bool(p.get("account") or p.get("accountModels")),
            "keyMask": mask(key) if key else None,
            "hasKey": bool(key),
        })
    return result


def find_provider(data: dict | None, provider_id: str):
    """Return the raw provider dict for `id`, or None."""
    if isinstance(data, dict) and isinstance(data.get("providers"), list):
        for p in data["providers"]:
            if isinstance(p, dict) and str(p.get("id")) == str(provider_id):
                return p
    return None


PROVIDER_PROTOCOL_FIELDS = (
    ("openai-responses", "responses"),
    ("anthropic-messages", "anthropic"),
    ("gemini", "gemini"),
)


def _provider_explicit_urls(provider) -> dict:
    """Return only the protocol base URLs explicitly configured in Magpie."""
    out = {}
    if not isinstance(provider, dict):
        return out
    for key, field in PROVIDER_PROTOCOL_FIELDS:
        val = provider.get(field)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    return out


def _provider_chat(provider) -> str:
    if not isinstance(provider, dict):
        return ""
    chat = provider.get("chat")
    return chat.strip() if isinstance(chat, str) and chat.strip() else ""


def _anthropic_root(url: str) -> str:
    """Trim a chat-style base URL down to the root Anthropic base."""
    b = str(url or "").strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if b.endswith(suffix):
            return b[: -len(suffix)]
    return b


def provider_protocol_urls(provider) -> dict:
    """Return all three probe-able protocol base URLs for a Magpie provider.

    Explicit protocol fields win. Missing protocols are derived from the
    provider's other configured addresses (chat / primary) so one-click probes
    every protocol. A provider with neither explicit fields nor chat yields {}.
    """
    explicit = _provider_explicit_urls(provider)
    chat = _provider_chat(provider)
    primary = _provider_primary(explicit) or chat
    if not explicit and not chat:
        return {}
    out = {}
    for key, _ in PROVIDER_PROTOCOL_FIELDS:
        if key in explicit:
            out[key] = explicit[key]
            continue
        if key == "anthropic-messages":
            val = _anthropic_root(chat or primary)
        else:  # openai-responses and gemini both fall back to chat, then primary
            val = chat or primary
        if val:
            out[key] = val
    return out


def provider_derived_protocols(provider) -> list:
    """Protocol keys whose URL was derived (not explicit) for this provider."""
    explicit = _provider_explicit_urls(provider)
    urls = provider_protocol_urls(provider)
    return [key for key, _ in PROVIDER_PROTOCOL_FIELDS
            if key not in explicit and urls.get(key)]


def _provider_models(provider: dict) -> list:
    """De-duplicated pickedFrom + models, dropping non-chat models (image/tts/...)."""
    out = []
    if not isinstance(provider, dict):
        return out
    for field in ("pickedFrom", "models"):
        values = provider.get(field)
        if not isinstance(values, list):
            continue
        for m in values:
            if not isinstance(m, str):
                continue
            name = m.strip()
            if not name or BAD_MODEL.search(name):
                continue
            if name not in out:
                out.append(name)
    return out


def _url_host(url: str) -> str:
    try:
        return urllib.parse.urlparse(str(url or "")).hostname or ""
    except ValueError:
        return ""


def _provider_primary(proto_urls: dict) -> str:
    for key in ("openai-responses", "anthropic-messages", "gemini"):
        if proto_urls.get(key):
            return proto_urls[key]
    return ""


def _provider_urls_all(provider: dict) -> dict:
    urls = dict(provider_protocol_urls(provider))
    chat = provider.get("chat")
    if isinstance(chat, str) and chat.strip():
        urls["chat"] = chat.strip()
    return urls


def parse_probe_providers(data: dict | None) -> list:
    """List enabled Magpie providers that have a key and any probe-able URL
    (an explicit protocol field or chat); all three protocol URLs are returned.

    Never returns a key in plaintext - only a mask and hasKey flag.
    """
    result = []
    if not isinstance(data, dict):
        return result
    providers = data.get("providers")
    if not isinstance(providers, list):
        return result
    for p in providers:
        if not isinstance(p, dict):
            continue
        if p.get("off"):
            continue
        key = _provider_key(p)
        if not key:
            continue
        explicit = _provider_explicit_urls(p)
        chat = _provider_chat(p)
        if not explicit and not chat:
            continue
        pid = str(p.get("id") or "")
        raw_name = p.get("name")
        name = str(raw_name) if isinstance(raw_name, str) and raw_name.strip() else pid
        primary = _provider_primary(explicit) or chat
        keys = _provider_keys(p)
        first = keys[0] if keys else None
        result.append({
            "id": pid,
            "name": name,
            "host": _url_host(primary),
            "urls": _provider_urls_all(p),
            "derived": provider_derived_protocols(p),
            "baseAPI": str(p.get("baseAPI") or ""),
            "models": _provider_models(p),
            "keyMask": mask(key),
            "key_id": first["id"] if first else "",
            "keys": _keys_public(keys),
            "keys_total": _provider_keys_total(p),
            "hasKey": True,
            "searches": bool(p.get("searches")),
            "account": bool(p.get("account") or p.get("accountModels")),
        })
    return result


def load_probe_provider(provider_id: str):
    """Load one provider (keys + protocol URLs) from Magpie providers.json.

    The keys stay server-side; callers must never return or log them.
    `keys` entries include plaintext here (in-memory only) — use
    `_keys_public()` before putting anything in an API response.
    """
    data = _read_json(magpie_config_path(PROVIDERS_FILE))
    p = find_provider(data, provider_id)
    if p is None:
        return None
    explicit = _provider_explicit_urls(p)
    chat = _provider_chat(p)
    pid = str(p.get("id") or "")
    raw_name = p.get("name")
    name = str(raw_name) if isinstance(raw_name, str) and raw_name.strip() else pid
    keys = _provider_keys(p)
    first = keys[0] if keys else None
    return {
        "key": _provider_key(p),
        "key_id": first["id"] if first else "",
        "keys": keys,
        "urls": _provider_urls_all(p),
        "derived": provider_derived_protocols(p),
        "primary": _provider_primary(explicit) or chat,
        "models": _provider_models(p),
        "name": name,
    }


def probe_providers_payload() -> dict:
    """Freshly read providers.json on every call; `at` is the read timestamp."""
    at = time.time()
    providers = parse_probe_providers(_read_json(magpie_config_path(PROVIDERS_FILE)))
    return {"providers": providers, "max_models": MAX_MODELS_PER_RUN, "at": at}


def _model_picks(ids):
    picks = {}
    for kind in PREFERRED:
        c = model_candidates(ids, kind)
        picks[kind] = c[0] if c else None
    return picks


def current_mcp(data: dict | None) -> dict:
    """Read the gemini-web-search server from a library.json dict, redacted."""
    empty = {
        "name": MCP_SERVER_NAME, "env": {}, "agents": [],
        "callTimeout": None, "exists": False,
    }
    if not isinstance(data, dict) or not isinstance(data.get("mcp"), list):
        return empty
    for entry in data["mcp"]:
        if not isinstance(entry, dict) or entry.get("name") != MCP_SERVER_NAME:
            continue
        env_in = entry.get("env")
        env = dict(env_in) if isinstance(env_in, dict) else {}
        key = env.get("GEMINI_API_KEY")
        env["GEMINI_API_KEY"] = "<set>" if (isinstance(key, str) and key) else None
        agents = entry.get("agents")
        return {
            "name": MCP_SERVER_NAME,
            "env": {k: env.get(k) for k in MCP_ENV_KEYS},
            "agents": [str(a) for a in agents] if isinstance(agents, list) else [],
            "callTimeout": entry.get("callTimeout"),
            "exists": True,
        }
    return empty


def normalize_base(base: str) -> str:
    """Strip trailing '/'; drop a trailing '/v1' (MCP appends /v1beta itself)."""
    base = str(base or "").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base


def back_up_library(path: Path, keep: int = 3) -> str | None:
    """Copy library.json to library.json.bak-v13-<epoch>; keep newest `keep`."""
    if not path.exists():
        return None
    stamp = str(int(time.time()))
    dest = path.with_name(path.name + ".bak-v13-" + stamp)
    while dest.exists():
        dest = path.with_name(path.name + ".bak-v13-" + stamp + "-" + secrets.token_hex(2))
    shutil.copy2(path, dest)
    backups = sorted(path.parent.glob(path.name + ".bak-v13-*"))
    for old in backups[:-keep]:
        try:
            old.unlink()
        except OSError:
            pass
    return str(dest)


def _scrub_key(text: str, key: str) -> str:
    """Replace every occurrence of `key` in text with a mask (never log it)."""
    if key:
        text = text.replace(key, mask(key))
    return text


def test_kind(text: str, exit_code: int) -> str:
    """Classify --selftest output into a UI kind.

    The MCP script prefixes non-200 errors with the attempted tool name
    ("google_search: HTTP 404 ...; then googleSearch: HTTP 404 ..."), so HTTP
    status is matched after an optional tool-name prefix too.
    """
    if exit_code == 0:
        return "pass"
    head = (text or "").strip()
    if head.startswith("NOT_INVOKED:"):
        return "NOT_INVOKED"
    if head.startswith("EMPTY:"):
        return "EMPTY"
    if re.search(r"\bAUTH\s+(401|403)\b", head):
        return "AUTH"
    if head.startswith("HTTP ") or re.search(r"\bHTTP\s+\d{3}\b", head):
        return "HTTP"
    if head.startswith("ERROR:"):
        return "ERROR"
    return "OTHER"


def mcp_providers_payload() -> dict:
    providers = parse_providers(_read_json(magpie_config_path(PROVIDERS_FILE)))
    current = current_mcp(_read_json(magpie_config_path(LIBRARY_FILE)))
    return {"providers": providers, "current": current}


def _resolve_target(body: dict, *, from_library_default: bool):
    """Resolve (base, model, key) from body / provider / library env."""
    body = body if isinstance(body, dict) else {}
    provider = None
    pid = str(body.get("provider") or "").strip()
    if pid:
        provider = find_provider(_read_json(magpie_config_path(PROVIDERS_FILE)), pid)
        if provider is None:
            raise ValueError("provider not found: " + pid)

    key = str(body.get("key") or "").strip()
    if not key and provider:
        key = _provider_key(provider)

    base = str(body.get("base_url") or "").strip()
    if not base and provider:
        base = str(provider.get("gemini") or "").strip()
    model = str(body.get("model") or "").strip()
    if not model and provider:
        candidates = gemini_models(provider)
        model = candidates[0] if candidates else ""

    # Library env is the fallback only when neither provider nor key was given.
    lib = _read_json(magpie_config_path(LIBRARY_FILE))
    lib_env = {}
    entry = None
    if isinstance(lib, dict) and isinstance(lib.get("mcp"), list):
        for e in lib["mcp"]:
            if isinstance(e, dict) and e.get("name") == MCP_SERVER_NAME:
                entry = e
                lib_env = e.get("env") if isinstance(e.get("env"), dict) else {}
                break
    if from_library_default and not pid and not key:
        key = str(lib_env.get("GEMINI_API_KEY") or "").strip()
        base = str(lib_env.get("GEMINI_BASE_URL") or "").strip()
        model = str(lib_env.get("GEMINI_MODEL") or "").strip()

    try:
        timeout = int(body.get("timeout") or 60)
    except (TypeError, ValueError):
        timeout = 60
    return normalize_base(base), model, key, timeout, entry


def mcp_configure(body: dict) -> dict:
    try:
        base, model, key, timeout, _ = _resolve_target(body, from_library_default=False)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    if not base.startswith(("http://", "https://")):
        return {"ok": False, "error": "base_url must start with http(s)://"}
    if not model:
        return {"ok": False, "error": "model is required"}
    if not key:
        return {"ok": False, "error": "API key is required"}

    lib_path = magpie_config_path(LIBRARY_FILE)
    backup = back_up_library(lib_path)
    binary = magpie_bin()
    if not (os.path.exists(binary) or shutil.which(binary)):
        return {"ok": False, "error": "magpie executable not found: " + binary}

    args = [
        binary, "library", "mcp", "set", MCP_SERVER_NAME,
        "env=GEMINI_API_KEY=" + key,
        "env=GEMINI_BASE_URL=" + base,
        "env=GEMINI_MODEL=" + model,
        "env=GEMINI_TIMEOUT=" + str(timeout),
    ]
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=60,
                              **_subprocess_hidden_kwargs())
    except (OSError, subprocess.SubprocessError) as e:
        return {"ok": False, "error": "failed to run magpie: " + _scrub_key(str(e), key)}
    detail = _scrub_key(((proc.stdout or "") + (proc.stderr or "")).strip(), key)[:1000]
    if proc.returncode != 0:
        return {"ok": False, "error": "magpie set failed (exit %d): %s" % (proc.returncode, detail)}
    return {
        "ok": True,
        "current": current_mcp(_read_json(lib_path)),
        "backup": backup,
        "detail": detail,
    }


def mcp_test(body: dict) -> dict:
    try:
        base, model, key, _, _ = _resolve_target(body, from_library_default=True)
    except ValueError as e:
        return {"ok": False, "exit": -1, "kind": "ERROR", "text": "ERROR: " + str(e)}

    python = python_bin()
    script = os.environ.get("MCP_SCRIPT_PATH") or str(
        Path(__file__).resolve().parent / "gemini_web_search_mcp.py"
    )
    query = str((body or {}).get("query") or "latest news").strip() or "latest news"
    args = [python, script, "--selftest", "--query", query]
    env = os.environ.copy()
    env["GEMINI_API_KEY"] = key
    env["GEMINI_BASE_URL"] = base
    env["GEMINI_MODEL"] = model
    env["GEMINI_TIMEOUT"] = "60"
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=130, env=env,
                              **_subprocess_hidden_kwargs())
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit": 124, "kind": "ERROR", "text": "ERROR: selftest timed out (130s)"}
    except (OSError, subprocess.SubprocessError) as e:
        return {"ok": False, "exit": 127, "kind": "ERROR",
                "text": "ERROR: " + _scrub_key(str(e), key)}
    text = _scrub_key(((proc.stdout or "") + (proc.stderr or "")).strip(), key)[:2000]
    return {
        "ok": proc.returncode == 0,
        "exit": proc.returncode,
        "kind": test_kind(text, proc.returncode),
        "text": text,
    }


def _expand_targets(selections):
    """ selections: protocol names, legacy "protocol:tool" ids, or "all".
    Returns de-duplicated {id, protocol, [tool]} targets. A legacy :tool id is
    treated as the bare protocol (tool candidates are tried by the engine);
    only the opt-in x_search id keeps its tool. """
    by_id = {t["id"]: t for t in PROBE_TARGETS}
    by_id[X_SEARCH_TARGET["id"]] = X_SEARCH_TARGET
    if "all" in selections:
        selections = [t["id"] for t in PROBE_TARGETS]
    expanded, seen = [], set()
    for sel in selections:
        sel = str(sel)
        # x_search is the one opt-in tool target that stays a tool target.
        if sel == X_SEARCH_TARGET["id"]:
            matched = [X_SEARCH_TARGET]
        elif sel in by_id:
            matched = [by_id[sel]]
        else:
            # legacy "protocol:tool" -> protocol; unknown id -> protocol name
            proto = sel.split(":", 1)[0]
            matched = [t for t in PROBE_TARGETS if t["protocol"] == proto]
        for t in matched:
            if t["id"] not in seen:
                seen.add(t["id"])
                expanded.append(dict(t))
    return expanded


MAX_MODELS_PER_RUN = 8
# Independent probe rows (per-protocol connect rows and per-(model, protocol)
# tool rows) run concurrently with this bound. Request count, per-row candidate
# order and verdicts are unchanged; only independent waits overlap.
PROBE_WORKERS = 6

# -- probe result cache (v20) ------------------------------------------------
# Only finished result rows (`event: result` / connect rows) are cached, keyed
# by sha256 of the request parameters. Keys enter the cache key only as their
# fingerprint; the plaintext key is never written to disk.
CACHE_FILE = "search-probe-cache.json"
CACHE_VERSION = 1
CACHE_MAX_ENTRIES = 500
CACHE_MAX_BYTES = 2 * 1024 * 1024


def probe_cache_path() -> Path:
    """search-probe-cache.json next to providers.json (MAGPIE_CONFIG_DIR aware)."""
    return magpie_config_path(CACHE_FILE)


def _cache_key(base_url, key_id, model, protocol, tool_target, prompt, timeout, opts):
    """Stable hash of everything that determines one probe row's outcome."""
    payload = [base_url or "", key_id or "", model or "", protocol or "",
               tool_target or "", prompt or "", float(timeout or 0),
               {k: opts.get(k) for k in sorted(opts or {})}]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_probe_cache() -> dict:
    """Read the cache file; missing / corrupt / wrong version -> empty cache."""
    path = probe_cache_path()
    data = _read_json(path)
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return {"version": CACHE_VERSION, "entries": {}}
    entries = data.get("entries")
    if not isinstance(entries, dict):
        entries = {}
    return {"version": CACHE_VERSION, "entries": entries}


def save_probe_cache(cache: dict) -> None:
    """Atomically write the cache, trimming oldest entries over count / size."""
    entries = cache.get("entries") if isinstance(cache, dict) else None
    if not isinstance(entries, dict):
        return
    # Evict oldest first until under the entry cap.
    items = sorted(entries.items(), key=lambda kv: (kv[1] or {}).get("at", 0))
    if len(items) > CACHE_MAX_ENTRIES:
        items = items[-CACHE_MAX_ENTRIES:]
    entries = dict(items)
    out = {"version": CACHE_VERSION, "entries": entries}
    blob = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    # Evict oldest until the serialized file fits the byte cap (keep >= 1).
    while len(blob.encode("utf-8")) > CACHE_MAX_BYTES and len(entries) > 1:
        oldest = min(entries, key=lambda k: (entries[k] or {}).get("at", 0))
        entries.pop(oldest, None)
        blob = json.dumps({"version": CACHE_VERSION, "entries": entries},
                          ensure_ascii=False, separators=(",", ":"))
    path = probe_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(blob)
            f.write("\n")
        os.replace(tmp, path)
    except OSError:
        pass


def cache_lookup(cache: dict, key: str):
    """Return the cached row (a copy) or None."""
    entry = (cache or {}).get("entries", {}).get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("data"), dict):
        return None
    row = copy.deepcopy(entry["data"])
    row["cached"] = True
    row["cached_at"] = entry.get("at")
    return row


def cache_store(cache: dict, key: str, data: dict) -> None:
    """Store one finished row (no plaintext keys; strips cached markers)."""
    if not isinstance(cache, dict) or not isinstance(data, dict):
        return
    row = copy.deepcopy(data)
    row.pop("cached", None)
    row.pop("cached_at", None)
    cache.setdefault("entries", {})[key] = {"at": time.time(), "data": row}


# Rank candidate outcomes when no tool PASSes: HTTP 200 with no evidence is
# the most informative (the tool was accepted but did not run); among rejects,
# a plain non-JSON/HTML page is the least informative.
_TRY_RANK = {"not_invoked": 0, "empty": 1, "error": 2, "rejected": 3, "auth": 4, "no_model": 5}


def _pick_best(tries):
    """ tries: list of dicts with 'verdict'. Return the most informative one. """
    return min(tries, key=lambda t: (_TRY_RANK.get(t["verdict"], 9), t["index"]))


# Infer, from a row's own measured result, whether that protocol+tool+endpoint
# combination would be usable inside Magpie. Derived from Magpie's source
# (internal/gateway/search.go): searchHosts[Gemini] only accepts
# generativelanguage.googleapis.com; geminiKeySearches / googleAccount are the
# only Gemini entries ranked 5; namedSearcherRank only takes Anthropic/Responses
# relays; translate() (gateway.go) degrades to the first usable provider with
# searchesFor; searchWith (gateway.go:12748) always sends an Anthropic-shaped
# web_search_20250305 helper request; searchedForIt (gateway.go:8015) decides
# passthrough. This is an annotation only — it never changes a verdict.
_MAGPIE_NONE = {"state": "none", "label": "—"}


def magpie_for_row(protocol, tool, verdict, url, kind="tool"):
    """Return {"state","label","why"} for one result row."""
    if kind == "connect":
        return {"state": "na", "label": "—", "why": ""}
    if verdict != "pass":
        return {"state": "none", "label": "—",
                "why": "本行未通过（%s），Magpie 无从可用。" % verdict}
    tool = tool or ""
    if protocol == "openai-responses":
        if tool == "web_search":
            return {"state": "full", "label": "✅ 可用",
                    "why": "Anthropic/Responses 中转勾 Searches 后请求原样透传；Magpie 代搜请求转成 Responses web_search 也能通过，可手动设为代搜供应商。"}
        if tool == "deepseek_web_search":
            return {"state": "passthrough", "label": "◐ 仅透传",
                    "why": "客户端发 deepseek_web_search 时勾 Searches 原样透传；Magpie 代搜请求固定发 Responses web_search，不适用于这个厂商专用名。"}
        if tool == "x_search":
            return {"state": "passthrough", "label": "◐ 仅透传",
                    "why": "x_search 由客户端在 Responses 里声明，勾 Searches 时透传；Magpie 代搜不使用它。"}
        return {"state": "passthrough", "label": "◐ 仅透传",
                "why": "本行通过的是 %s；勾 Searches 时原样透传，Magpie 代搜不使用这个工具名。" % tool}
    if protocol == "anthropic-messages":
        if tool == "web_search_20250305":
            return {"state": "full", "label": "✅ 可用",
                    "why": "Anthropic 中转勾 Searches 后原样透传；Magpie 代搜请求固定声明 web_search_20250305，也通过，可手动设为代搜供应商。"}
        return {"state": "passthrough", "label": "◐ 仅透传",
                "why": "本行通过的是 %s；Magpie 代搜请求固定声明 web_search_20250305。勾 Searches 时客户端发什么就透传什么。" % tool}
    if protocol == "gemini":
        host = (urllib.parse.urlsplit(url or "").hostname or "").lower()
        if host == "generativelanguage.googleapis.com":
            return {"state": "official", "label": "✅ 官方 key",
                    "why": "Google 官方主机：Magpie 认它自搜（Google 登录或官方 AI Studio key）。"}
        return {"state": "direct", "label": "⚠ 仅直连",
                "why": "第三方中转主机：Magpie 的 Gemini 搜索只认 generativelanguage.googleapis.com，不会被选为代搜，协议降级也不会落到 Gemini；只有直连（SDK / curl / 客户端直连）能用。"}
    return {"state": _MAGPIE_NONE["state"], "label": _MAGPIE_NONE["label"],
            "why": "未识别的协议，Magpie 无从可用。"}


def _tool_row(p, target, model, tries, connect_row=None):
    """Build one search-tool result row from candidate attempts."""
    best = _pick_best(tries)
    hit = next((t for t in tries if t["verdict"] == "pass"), None)
    used = hit or best
    res = dict(used["res"])
    tried = [{
        "tool": t["cand"]["tool"], "name": t["cand"].get("name", ""),
        "kind": t["cand"]["kind"], "vendor": t["cand"]["vendor"],
        "http": t["verdict"] and t["res"]["http"], "verdict": t["verdict"],
        "error": short(clean_err(t["res"].get("error") or ""), 160),
        "elapsed_ms": t["elapsed_ms"],
    } for t in tries]
    res.update({
        "protocol": p, "protocol_name": PROTOCOLS[p]["name"],
        "model": model, "model_pick": used["model_pick"],
        "verdict": used["verdict"], "exit": used["exit"],
        "tool_used": used["cand"]["tool"],
        "tool_kind": used["cand"]["kind"],
        "tool_vendor": used["cand"]["vendor"],
        "tool_type": used["cand"]["tool"],
        "tool_label": used["cand"]["tool"],
        "tried": tried, "kind": "tool",
        "connect_ok": (connect_row or {}).get("ok"),
        "row": used["row"],
    })
    res["magpie"] = magpie_for_row(p, res["tool_used"], res["verdict"], res.get("url", ""))
    return res


def clean_err(raw):
    """Small helper for try summaries: pull a JSON error message out."""
    if not raw:
        return ""
    s = str(raw).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            err = obj.get("error") or obj
            if isinstance(err, dict):
                return str(err.get("message") or err.get("msg") or err.get("type") or "")
    except (ValueError, TypeError):
        pass
    return s[:200]


def _model_for(p, ids, model, strict_model, models=None):
    """Return (model_id, pick_label) or (None, 'none')."""
    picked = []
    for m in (models or []):
        s = str(m or "").strip()
        if s and s not in picked:
            picked.append(s)
    if picked:
        return picked[0], "explicit"
    explicit = (model or "").strip()
    cand = model_candidates(ids, UI_KIND_OF[p], explicit or None,
                            allow_fallback=not strict_model)
    return (cand[0], "explicit" if explicit else "auto") if cand else (None, "none")


def _run_tool_row(p, target, model, pick, row_id, base, key, prompt, timeout, opts,
                  connect_row, emit, cancelled=None, cache=None, cache_key=None,
                  key_notice="", cache_lock=None):
    """Try this protocol's tool candidates in order, emit one result row."""
    candidates = TOOL_CANDIDATES[p]
    total = len(candidates)
    emit({"event": "start", "protocol": row_id, "row": row_id, "target": target,
          "models": [model], "pick": pick, "tools": [c["tool"] for c in candidates],
          "index": 1, "total": total, "stage": f"尝试候选 1/{total}"})
    tries = []
    for pos, cand in enumerate(candidates, 1):
        if cancelled is not None and cancelled.is_set():
            return None
        stage = f"尝试候选 {pos}/{total}"
        emit({"event": "try_start", "protocol": row_id, "row": row_id,
              "tool": cand["tool"], "kind": cand["kind"],
              "index": pos, "total": total, "stage": stage})
        t0 = time.time()
        res = run_one(p, base, key, model, prompt, timeout, opts,
                      tool=cand["tool"])
        elapsed = int((time.time() - t0) * 1000)
        verdict, code = verdict_of(res)
        tries.append({
            "cand": cand, "res": res, "verdict": verdict, "exit": code,
            "index": len(tries), "elapsed_ms": elapsed, "model_pick": pick,
            "row": row_id,
        })
        emit({"event": "try", "protocol": row_id, "row": row_id, "tool": cand["tool"],
              "kind": cand["kind"], "http": res["http"], "verdict": verdict,
              "index": pos, "total": total, "stage": stage, "elapsed_ms": elapsed})
        if verdict == "pass":
            break
    if cancelled is not None and cancelled.is_set():
        return None
    data = _tool_row(p, target, model, tries, connect_row)
    data["tested_at"] = time.time()
    if key_notice:
        data["keyNotice"] = key_notice
    emit({"event": "result", "protocol": row_id, "row": row_id, "data": data})
    if cache is not None and cache_key:
        with (cache_lock or threading.Lock()):
            cache_store(cache, cache_key, data)
            cache["_dirty"] = True
    return data


def run_probe_job(base, key, selections, model, prompt, timeout, opts, strict_model, emit,
                  models=None, bases=None, fallback_ids=None, cache=None, use_cache=True,
                  force=False, per_proto_keys=None, key_notices=None, key_mask=None):
    """Run one probe job and push NDJSON-style events to `emit`.

    Per protocol: first a no-tool "connect" row, then a "tool" row that tries
    TOOL_CANDIDATES in order and stops at the first PASS. Protocol rows stay
    protocol-named (no tool in the id); "protocol:tool" API ids are accepted
    for compatibility. With `models` ticked, tool rows are per (model, protocol)
    while connect rows are emitted only once with the first model.

    Independent rows run concurrently (bounded by PROBE_WORKERS): connect rows
    of different protocols overlap, and so do tool rows of different
    (model, protocol) pairs. Inside one row the candidates are still tried in
    TOOL_CANDIDATES order, stopping at the first PASS. `emit` is called under a
    lock, so events from different rows may interleave but never corrupt.

    v20: when `cache` (a dict from load_probe_cache()) is passed and
    `use_cache` is true, each finished connect / tool / x_search row is reused
    from the cache (emitted with cached:true, cached_at) unless `force` is set;
    misses are probed and stored back. Cache keys hash the endpoint, key
    fingerprint, model, protocol and tool target — never a plaintext key.
    """
    emit_lock = threading.Lock()
    cancelled = threading.Event()
    cache_lock = threading.Lock()
    per_proto_keys = per_proto_keys if isinstance(per_proto_keys, dict) else {}
    key_notices = key_notices if isinstance(key_notices, dict) else {}

    def safe_emit(ev):
        if cancelled.is_set():
            return
        try:
            with emit_lock:
                emit(ev)
        except OSError:
            # Client went away (Stop button closed the stream): stop probing.
            cancelled.set()

    def key_for(proto):
        return per_proto_keys.get(proto) or key

    def cache_get(ck):
        if cache is None or not use_cache or force or not ck:
            return None
        with cache_lock:
            return cache_lookup(cache, ck)

    def cache_put(ck, data):
        if cache is None or not ck:
            return
        with cache_lock:
            cache_store(cache, ck, data)
            cache["_dirty"] = True

    picked = []
    for m in (models or []):
        s = str(m or "").strip()
        if s and s not in picked:
            picked.append(s)
    picked = picked[:MAX_MODELS_PER_RUN]
    # With ticked models /models is not needed to pick a model: skip that
    # network round-trip (provider mode still reports Magpie's cached list as
    # the count) so cache hits need zero upstream requests and 获取模型 stays
    # the explicit refresh.
    if picked:
        ids = []
        for m in (fallback_ids or []):
            s_m = str(m or "").strip()
            if s_m and s_m not in ids:
                ids.append(s_m)
    else:
        ids = list_models(base, key, min(timeout, 30.0))
        if not ids and fallback_ids:
            fb = []
            for m in fallback_ids:
                s_m = str(m or "").strip()
                if s_m and s_m not in fb:
                    fb.append(s_m)
            ids = fb
    safe_emit({"event": "models", "count": len(ids), "picked": len(picked)})
    targets = _expand_targets(selections)
    # x_search is the one opt-in tool target: it has no connectivity row of its
    # own (it rides the Responses endpoint) and runs as a single row per run,
    # never one per ticked model — it only works on xAI models, so probing it
    # on every model would spend minutes on calls that can never use it.
    xs_target = next((t for t in targets if t.get("tool") == "x_search"), None)
    tool_targets = [t for t in targets if t.get("tool") != "x_search"]
    results = []

    # ① protocol connectivity — one minimal request without any search tool.
    # Targets are independent, so they run concurrently in a bounded pool.
    def connect_task(target):
        p = target["protocol"]
        pbase = (bases or {}).get(p) or base
        kkey = key_for(p)
        notice = key_notices.get(p, "")
        cm, cpick = _model_for(p, ids, model, strict_model, models=picked)
        if not cm:
            data = {"protocol": p, "protocol_name": PROTOCOLS[p]["name"],
                    "kind": "connect", "url": "", "http": 0, "ok": False,
                    "model": None, "verdict": "no_model", "exit": 15,
                    "error": f"no {UI_KIND_OF[p]} model found in /models",
                    "elapsed_ms": 0, "row": f'{target["id"]}:connect'}
            if notice:
                data["keyNotice"] = notice
        else:
            row_id = f'{target["id"]}:connect'
            ck = _cache_key(pbase, _key_fingerprint(kkey), cm, p, "connect", "", timeout, {})
            hit = cache_get(ck)
            if hit is not None:
                hit["kind"] = "connect"
                hit["row"] = row_id
                if notice:
                    hit["keyNotice"] = notice
                safe_emit({"event": "connect", "protocol": p, "row": row_id, "data": hit})
                return hit
            safe_emit({"event": "connect_start", "protocol": p, "row": row_id,
                       "model": cm, "index": 1, "total": 1, "stage": "连接端点"})
            if cancelled.is_set():
                return None
            t0 = time.time()
            data = probe_connect(p, pbase, kkey, cm, timeout)
            data["elapsed_ms"] = int((time.time() - t0) * 1000)
            data["model"] = cm
            data["model_pick"] = cpick
            data["protocol_name"] = PROTOCOLS[p]["name"]
            data["kind"] = "connect"
            data["row"] = row_id
            data["tested_at"] = time.time()
            if notice:
                data["keyNotice"] = notice
            cache_put(ck, data)
        data["magpie"] = magpie_for_row(p, "", data.get("verdict", ""), data.get("url", ""), kind="connect")
        if cancelled.is_set():
            return None
        safe_emit({"event": "connect", "protocol": p, "row": data["row"], "data": data})
        return data

    connect_rows = {}
    if tool_targets:
        with ThreadPoolExecutor(max_workers=max(1, min(PROBE_WORKERS, len(tool_targets)))) as pool:
            futures = [(t, pool.submit(connect_task, t)) for t in tool_targets]
            for t, fut in futures:
                data = fut.result()
                if data is None:
                    continue
                connect_rows[t["protocol"]] = data
                results.append(data)

    # ② search tool candidates — one row per (model, protocol), concurrently.
    def tool_task(target, pbase, mm, pick, row_id):
        p, tool = target["protocol"], target.get("tool")
        kkey = key_for(p)
        notice = key_notices.get(p, "")
        ck = _cache_key(pbase, _key_fingerprint(kkey), mm, p, target["id"],
                        prompt, timeout, opts)
        hit = cache_get(ck)
        if hit is not None:
            hit["row"] = row_id
            if notice:
                hit["keyNotice"] = notice
            tools = ["x_search"] if tool == "x_search" else [c["tool"] for c in TOOL_CANDIDATES[p]]
            safe_emit({"event": "start", "protocol": row_id, "row": row_id,
                       "target": target, "models": [mm], "pick": pick,
                       "tools": tools, "index": 1, "total": len(tools),
                       "stage": f"尝试候选 1/{len(tools)}"})
            safe_emit({"event": "result", "protocol": row_id, "row": row_id, "data": hit})
            return hit
        if tool == "x_search":  # opt-in advanced target
            safe_emit({"event": "start", "protocol": row_id, "row": row_id,
                       "target": target, "models": [mm], "pick": pick,
                       "tools": ["x_search"], "index": 1, "total": 1,
                       "stage": "尝试候选 1/1"})
            if cancelled.is_set():
                return None
            safe_emit({"event": "try_start", "protocol": row_id, "row": row_id,
                       "tool": "x_search", "kind": "vendor",
                       "index": 1, "total": 1, "stage": "尝试候选 1/1"})
            if cancelled.is_set():
                return None
            t0 = time.time()
            res = probe_xai(pbase, kkey, mm, prompt, timeout, "x_search")
            elapsed = int((time.time() - t0) * 1000)
            verdict, code = verdict_of(res)
            res.update({
                "protocol": p, "protocol_name": PROTOCOLS[p]["name"],
                "model": mm, "model_pick": pick, "verdict": verdict,
                "exit": code, "elapsed_ms": elapsed,
                "tool_used": "x_search", "tool_kind": "vendor",
                "tool_vendor": "xAI（经 Responses 协议）",
                "tool_type": "x_search", "tool_label": "x_search",
                "tried": [{"tool": "x_search", "name": "", "kind": "vendor",
                           "vendor": "xAI（经 Responses 协议）", "http": res["http"],
                           "verdict": verdict, "error": "", "elapsed_ms": elapsed}],
                "kind": "tool", "row": row_id,
                "tested_at": time.time(),
            })
            # An annotation only — the verdict is whatever the endpoint said.
            # x_search needs an xAI model; on others the endpoint rejects it or
            # never calls it, and the reason should say so instead of leaving
            # the owner wondering why their checked x_search produced nothing.
            if verdict != "pass" and not PREFERRED["xai"].search(str(mm or "")):
                res["hint"] = ("x_search 只对 xAI 模型（grok 系列）有意义；当前模型 %s 不是 xAI "
                               "模型，端点通常会拒绝或不调用它，所以这里没有 x_search 结果。" % mm)
            res["magpie"] = magpie_for_row(p, "x_search", verdict, res.get("url", ""))
            if notice:
                res["keyNotice"] = notice
            safe_emit({"event": "try", "protocol": row_id, "row": row_id,
                       "tool": "x_search", "kind": "vendor", "http": res["http"],
                       "verdict": verdict, "index": 1, "total": 1,
                       "stage": "尝试候选 1/1", "elapsed_ms": elapsed})
            if cancelled.is_set():
                return None
            safe_emit({"event": "result", "protocol": row_id, "row": row_id, "data": res})
            cache_put(ck, res)
            return res
        return _run_tool_row(p, target, mm, pick, row_id, pbase, kkey, prompt,
                             timeout, opts, connect_rows.get(p), safe_emit,
                             cancelled=cancelled, cache=cache, cache_key=ck,
                             key_notice=notice, cache_lock=cache_lock)

    def no_model_row(target, pm):
        p = target["protocol"]
        pid = target["id"] + (f"::{pm}" if pm else "")
        data = {
            "protocol": p, "protocol_name": PROTOCOLS[p]["name"],
            "kind": "tool", "tool_used": "", "tool_kind": "",
            "tool_vendor": "", "tool_type": "", "tool_label": "",
            "tried": [], "url": "", "http": 0, "tool_calls": 0,
            "reported_requests": None, "sources": 0, "queries": [],
            "text": "", "no_model": True, "model": None,
            "model_pick": "none", "verdict": "no_model", "exit": 15,
            "error": f"no {UI_KIND_OF[p]} model found in /models",
            "elapsed_ms": 0, "row": pid,
        }
        notice = key_notices.get(p, "")
        if notice:
            data["keyNotice"] = notice
        data["magpie"] = magpie_for_row(p, "", data["verdict"], "")
        safe_emit({"event": "result", "protocol": pid, "row": pid, "data": data})
        results.append(data)

    tasks = []
    model_list = picked or [None]
    for pm in model_list:
        for target in tool_targets:
            p = target["protocol"]
            pbase = (bases or {}).get(p) or base
            if pm is None:
                mm, pick = _model_for(p, ids, model, strict_model)
            else:
                mm, pick = pm, "explicit"
            if not mm:
                no_model_row(target, pm)
                continue
            row_id = target["id"] + (f"::{pm}" if pm else "")
            tasks.append((target, pbase, mm, pick, row_id))

    # ③ opt-in x_search — exactly one row per run. Prefer a ticked xAI model;
    # otherwise fall back to the normal model pick and let the in-row hint say
    # why it produced nothing. (Never one row per ticked model.)
    if xs_target:
        p = xs_target["protocol"]
        pbase = (bases or {}).get(p) or base
        xm = next((m for m in picked if PREFERRED["xai"].search(m)), None)
        if not xm and picked:
            # The UI runs x_search on this same model, so the row ids agree.
            xm = picked[0]
        if xm:
            xmm, xpick = xm, "explicit"
        else:
            xmm, xpick = _model_for(p, ids, model, strict_model, models=picked)
        if not xmm:
            no_model_row(xs_target, picked[0] if picked else None)
        else:
            xrow = xs_target["id"] + (f"::{xmm}" if picked else "")
            tasks.append((xs_target, pbase, xmm, xpick, xrow))

    if tasks:
        with ThreadPoolExecutor(max_workers=max(1, min(PROBE_WORKERS, len(tasks)))) as pool:
            futures = [pool.submit(tool_task, *task) for task in tasks]
            for fut in futures:
                data = fut.result()
                if data is not None:
                    results.append(data)

    if cache is not None and cache.get("_dirty"):
        with cache_lock:
            cache.pop("_dirty", None)
            save_probe_cache(cache)
    cached_n = sum(1 for r in results if r.get("cached"))
    safe_emit({"event": "done", "exit": aggregate_code(results),
               "key": key_mask or mask(key), "models": len(ids), "picked": len(picked),
               "rows": len(results), "cached": cached_n,
               "fresh": len(results) - cached_n})


def _csp(port: int, inline_script: bool = False) -> str:
    """CSP for pages served by this loopback service.

    A Magpie plugin page embeds this service in a sandboxed iframe; on
    macOS/Linux the parent frame is wails://localhost, which `*` does not
    match, so name the scheme explicitly. The sandboxed frame has an opaque
    origin (null) and needs the loopback origin in connect-src/script-src.
    """
    loop = f"http://127.0.0.1:{port} http://localhost:{port}"
    script = "'self' " + loop + (" 'unsafe-inline'" if inline_script else "")
    return "; ".join([
        "default-src 'self'",
        f"script-src {script}",
        f"style-src 'self' 'unsafe-inline' {loop}",
        f"img-src 'self' data: {loop}",
        f"font-src 'self' data: {loop}",
        f"connect-src 'self' {loop}",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors * wails:",
    ])


def _cors(req, port: int):
    """Headers for a sandboxed (Origin: null) or loopback caller.

    X-Probe-Token triggers a CORS preflight, so OPTIONS must be answered and
    every API response must echo the caller's origin when it is allowed.
    """
    origin = req.headers.get("Origin")
    headers = {"Vary": "Origin"}
    if origin == "null":
        headers["Access-Control-Allow-Origin"] = "null"
    elif origin:
        o = str(origin).strip().lower().rstrip("/")
        if o in (f"http://127.0.0.1:{port}", f"http://localhost:{port}", f"http://[::1]:{port}"):
            headers["Access-Control-Allow-Origin"] = str(origin)
    return headers


def _make_handler(html_dir: Path, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "search-probe/1.0"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            return

        # -- helpers -----------------------------------------------------
        def _send(self, code, ctype, data: bytes, *, html: bool = False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if html:
                # ui.html carries an inline script and is framed by Magpie.
                self.send_header("Content-Security-Policy", _csp(self.server.server_address[1], inline_script=True))
            for k, v in _cors(self, self.server.server_address[1]).items():
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

        def do_OPTIONS(self):
            # Preflight for the custom X-Probe-Token header from the sandboxed
            # (opaque-origin) Magpie frame.
            headers = _cors(self, self.server.server_address[1])
            headers.update({
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "X-Probe-Token, Content-Type",
                "Access-Control-Max-Age": "600",
            })
            self.send_response(204)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _json(self, code, obj):
            self._send(code, "application/json; charset=utf-8",
                       json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _authed(self):
            # Custom header forces a CORS preflight for other origins, and the
            # random per-launch token is only embedded in the served HTML.
            return secrets.compare_digest(
                self.headers.get("X-Probe-Token") or "", token
            )

        def _body(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return None
            if n < 0 or n > 2_000_000:
                return None
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None

        # -- routes ------------------------------------------------------
        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path == "/favicon.ico":
                self._send(204, "image/x-icon", b"")
                return
            static = {
                "/app.css": ("app.css", "text/css; charset=utf-8"),
                "/theme.js": ("theme.js", "application/javascript; charset=utf-8"),
            }
            pages = {"/": "ui.html", "/ui.html": "ui.html",
                     "/agents.html": "agents.html"}
            if path in static:
                name, ctype = static[path]
            elif path in pages:
                name, ctype = pages[path], "text/html; charset=utf-8"
            else:
                self._send(404, "text/plain; charset=utf-8", b"not found")
                return
            f = html_dir / name
            if not f.exists():
                self._send(404, "text/plain; charset=utf-8", b"file missing")
                return
            text = f.read_text(encoding="utf-8")
            if name == "ui.html":
                text = text.replace(UI_TOKEN_MARK, token)
            self._send(200, ctype, text.encode("utf-8"), html=ctype.startswith("text/html"))

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if path not in ("/api/ping", "/api/models", "/api/probe",
                            "/api/magpie/providers",
                            "/api/mcp/providers", "/api/mcp/configure", "/api/mcp/test"):
                self._json(404, {"error": "not found"})
                return
            if not self._authed():
                self._json(403, {"error": "bad token"})
                return
            if path == "/api/ping":
                self._json(200, {"ok": True, "version": "1.0"})
                return
            body = self._body()
            if body is None:
                self._json(400, {"error": "invalid JSON body"})
                return
            if path == "/api/magpie/providers":
                self._json(200, probe_providers_payload())
                return
            if path == "/api/mcp/providers":
                self._json(200, mcp_providers_payload())
                return
            if path == "/api/mcp/configure":
                result = mcp_configure(body)
                self._json(200 if result.get("ok") else 400, result)
                return
            if path == "/api/mcp/test":
                result = mcp_test(body)
                self._json(200, result)
                return
            try:
                timeout = float(body.get("timeout") or 120)
            except (TypeError, ValueError):
                timeout = 120.0
            timeout = max(5.0, min(UI_MAX_TIMEOUT, timeout))
            pid = str(body.get("provider") or "").strip()
            key_id = str(body.get("key_id") or "").strip()
            force = bool(body.get("force"))
            if path == "/api/models":
                if pid:
                    prov = load_probe_provider(pid)
                    if prov is None:
                        self._json(400, {"error": "provider not found: " + pid})
                        return
                    keys = prov.get("keys") or []
                    if not keys:
                        self._json(400, {"error": "provider has no key: " + pid})
                        return
                    # key_id selects a specific enabled key; protocol "" accepts
                    # any key. Without key_id the first enabled key is used.
                    entry, notice = _select_provider_key(keys, key_id, "")
                    if entry is None:
                        self._json(400, {"error": notice or ("provider has no key: " + pid)})
                        return
                    pkey = entry["key"]
                    bases = []
                    for kind_key in ("openai-responses", "anthropic-messages", "gemini", "chat"):
                        b = (prov["urls"] or {}).get(kind_key)
                        if b and b not in bases:
                            bases.append(b)
                    ids, detail = [], []
                    for b in bases:
                        ids = list_models(b, pkey, min(timeout, 30.0), detail=detail)
                        if ids:
                            break
                    if ids:
                        out = {"models": ids, "picks": _model_picks(ids), "source": "network",
                               "key_id": entry["id"], "keyMask": entry["mask"]}
                    else:
                        cached = prov["models"]
                        out = {"models": cached, "picks": _model_picks(cached), "source": "cache",
                               "key_id": entry["id"], "keyMask": entry["mask"]}
                    if notice:
                        out["keyNotice"] = notice
                    if detail:
                        out["detail"] = "；".join(detail)
                    self._json(200, out)
                    return
                base = str(body.get("base_url") or "").strip()
                key = str(body.get("key") or "").strip()
                if not base:
                    self._json(400, {"error": "base_url is required"})
                    return
                if not key:
                    self._json(400, {"error": "API key is required"})
                    return
                detail = []
                ids = list_models(base, key, min(timeout, 30.0), detail=detail)
                out = {"models": ids, "picks": _model_picks(ids)}
                if detail:
                    out["detail"] = "；".join(detail)
                self._json(200, out)
                return
            # /api/probe — stream NDJSON chunks so rows fill in as they finish
            bases = None
            fallback_ids = None
            per_proto_keys = None
            key_notices = None
            protocols = body.get("protocols")
            if not isinstance(protocols, list) or not protocols:
                protocols = ["all"]
            protocols = [str(p) for p in protocols][:12]
            if pid:
                prov = load_probe_provider(pid)
                if prov is None:
                    self._json(400, {"error": "provider not found: " + pid})
                    return
                keys = prov.get("keys") or []
                if not keys:
                    self._json(400, {"error": "provider has no key: " + pid})
                    return
                key = prov["key"]
                base = prov["primary"]
                urls = prov["urls"] or {}
                kept = []
                for t in _expand_targets(protocols):
                    proto = t["protocol"]
                    if proto == "openai-responses" and t.get("tool") == "x_search":
                        configured = bool(urls.get("openai-responses"))
                    else:
                        configured = bool(urls.get(proto))
                    if configured and t["id"] not in kept:
                        kept.append(t["id"])
                if not kept:
                    self._json(400, {"error": "这个供应商在 Magpie 里没有配置可探测的协议地址"})
                    return
                protocols = kept
                bases = urls
                fallback_ids = prov["models"]
                # Per-protocol key selection: a protocol-restricted key that
                # does not match falls back to a matching enabled key with a
                # keyNotice; no matching key at all -> 400 with the reason.
                per_proto_keys = {}
                key_notices = {}
                for t in _expand_targets(protocols):
                    proto = t["protocol"]
                    if proto in per_proto_keys:
                        continue
                    entry, notice = _select_provider_key(keys, key_id, proto)
                    if entry is None:
                        self._json(400, {"error": notice or ("供应商没有适用于 %s 协议的 key" % proto)})
                        return
                    per_proto_keys[proto] = entry["key"]
                    if notice:
                        key_notices[proto] = notice
                if not per_proto_keys:
                    key = prov["key"]
            else:
                base = str(body.get("base_url") or "").strip()
                key = str(body.get("key") or "").strip()
                if not base:
                    self._json(400, {"error": "base_url is required"})
                    return
                if not key:
                    self._json(400, {"error": "API key is required"})
                    return
            # models: optional array of model ids to probe one-by-one across
            # every selected target. Capped to keep one click bounded.
            raw_models = body.get("models")
            models = []
            if isinstance(raw_models, list):
                for m in raw_models:
                    if isinstance(m, str) and m.strip() and m.strip() not in models:
                        models.append(m.strip())
            models = models[:MAX_MODELS_PER_RUN]
            prompt = str(body.get("prompt") or "").strip() or PROMPT
            opts = {
                "openai_tool": body.get("openai_tool") or "web_search",
                "anthropic_tool": body.get("anthropic_tool") or "web_search_20260318",
            }
            cache = load_probe_cache()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in _cors(self, self.server.server_address[1]).items():
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            send_lock = threading.Lock()

            def chunk(data: bytes):
                self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
                self.wfile.flush()

            def emit(ev):
                # Probe rows run on worker threads; serialize the chunked writes.
                with send_lock:
                    chunk((json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8"))

            try:
                run_probe_job(base, key, protocols, body.get("model"),
                              prompt, timeout, opts,
                              bool(body.get("strict_model")), emit,
                              models=models, bases=bases, fallback_ids=fallback_ids,
                              cache=cache, use_cache=True, force=force,
                              per_proto_keys=per_proto_keys,
                              key_notices=key_notices)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as e:  # noqa: BLE001 - report, don't crash the server
                try:
                    emit({"event": "error", "message": f"{type(e).__name__}: {e}"})
                except OSError:
                    return
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass

    return Handler


def serve_ui(port: int = 0, open_browser: bool = True):
    """Run the local app server and open the UI window (blocks until Ctrl+C)."""
    html_dir = Path(__file__).resolve().parent
    if not (html_dir / "ui.html").exists():
        sys.exit(f"ui.html not found next to {__file__}")
    token = secrets.token_urlsafe(18)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(html_dir, token))
    httpd.daemon_threads = True
    real_port = httpd.server_address[1]
    url = f"http://127.0.0.1:{real_port}/ui.html"
    print(f"search-probe app: {url}")
    print("bound to 127.0.0.1 · Ctrl+C to stop")
    if open_browser:
        chrome = chrome_bin()
        if chrome:
            subprocess.Popen(
                [chrome, f"--app={url}", "--window-size=1320,900"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


def read_key(args) -> str:
    if args.key_file:
        with open(os.path.expanduser(args.key_file), "r", encoding="utf-8") as f:
            key = f.read().strip()
    elif args.key_env:
        key = os.environ.get(args.key_env, "").strip()
    else:
        key = ""
    if not key:
        sys.exit(f"no key: set --key-env {args.key_env or '<VAR>'} or --key-file <path>")
    return key


def read_all(resp, limit):
    """Read a response body; keep whatever arrived when the peer cuts the stream.

    Long SSE runs through relays often die mid-flight (http.client.IncompleteRead)
    or simply get truncated. The events already received are still the evidence we
    need, so partial bytes are returned instead of being turned into a transport error.
    """
    buf = b""
    try:
        while len(buf) < limit:
            chunk = resp.read(65536)
            if not chunk:
                break
            buf += chunk
    except http.client.IncompleteRead as e:
        buf += e.partial or b""
    except (socket.timeout, TimeoutError):
        if not buf:
            raise
    return buf


def do_request(method, url, headers, payload=None, timeout=120.0, retries=3):
    """HTTP request with bounded retries for transport errors.

    `retries` is the total number of attempts (default 3 for probes, which may
    drop long SSE connections). GET /models passes retries=1 so a dead
    candidate fails fast instead of stalling model discovery.
    """
    data = None
    headers = dict(headers)
    headers.setdefault("User-Agent", "search-probe/1.0")
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    last = ""
    attempts = max(1, int(retries or 1))
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.headers.get("content-type", ""), read_all(r, MAX_BODY)
        except urllib.error.HTTPError as e:
            try:
                raw = e.read(MAX_BODY)
            except Exception:
                raw = b""
            return e.code, e.headers.get("content-type", "") if e.headers else "", raw
        except Exception as e:  # noqa: BLE001 - transport errors are part of the report
            last = str(e)
            if attempt < attempts - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
    return 0, "", last.encode("utf-8", "replace")


def post(url, headers, payload, timeout):
    return do_request("POST", url, headers, payload, timeout)


def parse_body(raw: bytes, ctype: str = ""):
    text = raw.decode("utf-8", "replace")
    head = text.lstrip()
    is_sse = "text/event-stream" in (ctype or "").lower() or head.startswith(
        ("data:", "event:", "id:", ":")
    )
    if is_sse:
        events = []
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                events.append(json.loads(data))
            except json.JSONDecodeError:
                pass
        if events:
            return {"_sse": events, "_text": text}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    return {"_text": text}


def short(text: str, n: int = 220) -> str:
    return " ".join(str(text).split())[:n]


# ---------------------------------------------------------------- URL builders

def join(base: str, path: str) -> str:
    return base.rstrip("/") + "/" + path.lstrip("/")


def models_urls(base: str):
    """Candidate /models URLs for a user-entered base, deduped (max 4).

    Accepts a full `https://host/v1/models`, `https://host/v1`,
    `https://host/v1beta`, `https://host/anthropic/v1`, `https://host`, etc.
    """
    b = str(base or "").strip().rstrip("/")
    if not b:
        return []
    cands = []

    def add(u):
        u = str(u or "").strip().rstrip("/")
        if u and u not in cands:
            cands.append(u)

    if b.endswith("/models"):
        add(b)
        return cands
    if b.endswith("/v1beta"):
        add(b + "/models")
        add(b[: -len("/v1beta")] + "/v1/models")
    elif b.endswith("/v1"):
        add(b + "/models")
        add(b[: -len("/v1")] + "/v1/models")
        if b.endswith("/anthropic/v1"):
            add(b[: -len("/v1")] + "/models")
    else:
        add(b + "/v1/models")
        add(b + "/models")
    # Extra fallbacks for relay-style bases (e.g. https://host/anthropic/v1 ->
    # /v1/models at the root). Cap at 4 concrete URLs.
    if "/anthropic/" in b and not b.endswith("/models"):
        root = b.split("/anthropic/", 1)[0]
        add(root + "/v1/models")
    if not b.endswith("/models"):
        add(b + "/models")
    return cands[:4]


def responses_url(base: str) -> str:
    b = base.rstrip("/")
    if b.endswith("/responses"):
        return b
    if b.endswith("/v1"):
        return b + "/responses"
    return b + "/v1/responses"


def anthropic_url(base: str) -> str:
    """Standard Anthropic Messages path. Callers fall back to the DeepSeek
    `/anthropic/v1/messages` variant when the plain path returns 404/405 or
    an HTML page (see `_anthropic_post`)."""
    b = base.rstrip("/")
    if b.endswith("/v1/messages") or b.endswith("/anthropic/v1/messages"):
        return b
    if b.endswith("/v1"):
        return b + "/messages"
    return b + "/v1/messages"


def _anthropic_post(base, headers, payload, timeout):
    """POST to the Anthropic Messages path, retrying DeepSeek's compat path.

    DeepSeek serves `/anthropic/v1/messages`, not `/v1/messages`. If the first
    path is missing (404/405) or returns an HTML page, retry once on the
    compat path. Returns (status, ctype, raw, url).
    """
    url = anthropic_url(base)
    status, ctype, raw = post(url, headers, payload, timeout)
    looks_html = "html" in (ctype or "").lower() or raw.lstrip()[:1] == b"<"
    if (status in (404, 405) or looks_html) and "/anthropic" not in url:
        compat = base.rstrip("/") + "/anthropic/v1/messages"
        s2, c2, r2 = post(compat, headers, payload, timeout)
        # Only take the fallback if it produced JSON or a real API result.
        html2 = "html" in (c2 or "").lower() or r2.lstrip()[:1] == b"<"
        if s2 and not html2:
            return s2, c2, r2, compat
    return status, ctype, raw, url


def gemini_url(base: str, model: str) -> str:
    b = base.rstrip("/")
    if ":generateContent" in b:
        return b
    if b.endswith("/v1"):
        b = b[:-3]
    if b.endswith("/v1beta"):
        return f"{b}/models/{urllib.parse.quote(model, safe='')}:generateContent"
    return f"{b}/v1beta/models/{urllib.parse.quote(model, safe='')}:generateContent"


# --------------------------------------------------------------------- probes

# DeepSeek web_search_call items carry a `kind`; only actual searches count.
# open_page / find_in_page / read_url are page actions, not searches.
DS_SEARCH_KINDS = {"search", "deep_search", "image_search", "deep_image_search"}
DS_PAGE_KINDS = {"open_page", "find_in_page", "read_url", "open", "find"}


def probe_connect(protocol, base, key, model, timeout):
    """A minimal request with NO search tool: does this endpoint speak the
    protocol at all with this key/model? Returns {protocol, url, http, ok,
    error, model}. Never sends a tools field. """
    kind = UI_KIND_OF.get(protocol, "openai")
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json, text/event-stream",
        "anthropic-version": "2023-06-01",
        "x-api-key": key,
        "x-goog-api-key": key,
    }
    if protocol == "openai-responses":
        url = responses_url(base)
        payload = {"model": model, "input": "hi", "max_output_tokens": 1}
        status, ctype, raw = post(url, headers, payload, timeout)
    elif protocol == "anthropic-messages":
        payload = {"model": model, "max_tokens": 1,
                   "messages": [{"role": "user", "content": "hi"}]}
        status, ctype, raw, url = _anthropic_post(base, headers, payload, timeout)
    elif protocol == "gemini":
        url = gemini_url(base, model)
        payload = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                   "generationConfig": {"maxOutputTokens": 1}}
        status, ctype, raw = post(url, headers, payload, timeout)
    else:
        raise ValueError(protocol)
    body = parse_body(raw, ctype)
    err = error_text(body, status)
    ok = status == 200 and "_text" not in body and not err
    if status == 0:
        verdict, code = "error", 14
    elif status in (401, 403):
        verdict, code = "auth", 13
    elif status != 200:
        verdict, code = "rejected", 12
    elif not ok:
        verdict, code = "error", 14
    else:
        verdict, code = "pass", 0
    return {
        "protocol": protocol, "url": url, "http": status, "ok": ok,
        "verdict": verdict, "exit": code,
        "error": short(err) if err else None, "non_json": ("_text" in body and "_sse" not in body and status == 200),
    }


def probe_openai_responses(base, key, model, prompt, timeout, tool_type="web_search"):
    url = responses_url(base)
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "text/event-stream, application/json",
    }
    payload = {
        "model": model,
        "input": prompt,
        "tools": [{"type": tool_type}],  # one declaration only — never mix server tools
        "max_output_tokens": 512,
        "stream": True,
    }
    status, ctype, raw = post(url, headers, payload, timeout)
    body = parse_body(raw, ctype)
    calls, usage, text, annotations = [], {}, "", 0

    def collect(items):
        nonlocal text, annotations
        for item in items or []:
            if item.get("type") == "web_search_call":
                kind = str(item.get("kind") or (item.get("action") or {}).get("kind") or "").lower()
                if kind in DS_PAGE_KINDS:
                    continue  # open_page / find_in_page are not searches
                if item not in calls:
                    calls.append(item)
            elif item.get("type") == "message":
                for c in item.get("content") or []:
                    if c.get("type") in ("output_text", "text"):
                        text += c.get("text") or ""
                        annotations += len(c.get("annotations") or [])

    if "_sse" in body:
        for ev in body["_sse"]:
            et = ev.get("type")
            if et == "response.output_item.done":
                collect([ev.get("item") or {}])
            elif et == "response.completed":
                resp = ev.get("response") or {}
                usage = resp.get("usage") or {}
                collect(resp.get("output") or [])
    elif status == 200:
        usage = body.get("usage") or {}
        collect(body.get("output") or [])

    sources, queries = 0, []
    for c in calls:
        action = c.get("action") or {}
        kind = str(c.get("kind") or action.get("kind") or "").lower()
        if kind in DS_PAGE_KINDS:
            continue  # page actions are not searches
        qs = action.get("queries")
        if isinstance(qs, list):
            queries.extend(str(q) for q in qs if q)
        elif action.get("query"):
            queries.append(action["query"])
        sources += len(action.get("sources") or [])
        # DeepSeek sometimes puts queries/sources on the item itself.
        if not qs and isinstance(c.get("queries"), list):
            queries.extend(str(q) for q in c["queries"] if q)
        if not action.get("sources") and isinstance(c.get("sources"), list):
            sources += len(c["sources"])
    sources = max(sources, annotations)
    stu = (usage or {}).get("server_tool_use") or {}
    reported = stu.get("web_search_requests")
    if reported is None:
        # DeepSeek exposes tool_search / tool_fetch / tool_image_search.
        for k in ("tool_search", "tool_image_search", "tool_fetch"):
            if stu.get(k) is not None:
                reported = stu[k]
                break
    return {
        "protocol": "openai-responses",
        "tool_type": tool_type,
        "url": url,
        "http": status,
        "tool_calls": len(calls),
        "reported_requests": reported,
        "sources": sources,
        "queries": queries,
        "text": short(text),
        "non_json": ("_text" in body and "_sse" not in body and status == 200),
        "error": error_text(body, status),
    }


def probe_anthropic(base, key, model, prompt, timeout, tool_type="web_search_20260318"):
    """Anthropic Messages. Two tool families:
      - web_search_* dated names (Anthropic standard): name=web_search, max_uses=3.
      - deepseek_web_search (DeepSeek vendor server tool): no name/max_uses;
        only input.action=='search' counts as a search call.
    """
    headers = {
        "anthropic-version": "2023-06-01",
        "Authorization": f"Bearer {key}",
        "x-api-key": key,
        "Accept": "application/json",
    }
    if tool_type == "deepseek_web_search":
        tool = {"type": "deepseek_web_search", "name": "deepseek_web_search"}
    else:
        tool = {"type": tool_type, "name": "web_search", "max_uses": 3}
    payload = {
        "model": model,
        "max_tokens": 800,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [tool],
    }
    status, ctype, raw, url = _anthropic_post(base, headers, payload, timeout)
    body = parse_body(raw, ctype)
    calls, results, queries, text, result_error = [], 0, [], "", None

    def is_search_block(b):
        if tool_type != "deepseek_web_search":
            return b.get("name") == "web_search"
        inp = b.get("input") or {}
        action = str(inp.get("action") or b.get("action") or b.get("kind") or "").lower()
        if action:
            return action == "search"
        return bool(inp.get("queries") or inp.get("query"))

    if status == 200:
        for b in body.get("content") or []:
            t = b.get("type")
            if t == "server_tool_use" and is_search_block(b):
                calls.append(b)
                inp = b.get("input") or {}
                qs = inp.get("queries")
                if isinstance(qs, list):
                    queries.extend(str(q) for q in qs if q)
                elif inp.get("query"):
                    queries.append(inp["query"])
            elif t == "web_search_tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    results += len(c)
                elif isinstance(c, dict):
                    result_error = c.get("error_code") or c.get("type")
            elif t == "text":
                text += b.get("text") or ""
    usage = (body.get("usage") or {}).get("server_tool_use") or {}
    reported = usage.get("web_search_requests")
    if reported is None and tool_type == "deepseek_web_search":
        reported = usage.get("tool_search")
    return {
        "protocol": "anthropic-messages",
        "tool_type": tool_type,
        "url": url,
        "http": status,
        "tool_calls": len(calls),
        "reported_requests": reported,
        "sources": results,
        "queries": queries,
        "text": short(text),
        "non_json": ("_text" in body and "_sse" not in body and status == 200),
        "error": error_text(body, status),
        "result_error": result_error,
    }


def probe_gemini(base, key, model, prompt, timeout):
    url = gemini_url(base, model)
    headers = {
        "x-goog-api-key": key,
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
    }
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"maxOutputTokens": 512},
    }
    status, ctype, raw = post(url, headers, payload, timeout)
    body = parse_body(raw, ctype)
    queries, chunks, text = [], 0, ""
    tool_prompt_tokens = None
    um = body.get("usageMetadata")
    if isinstance(um, dict) and "toolUsePromptTokenCount" in um:
        tool_prompt_tokens = um.get("toolUsePromptTokenCount")
    if status == 200:
        cand = (body.get("candidates") or [{}])[0]
        gm = cand.get("groundingMetadata") or {}
        queries = gm.get("webSearchQueries") or []
        chunks = len(gm.get("groundingChunks") or [])
        for p in (cand.get("content") or {}).get("parts") or []:
            text += p.get("text") or ""
    # Real grounding can carry sources but an empty webSearchQueries list
    # (YYDS Gemini returned 9 groundingChunks with webSearchQueries: []). Count
    # grounding with sources as an executed search so verdict_of() gives PASS
    # instead of NOT_INVOKED. Queries-only (no chunks) still counts as EMPTY;
    # no groundingMetadata at all still counts as NOT_INVOKED.
    tool_calls = len(queries) if queries else (1 if chunks else 0)
    return {
        "protocol": "gemini",
        "url": url,
        "http": status,
        "tool_prompt_tokens": tool_prompt_tokens,
        "tool_calls": tool_calls,
        "reported_requests": None,
        "sources": chunks,
        "queries": queries,
        "text": short(text),
        "non_json": ("_text" in body and "_sse" not in body and status == 200),
        "error": error_text(body, status),
    }


def probe_xai(base, key, model, prompt, timeout, tool):
    """xAI Responses: web_search is a hosted tool; x_search is a family of
    custom_tool_call items (x_keyword_search / x_user_search / x_thread_fetch)."""
    url = responses_url(base)
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "text/event-stream, application/json",
    }
    payload = {
        "model": model,
        "input": prompt,
        "tools": [{"type": tool}],
        "max_output_tokens": 512,
        "stream": True,
    }
    status, ctype, raw = post(url, headers, payload, timeout)
    body = parse_body(raw, ctype)
    x_calls, web_calls, annotations, text, usage = [], [], 0, "", {}

    def handle_item(item):
        nonlocal annotations, text
        t = item.get("type")
        if t == "custom_tool_call" and str(item.get("name", "")).startswith("x_"):
            x_calls.append(item)
        elif t == "web_search_call":
            web_calls.append(item)
        elif t == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    text += c.get("text") or ""
                    annotations += len(c.get("annotations") or [])

    if "_sse" in body:
        for ev in body["_sse"]:
            et = ev.get("type")
            if et == "response.output_item.done":
                handle_item(ev.get("item") or {})
            elif et == "response.output_text.annotation.added":
                annotations += 1
            elif et == "response.completed":
                resp = ev.get("response") or {}
                usage = resp.get("usage") or {}
                for item in resp.get("output") or []:
                    handle_item(item)
    elif status == 200:
        usage = body.get("usage") or {}
        for item in body.get("output") or []:
            handle_item(item)

    details = usage.get("server_side_tool_usage_details") or {}
    calls = x_calls if tool == "x_search" else web_calls
    queries, sources = [], 0
    if tool == "x_search":
        for c in calls:
            raw_input = c.get("input")
            if isinstance(raw_input, str):
                try:
                    inp = json.loads(raw_input)
                except json.JSONDecodeError:
                    inp = {}
            else:
                inp = raw_input or {}
            q = inp.get("query") or inp.get("post_id")
            if q:
                queries.append(str(q))
        sources = max(annotations, details.get("x_posts_fetched") or 0)
        reported = details.get("x_search_calls")
    else:
        for c in calls:
            action = c.get("action") or {}
            q = action.get("query")
            if q:
                queries.append(q)
            sources += len(action.get("sources") or [])
        sources = max(sources, annotations)
        reported = details.get("web_search_calls")

    return {
        "protocol": "openai-responses",
        "tool_type": tool,
        "url": url,
        "http": status,
        "tool_calls": len(calls),
        "reported_requests": reported,
        "sources": sources,
        "queries": queries,
        "text": short(text),
        "non_json": ("_text" in body and "_sse" not in body and status == 200),
        "error": error_text(body, status),
    }


# ---------------------------------------------------------------- model list

MODELS_TIMEOUT_CAP = 8.0


def _parse_models_body(raw: bytes, ctype: str) -> list:
    body = parse_body(raw, ctype)
    data = body.get("data") or body.get("models") or []
    ids = []
    for m in data:
        if not isinstance(m, dict):
            continue
        mid = m.get("id") or m.get("name")
        if not mid:
            continue
        if isinstance(mid, str) and mid.startswith("models/"):
            mid = mid.split("/", 1)[1]
        ids.append(mid)
    return ids


def list_models(base, key, timeout, detail=None):
    """Fetch the model list from a user-entered base URL.

    v20 speed-ups:
      - candidate URLs from models_urls() are requested concurrently (<= 4);
      - each candidate uses min(timeout, 8s) and a single attempt (retries=1,
        no sleep) so a dead relay fails fast;
      - headers cover Bearer, x-api-key and x-goog-api-key (some relays only
        accept one of them).
    When `detail` (a list) is given, one "GET <url> → HTTP <status>" line per
    attempted candidate is appended for the UI's error message.
    """
    headers = {
        "Authorization": f"Bearer {key}",
        "x-api-key": key,
        "x-goog-api-key": key,
        "Accept": "application/json",
        "User-Agent": "search-probe/1.0",
    }
    urls = models_urls(base)
    if not urls:
        return []
    try:
        per = float(timeout or MODELS_TIMEOUT_CAP)
    except (TypeError, ValueError):
        per = MODELS_TIMEOUT_CAP
    per = max(1.0, min(per, MODELS_TIMEOUT_CAP))

    def fetch(idx, url):
        status, ctype, raw, err = 0, "", b"", ""
        try:
            status, ctype, raw = do_request("GET", url, headers, None, per, retries=1)
        except Exception as e:  # noqa: BLE001 - report as a candidate failure
            err = str(e)
        ids = _parse_models_body(raw, ctype) if status == 200 else []
        if status != 200 and not err:
            msg = ""
            try:
                msg = clean_err(raw.decode("utf-8", "replace"))
            except Exception:  # noqa: BLE001
                msg = ""
            err = msg or ("" if status else "network error")
        return idx, url, status, ids, err

    outcomes = {}
    pool = ThreadPoolExecutor(max_workers=max(1, min(4, len(urls))))
    futs = [pool.submit(fetch, i, u) for i, u in enumerate(urls)]
    try:
        for fut in as_completed(futs):
            try:
                idx, url, status, ids, err = fut.result()
            except Exception:  # noqa: BLE001
                continue
            outcomes[idx] = (url, status, ids, err)
            if ids:
                for f in futs:
                    f.cancel()
                break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if detail is not None:
        for i, u in enumerate(urls):
            if i in outcomes:
                url, status, ids, err = outcomes[i]
                if ids:
                    detail.append("GET %s → HTTP %s（%d 个模型）" % (url, status, len(ids)))
                else:
                    detail.append("GET %s → HTTP %s%s" % (
                        url, status if status else "—",
                        ("；" + short(err, 80)) if err else ""))
            else:
                detail.append("GET %s → 未等待（另一候选已成功）" % u)
    for i in range(len(urls)):
        if i in outcomes and outcomes[i][2]:
            return outcomes[i][2]
    return []


BAD_MODEL = re.compile(r"(image|tts|whisper|embed|rerank|moderation|audio|realtime)", re.I)
PREFERRED = {
    "openai": re.compile(r"^(gpt|o\d|chatgpt)", re.I),
    "anthropic": re.compile(r"^claude", re.I),
    "gemini": re.compile(r"^gemini", re.I),
    "deepseek": re.compile(r"^deepseek", re.I),
    "xai": re.compile(r"^grok", re.I),
}
# Strongest first. A weak model can accept the tool but never call it.
RANK_HINTS = {
    "openai": ["gpt-6.3", "gpt-6.2", "gpt-6.1", "gpt-6", "gpt-5.6", "gpt-5.5", "gpt-5"],
    "anthropic": ["opus-5-5", "opus-5", "opus-4", "sonnet-5", "sonnet-4", "haiku-5", "haiku-4"],
    "gemini": ["gemini-4", "gemini-3.8", "gemini-3", "gemini-2.5"],
    "deepseek": ["deepseek-flash", "deepseek-v4"],
    "xai": ["grok-4.7", "grok-4.6", "grok-4.5", "grok-4"],
}


def rank_models(models, kind):
    hints = RANK_HINTS.get(kind, [])

    def key(m):
        low = m.lower()
        for i, h in enumerate(hints):
            if h in low:
                return i
        return len(hints)

    return sorted(models, key=key)


def model_candidates(ids, kind, explicit=None, allow_fallback=True):
    if explicit:
        return [explicit]
    usable = [i for i in ids if not BAD_MODEL.search(i)]
    preferred = [i for i in usable if PREFERRED[kind].search(i)]
    if preferred:
        return rank_models(preferred, kind)
    if allow_fallback and usable:
        return [usable[0]]
    return []


# ------------------------------------------------------------------ verdicts

def error_text(body, status):
    if status == 200 and "_sse" not in body:
        if "_text" in body and body["_text"]:
            return short(body["_text"])
        return None
    if "_sse" in body:
        for ev in body["_sse"]:
            if ev.get("type") == "error":
                e = ev.get("error") or ev
                return short(json.dumps(e, ensure_ascii=False))
        return None
    if isinstance(body, dict):
        err = body.get("error")
        if err:
            return short(json.dumps(err, ensure_ascii=False))
        if "_text" in body:
            return short(body["_text"])
    return None


def verdict_of(res):
    status = res["http"]
    if res.get("no_model"):
        return "no_model", 15
    if status == 0:
        return "error", 14
    if status in (401, 403):
        return "auth", 13
    if status != 200:
        return "rejected", 12
    if res.get("non_json"):
        return "error", 14
    if res["tool_calls"] > 0 and res["sources"] > 0:
        return "pass", 0
    if res["tool_calls"] > 0 and res["sources"] == 0:
        return "empty", 10
    return "not_invoked", 11


def aggregate_code(results):
    codes = [r["exit"] for r in results]
    for c in (0, 10, 11, 12, 13, 14, 15):
        if c in codes:
            return c
    return 14


# ---------------------------------------------------------------------- main

def run_one(protocol, base, key, model, prompt, timeout, opts, tool=None):
    """Run one (protocol, tool declaration) probe. `tool` is the exact tool
    name to declare: a standard dated name, a vendor name, or x_search."""
    if protocol == "openai-responses":
        if tool == "x_search":
            return probe_xai(base, key, model, prompt, timeout, "x_search")
        return probe_openai_responses(
            base, key, model, prompt, timeout, tool_type=tool or opts["openai_tool"]
        )
    if protocol == "anthropic-messages":
        return probe_anthropic(
            base, key, model, prompt, timeout, tool_type=tool or opts["anthropic_tool"]
        )
    if protocol == "gemini":
        return probe_gemini(base, key, model, prompt, timeout)
    raise ValueError(protocol)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Probe one endpoint across wire protocols for native web search."
    )
    p.add_argument(
        "--protocol",
        default="all",
        choices=["all"] + ALL_PROTOCOLS + [
            "openai", "anthropic", "openai-responses:web_search",
            "openai-responses:x_search", "openai-responses:deepseek_web_search",
            "anthropic-messages:web_search_20260318", "anthropic-messages:web_search_20260209",
            "anthropic-messages:web_search_20250305", "anthropic-messages:deepseek_web_search",
            "gemini:google_search",
        ],
        help="protocol (or legacy protocol:tool) target; all probes every search protocol",
    )
    p.add_argument("--base-url", default=None)
    p.add_argument("--ui", action="store_true", help="run the local app window (probe UI + reference)")
    p.add_argument("--port", type=int, default=0, help="port for --ui (default: random free port)")
    p.add_argument("--no-browser", action="store_true", help="with --ui: do not open a window")
    p.add_argument("--key-env", default=None)
    p.add_argument("--key-file", default=None)
    p.add_argument("--model", default=None, help="model for the selected protocol(s)")
    p.add_argument("--model-openai", default=None, help="OpenAI Responses")
    p.add_argument("--model-anthropic", default=None)
    p.add_argument("--model-gemini", default=None)
    p.add_argument("--model-deepseek", default=None)
    p.add_argument("--model-xai", default=None)
    p.add_argument("--openai-tool", default="web_search",
                   choices=["web_search", "deepseek_web_search"],
                   help="Responses tool declaration to try first")
    p.add_argument("--anthropic-tool", default="web_search_20260318",
                   choices=["web_search_20260318", "web_search_20250305",
                            "web_search_20260209", "deepseek_web_search"],
                   help="Anthropic Messages tool declaration to try first")
    p.add_argument("--list-models", action="store_true", help="print models and exit")
    p.add_argument("--strict-model", action="store_true",
                   help="do not fall back to another model when no native match exists")
    p.add_argument("--skip", default="", help="comma-separated protocols to skip")
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.ui:
        serve_ui(port=args.port, open_browser=not args.no_browser)
        return 0
    if not args.base_url:
        p.error("--base-url is required unless --ui is used")

    key = read_key(args)
    alias = {"openai": "openai-responses", "anthropic": "anthropic-messages"}
    protocol = alias.get(args.protocol, args.protocol)

    ids = list_models(args.base_url, key, min(args.timeout, 30.0))
    if args.list_models:
        print(json.dumps({"base_url": args.base_url, "key": mask(key),
                          "models": ids}, ensure_ascii=False, indent=2))
        return 0

    selections = PROBE_TARGETS if protocol == "all" else [args.protocol]
    targets = _expand_targets(selections)
    skipped = {x.strip() for x in args.skip.split(",") if x.strip()}
    targets = [t for t in targets if t["id"] not in skipped and t["protocol"] not in skipped]

    explicit = {
        "openai-responses": args.model_openai or args.model,
        "anthropic-messages": args.model_anthropic or args.model,
        "gemini": args.model_gemini or args.model,
    }
    opts = {"openai_tool": args.openai_tool, "anthropic_tool": args.anthropic_tool}

    results = []
    for target in targets:
        proto, tool = target["protocol"], target.get("tool")
        kind = UI_KIND_OF[proto]
        candidates = model_candidates(
            ids, kind, explicit.get(proto), allow_fallback=not args.strict_model
        )
        if not candidates:
            results.append({
                "protocol": proto, "tool": "", "protocol_name": PROTOCOLS[proto]["name"],
                "tool_label": "—", "url": "", "http": 0, "tool_calls": 0,
                "reported_requests": None, "sources": 0, "queries": [],
                "text": "", "no_model": True, "model": None, "model_pick": "none",
                "verdict": "no_model", "exit": 15, "tried": [],
                "error": f"no {kind} model found in /models",
            })
            results[-1]["magpie"] = magpie_for_row(proto, "", "no_model", "")
            continue
        # A specific :tool id (CLI) probes only that declaration; a bare
        # protocol probes TOOL_CANDIDATES in order until one PASSes.
        if tool:
            tool_list = [{"tool": tool, "name": "web_search" if tool.startswith("web_search") else "",
                          "kind": "standard" if not tool.startswith("deepseek") else "vendor",
                          "vendor": PROTOCOLS[proto]["name"]}]
        else:
            tool_list = TOOL_CANDIDATES[proto]
        tries = []
        attempts = []
        best_model = None
        for cand_mod in candidates[:2] if len(targets) > 1 else candidates[:1]:
            for cand in tool_list:
                res = run_one(proto, args.base_url, key, cand_mod, args.prompt,
                              args.timeout, opts, tool=cand["tool"])
                verdict, code = verdict_of(res)
                res.update({"model": cand_mod,
                            "model_pick": "explicit" if explicit.get(proto) else "auto",
                            "verdict": verdict, "exit": code,
                            "protocol_name": PROTOCOLS[proto]["name"],
                            "tool_label": cand["tool"], "tool_used": cand["tool"],
                            "tool_kind": cand["kind"], "tool_vendor": cand["vendor"]})
                tries.append({"cand": cand, "res": res, "verdict": verdict,
                              "exit": code, "index": len(tries), "elapsed_ms": 0,
                              "model_pick": res["model_pick"], "row": ""})
                attempts.append({"model": cand_mod, "verdict": verdict,
                                 "http": res["http"], "calls": res["tool_calls"],
                                 "results": res["sources"]})
                if best_model is None or code < best_model["exit"]:
                    best_model = res
                if verdict == "pass":
                    break
            if best_model and best_model["verdict"] == "pass":
                break
        best = _tool_row(proto, target, best_model["model"], tries)
        best["attempts"] = attempts
        best["model"] = best_model["model"]
        best["model_pick"] = best_model["model_pick"]
        results.append(best)

    if len(results) == 1:
        res = results[0]
        res["key"] = mask(key)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"protocol : {res.get('protocol_name', res['protocol'])}")
            print(f"tool     : {res.get('tool_label', '—')}")
            print(f"url      : {res['url']}")
            print(f"model    : {res.get('model')} ({res.get('model_pick')})")
            print(f"key      : {res['key']}")
            print(f"http     : {res['http']}")
            print(f"verdict  : {res['verdict'].upper()}")
            print(f"tool call: {res['tool_calls']}  (reported={res['reported_requests']})")
            print(f"sources  : {res['sources']}")
            for q in res["queries"][:5]:
                print(f"  query  : {q}")
            if res.get("result_error"):
                print(f"result err: {res['result_error']}")
            if res.get("error"):
                print(f"error    : {res['error']}")
            if res.get("text"):
                print(f"text     : {res['text']}")
        return res["exit"]

    if args.json:
        print(json.dumps({"base_url": args.base_url, "key": mask(key),
                          "models": ids, "results": results},
                         ensure_ascii=False, indent=2))
    else:
        print(f"endpoint : {args.base_url}")
        print(f"key      : {mask(key)}")
        print(f"models   : {len(ids)}")
        print()
        print(f"{'protocol':<24} {'tool':<26} {'model':<22} {'http':>4} {'verdict':<12} "
              f"{'calls':>5} {'results':>7}  note")
        print("-" * 116)
        for r in results:
            note = r.get("error") or ""
            if r.get("result_error"):
                note = f"{note} result={r['result_error']}".strip()
            note = short(note, 34)
            print(f"{r.get('protocol_name', r['protocol']):<24} "
                  f"{str(r.get('tool_label', '—'))[:26]:<26} "
                  f"{str(r.get('model'))[:22]:<22} "
                  f"{r['http']:>4} {r['verdict']:<12} {r['tool_calls']:>5} "
                  f"{r['sources']:>7}  {note}")
    return aggregate_code(results)


if __name__ == "__main__":
    sys.exit(main())
