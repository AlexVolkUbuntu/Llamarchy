"""
Dual-transport LLM client: native Ollama protocol OR OpenAI-compatible API.

One class, two wire protocols, selected per endpoint and per model/agent:

    transport="ollama"  -> POST {origin}/api/chat   (Ollama native)
    transport="openai"  -> POST {origin}/v1/chat/completions
                           (llama.cpp llama-server, vLLM, LM Studio, and
                           Ollama itself, which also serves /v1)
    transport="auto"    -> probe once: if {origin}/api/tags answers it is
                           an Ollama server -> native; otherwise -> openai.
                           This gives the best of both worlds with zero
                           configuration: real Ollama boxes use the native
                           protocol (per-request num_ctx, native tool-call
                           parsing, message `name` fields, /api/ps memory
                           usage), while llama.cpp / vLLM / LM Studio boxes
                           automatically use /v1.

Endpoint values (unchanged from the previous versions):
    - "local"              -> http://127.0.0.1:11434
    - "192.168.3.3:11434"  -> http://192.168.3.3:11434
    - full URL             -> used as-is ("/v1" appended for the openai
                              transport only when missing)

WHY A NATIVE TRANSPORT AGAIN?
The OpenAI-compatible layer is a lowest-common-denominator protocol. On
real Ollama servers the native /api/chat protocol is strictly better for
this app:
    * `options.num_ctx` is honored PER REQUEST (the /v1 protocol has no
      per-request context size — the main feature lost in the pure-/v1
      client);
    * tool calls are parsed server-side from the model's template and
      arrive as complete native objects (dict arguments) — no fragment
      reassembly, no argument-JSON edge cases;
    * message history keeps the native shape the app already builds
      (assistant tool_calls with dict arguments, tool responses with a
      `name` field — see agent.build_context);
    * images/audio accept base64 payloads directly (the client converts
      local file paths for you);
    * /api/ps (memory usage) and model unloading are first-class.
The OpenAI transport remains for non-Ollama engines, and for users who
want to drive an Ollama box through its /v1 shim (e.g. to compare
behaviour).

PUBLIC API (compatible with both previous client versions):
    OllamaClient(endpoint, request_timeout, max_retries, transport, ...)
        .chat(model, messages, tools, num_ctx, temperature, think)
        .chat_stream(model, messages, tools, num_ctx, temperature, think)
        .stop() / .stop_model(model) / .ensure_ready() / .close()
        .get_model_usage()   (Ollama servers only; {} elsewhere)
    ClientManager(...).get_client(endpoint, transport="auto")

Response and stream-chunk shapes are the Ollama-native ones everywhere
(dict AND attribute access both work on .chat() results):

    chat():        {"model", "message": {"role", "content", "thinking",
                   "tool_calls"?}, "done": True, "done_reason": ...}
    chat_stream(): yields {"content", "thinking", "tool_calls", "done"}
                   chunks; tool_calls are COMPLETE calls (dict arguments,
                   plus "index"/"id" when available) delivered ONCE, all
                   together in a single list, attached to the chunk that
                   ends generation; the final chunk has done=True.

TOOL-CALL DELIVERY CONTRACT (both transports, deliberately identical):
complete Ollama-shaped tool calls, each with an explicit "index" field,
delivered exactly once per call. Consumers may key by tc["index"] (new),
by position in the delivered list, append-merge, or take the final list.

Only dependency: `requests`.
"""

import base64
import json
import threading
import subprocess
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import requests

__all__ = ["OllamaClient", "ClientManager", "OpenAICompatClient"]

_DEFAULT_LOCAL_ORIGIN = "http://127.0.0.1:11434"

# Transports
TRANSPORT_OLLAMA = "ollama"   # native /api/chat
TRANSPORT_OPENAI = "openai"   # OpenAI-compatible /v1/chat/completions
TRANSPORT_AUTO = "auto"       # detect per endpoint

_VALID_TRANSPORTS = (TRANSPORT_OLLAMA, TRANSPORT_OPENAI, TRANSPORT_AUTO)


def _normalize_transport(transport: Optional[str]) -> str:
    t = (transport or TRANSPORT_AUTO).strip().lower()
    # Friendly aliases
    if t in ("native", "api", "ollama-native"):
        return TRANSPORT_OLLAMA
    if t in ("openai-compat", "compat", "v1", "standalone"):
        return TRANSPORT_OPENAI
    if t == TRANSPORT_AUTO:
        return TRANSPORT_AUTO
    return t if t in (TRANSPORT_OLLAMA, TRANSPORT_OPENAI) else TRANSPORT_AUTO


# ----------------------------------------------------------------------
# Attribute-friendly dict wrapper (dict AND attribute access, like the
# old ollama.ChatResponse pydantic objects)
# ----------------------------------------------------------------------
def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return value if isinstance(value, _AttrDict) else _AttrDict(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


class _AttrDict(dict):
    """dict subclass whose keys are also readable as attributes."""

    def __getattr__(self, name: str) -> Any:
        try:
            return _wrap(self[name])
        except KeyError as e:
            raise AttributeError(name) from e

    def __getitem__(self, key: Any) -> Any:
        return _wrap(super().__getitem__(key))


# ----------------------------------------------------------------------
# URL helpers
# ----------------------------------------------------------------------
def _base_url(endpoint: Optional[str]) -> str:
    """Normalize an endpoint value to an OpenAI-style base URL ending in /v1."""
    ep = (endpoint or "local").strip()
    if ep in ("local", ""):
        origin = _DEFAULT_LOCAL_ORIGIN
    elif ep.startswith(("http://", "https://")):
        origin = ep
    else:
        origin = f"http://{ep}"
    origin = origin.rstrip("/")
    if origin.endswith("/v1"):
        return origin
    return f"{origin}/v1"


def _origin_url(endpoint: Optional[str]) -> str:
    """Origin (scheme://host:port) without any /v1 suffix."""
    base = _base_url(endpoint)
    if base.endswith("/v1"):
        return base[: -len("/v1")]
    return base


# ----------------------------------------------------------------------
# Media (images / audio) helpers — agent.py attaches LOCAL FILE PATHS in
# the Ollama `images` field; each transport needs a different wire form.
# ----------------------------------------------------------------------
_B64_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\n\r")


def _looks_like_base64(s: str) -> bool:
    """Heuristic: long, mostly-whitespace-free pure-base64 charset."""
    s = (s or "").strip()
    return len(s) >= 64 and set(s) <= _B64_CHARS


def _file_to_base64(path: str) -> Optional[str]:
    """Read a local media file and return its base64 payload, or None."""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    except (OSError, ValueError):
        return None


def _encode_media_list(images: Optional[List[str]]) -> List[str]:
    """Convert an `images` field of file paths / base64 strings to a
    clean list of base64 payloads (native transport).

    Entries that already look like base64 pass through; local file paths
    are read and encoded; unreadable paths are dropped (with a log line)
    so one bad path cannot kill the whole request.
    """
    out: List[str] = []
    for entry in images or []:
        if not isinstance(entry, str) or not entry:
            continue
        if _looks_like_base64(entry):
            out.append(entry)
            continue
        payload = _file_to_base64(entry)
        if payload is not None:
            out.append(payload)
        else:
            print(f"ollama_client: could not read media file, dropping: {entry}")
    return out


def _b64_prefix_bytes(b64: str, n: int = 32) -> bytes:
    """Decode the first ~n base64 characters (re-padded) of a payload.

    Used for magic-byte sniffing without decoding multi-megabyte media.
    """
    prefix = (b64 or "")[:n]
    prefix += "=" * (-len(prefix) % 4)
    try:
        return base64.b64decode(prefix)
    except Exception:
        return b""


def _media_part(b64: str) -> Optional[Dict]:
    """Turn one base64 media payload into an OpenAI content part.

    The app rides images AND .wav audio through the same `images` field
    (Ollama detects audio by its RIFF/WAVE magic bytes). The OpenAI
    wire format needs them distinguished: audio becomes an `input_audio`
    part, images an `image_url` part with the CORRECT mime type sniffed
    from the payload (png / jpeg / gif / webp / bmp) — not a hardcoded
    guess, which strict engines (vLLM, LM Studio, Ollama's own /v1
    shim) reject or misroute.
    """
    head = _b64_prefix_bytes(b64)
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return {"type": "input_audio",
                "input_audio": {"data": b64, "format": "wav"}}
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        mime = "image/webp"
    elif head.startswith(b"\x89PNG"):
        mime = "image/png"
    elif head.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif head[:6] in (b"GIF87a", b"GIF89a"):
        mime = "image/gif"
    elif head.startswith(b"BM"):
        mime = "image/bmp"
    else:
        # Unknown magic: most engines sniff the real format from the
        # bytes themselves, so a generic image mime is the best bet.
        mime = "image/png"
    return {"type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _media_parts(images: Optional[List[str]]) -> List[Dict]:
    """Encode an app `images` field into OpenAI content parts."""
    parts: List[Dict] = []
    for b64 in _encode_media_list(images):
        part = _media_part(b64)
        if part is not None:
            parts.append(part)
    return parts


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


# ----------------------------------------------------------------------
# Tool-definition normalization
# ----------------------------------------------------------------------
def _normalize_tools(tools: Optional[List[Dict]]) -> List[Dict]:
    """Normalize tool definitions to the standard function-tool shape:

        {"type": "function", "function": {"name", "description",
                                          "parameters"}}

    This shape is used BOTH by the OpenAI protocol and (since tool
    support was added) by Ollama's native /api/chat. Bare
    {"name", "description", "parameters"} dicts are wrapped;
    `parameters` is defaulted because strict servers reject schemas
    without it.
    """
    out: List[Dict] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if "function" in tool and isinstance(tool["function"], dict):
            fn = dict(tool["function"])
        else:
            fn = {k: tool[k] for k in ("name", "description", "parameters") if k in tool}
        if not fn.get("name"):
            continue
        if "parameters" not in fn:
            fn["parameters"] = {"type": "object", "properties": {}}
        out.append({"type": tool.get("type", "function"), "function": fn})
    return out


def _args_to_dict(raw: Any) -> Dict[str, Any]:
    """Best-effort conversion of tool-call arguments to a dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except (ValueError, TypeError):
            print(f"ollama_client: tool arguments were not valid JSON: {raw[:200]!r}")
    return {}


def _complete_tool_call(name: Any, arguments: Any, index: int = 0,
                        call_id: Any = None) -> _AttrDict:
    """Build ONE complete tool call in the Ollama-native shape with an
    explicit "index" field (see the delivery contract in the module
    docstring)."""
    return _AttrDict({
        "index": index,
        "id": call_id or f"call_{index}",
        "type": "function",
        "function": {"name": name, "arguments": _args_to_dict(arguments)},
    })


def _translate_complete_tool_calls(openai_tool_calls: List[Dict]) -> List[_AttrDict]:
    """Convert complete OpenAI tool_calls (non-streaming /v1 response)
    to complete native-shaped calls with index fields."""
    out: List[_AttrDict] = []
    for i, tc in enumerate(openai_tool_calls or []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        out.append(_complete_tool_call(
            fn.get("name"), fn.get("arguments"), index=tc.get("index", i),
            call_id=tc.get("id")))
    return out


# ----------------------------------------------------------------------
# Message sanitizers — one per transport
# ----------------------------------------------------------------------
def _strip_internal_fields(msg: Dict) -> Dict:
    """Drop app-internal fields the engines must never see."""
    return {k: v for k, v in msg.items()
            if k not in ("sender", "thinking", "tool_name", "images",
                         "tool_call_id", "index")}


def _sanitize_messages_native(messages: List[Dict]) -> List[Dict]:
    """Prepare app history for Ollama's native /api/chat.

    agent.build_context already emits the native shape (assistant
    tool_calls with dict arguments, tool responses with `name`), so this
    is a light cleanup: internal fields dropped, content forced to str,
    tool-call arguments forced to dicts, `images` file paths converted
    to base64 payloads.
    """
    out: List[Dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            out.append({"role": "user", "content": str(msg)})
            continue
        wire = _strip_internal_fields(msg)
        content = wire.get("content")
        if not isinstance(content, str):
            content = "" if content is None else _dumps(content)
        wire["content"] = content
        if wire.get("role") == "assistant" and wire.get("tool_calls"):
            clean_calls = []
            for tc in wire["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not fn.get("name"):
                    continue
                clean_calls.append({
                    "function": {"name": fn["name"],
                                 "arguments": _args_to_dict(fn.get("arguments"))},
                })
            if clean_calls:
                wire["tool_calls"] = clean_calls
            else:
                wire.pop("tool_calls", None)
        if msg.get("images"):
            encoded = _encode_media_list(msg["images"])
            if encoded:
                wire["images"] = encoded
        out.append(wire)
    return out


def _sanitize_messages_openai(messages: List[Dict]) -> List[Dict]:
    """Prepare app history for the OpenAI /v1 chat-completions protocol.

    - assistant `tool_calls[].function.arguments`: dict -> JSON string
    - missing tool_call ids are synthesized and attached to the tool
      responses that follow (the OpenAI protocol links a tool result to
      its call via `tool_call_id`; Ollama links them by position/name)
    - `thinking` / `sender` fields are dropped
    - `images` (file paths or base64) become OpenAI multimodal content
      parts on user messages: `image_url` data-URL parts with the mime
      type sniffed from the payload, or `input_audio` parts for .wav
      (the app rides audio through the same field; the OpenAI protocol
      has no audio variant of image_url)
    - media on a `tool` result cannot ride the tool message itself
      (the protocol allows only text there), so it is re-attached as a
      follow-up USER message holding the parts — renders on every
      OpenAI-compatible engine
    - tool-role content that is not a string is JSON-encoded
    """
    out: List[Dict] = []
    pending_call_ids: List[str] = []
    call_counter = 0

    for msg in messages or []:
        if not isinstance(msg, dict):
            out.append({"role": "user", "content": str(msg)})
            continue
        role = msg.get("role")
        base = _strip_internal_fields(msg)

        if role == "assistant":
            content = base.get("content")
            wire: Dict[str, Any] = {
                "role": "assistant",
                "content": content if isinstance(content, str) else "",
            }
            tool_calls = base.get("tool_calls")
            if tool_calls:
                wire_calls = []
                pending_call_ids = []
                for tc in tool_calls:
                    fn = (tc or {}).get("function") or {}
                    args = fn.get("arguments")
                    if isinstance(args, (dict, list)):
                        args = _dumps(args)
                    elif not isinstance(args, str) or not args:
                        args = "{}"
                    call_id = (tc or {}).get("id") or f"call_{call_counter}"
                    call_counter += 1
                    pending_call_ids.append(call_id)
                    wire_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {"name": fn.get("name"), "arguments": args},
                    })
                wire["tool_calls"] = wire_calls
            else:
                pending_call_ids = []
            out.append(wire)

        elif role == "tool":
            content = base.get("content")
            if not isinstance(content, str):
                content = _dumps(content if content is not None else "")
            tool_msg: Dict[str, Any] = {"role": "tool", "content": content}
            if msg.get("tool_call_id"):
                tool_msg["tool_call_id"] = msg["tool_call_id"]
            elif pending_call_ids:
                tool_msg["tool_call_id"] = pending_call_ids.pop(0)
            else:
                tool_msg["tool_call_id"] = f"call_{call_counter}"
                call_counter += 1
            out.append(tool_msg)
            # Media attached to a tool result (a tool returning an image
            # path, or agent.py re-attaching referenced media to the
            # last user/TOOL message mid tool-loop): the OpenAI protocol
            # has NO way to carry media on a `tool` role message. The
            # cross-engine-safe representation is a FOLLOW-UP user
            # message holding the content parts — every OpenAI-compatible
            # server (llama.cpp, vLLM, LM Studio, Ollama's /v1 shim)
            # renders user-message image parts.
            if msg.get("images"):
                parts = _media_parts(msg["images"])
                if parts:
                    tool_name = msg.get("name") or "tool"
                    out.append({
                        "role": "user",
                        "content": [
                            {"type": "text",
                             "text": f"[Media output from tool '{tool_name}']"},
                            *parts,
                        ],
                    })
                    print(f"ollama_client: openai transport: attached "
                          f"{len(parts)} media part(s) from tool "
                          f"'{tool_name}' as a follow-up user message")

        else:  # system / user
            content = base.get("content")
            if not isinstance(content, str):
                content = "" if content is None else _dumps(content)
            wire = {"role": role or "user", "content": content}
            if msg.get("images"):
                parts = _media_parts(msg["images"])
                if parts:
                    wire["content"] = [
                        {"type": "text", "text": content},
                        *parts,
                    ]
                    print(f"ollama_client: openai transport: attached "
                          f"{len(parts)} media part(s) to {role} message")
            out.append(wire)

    return out


# ----------------------------------------------------------------------
# <think> tag splitter (identical logic to the previous client version)
# ----------------------------------------------------------------------
class _ThinkSplitter:
    """Streams a token sequence through a leading `<think>...</think>`
    block extractor, mirroring llama.cpp's leading-block reasoning rules.

    Handled cases:
      - explicit `<think>` ... `</think>` (qwen3-style), including tags
        split across chunk boundaries (a trailing `<th` is held back
        until it resolves)
      - R1-style reasoning with NO opening tag: leading text is buffered
        (up to `leading_limit` chars) until a stray `</think>` closes it;
        everything before the close is routed to `thinking`
      - models that never emit tags: once the buffer exceeds
        `leading_limit` (or `flush()` is called) it is released as
        content and the splitter becomes a passthrough
      - only the LEADING block is extracted; `</think>` appearing after
        real content has been emitted is left as literal text

    `disable()` switches to passthrough immediately (used when the
    server already provides a native reasoning field).
    """

    OPEN = "<think>"
    CLOSE = "</think>"
    _HOLD = len(CLOSE) - 1  # max chars that might be a partial tag

    def __init__(self, leading_limit: int = 32768):
        self._leading_limit = max(int(leading_limit), 1)
        self._buf = ""
        self._mode = "leading"  # leading | think | passthrough

    def _holdback(self, buf: str, tags: List[str]) -> Tuple[str, str]:
        """Split buf into (safe_to_emit, tail_that_may_be_a_partial_tag)."""
        for h in range(min(self._HOLD, len(buf)), 0, -1):
            tail = buf[-h:]
            if any(t.startswith(tail) for t in tags):
                return buf[:-h], tail
        return buf, ""

    def disable(self) -> Tuple[str, str]:
        """Passthrough mode; releases the buffered text appropriately."""
        if self._mode == "think":
            thinking, self._buf, self._mode = self._buf, "", "passthrough"
            return "", thinking
        content, self._buf, self._mode = self._buf, "", "passthrough"
        return content, ""

    def feed(self, text: str) -> Tuple[str, str]:
        """Consume a chunk; return (content_delta, thinking_delta)."""
        if self._mode == "passthrough" or not text:
            return text, ""
        self._buf += text
        content_out: List[str] = []
        thinking_out: List[str] = []

        while True:
            if self._mode == "passthrough":
                content_out.append(self._buf)
                self._buf = ""
                break
            if self._mode == "leading":
                open_i = self._buf.find(self.OPEN)
                close_i = self._buf.find(self.CLOSE)
                if open_i != -1 and (close_i == -1 or open_i < close_i):
                    content_out.append(self._buf[:open_i])
                    self._buf = self._buf[open_i + len(self.OPEN):]
                    self._mode = "think"
                    continue
                if close_i != -1:  # R1-style: leading reasoning closed by stray tag
                    thinking_out.append(self._buf[:close_i])
                    self._buf = self._buf[close_i + len(self.CLOSE):]
                    self._mode = "passthrough"
                    continue
                if len(self._buf) > self._leading_limit:  # not a thinking model
                    content_out.append(self._buf)
                    self._buf = ""
                    self._mode = "passthrough"
                    break
                break  # keep buffering (decision pending)
            if self._mode == "think":
                close_i = self._buf.find(self.CLOSE)
                if close_i != -1:
                    thinking_out.append(self._buf[:close_i])
                    self._buf = self._buf[close_i + len(self.CLOSE):]
                    self._mode = "passthrough"
                    continue
                safe, hold = self._holdback(self._buf, [self.CLOSE])
                thinking_out.append(safe)
                self._buf = hold
                break

        return "".join(content_out), "".join(thinking_out)

    def flush(self) -> Tuple[str, str]:
        """End of stream: release whatever is still buffered."""
        buf, self._buf = self._buf, ""
        was_think = self._mode == "think"
        self._mode = "passthrough"
        if was_think:
            return "", buf  # unterminated <think>: treat the rest as reasoning
        return buf, ""


# ----------------------------------------------------------------------
# Streaming tool-call accumulators — one per transport, same output
# ----------------------------------------------------------------------
class _OpenAIToolCallAccumulator:
    """Accumulates OpenAI-style streaming tool-call fragments
    (delta.tool_calls: {"index", "id", "function": {"name",
    "arguments": "<json fragment>"}}) into complete calls.

    Fragments are keyed by `index` when present (OpenAI/llama.cpp/vLLM),
    otherwise by `id`, otherwise heuristically (an arguments-only
    fragment continues the most recent call; a fragment carrying a name
    starts a new one). All accumulated calls are delivered ONCE,
    together, when generation finishes (see the delivery contract).
    """

    def __init__(self):
        self._calls: Dict[Any, Dict[str, Any]] = {}  # key -> {id, name, args}
        self._order: List[Any] = []
        self._auto = 0  # counter for synthesized keys

    def feed(self, fragments: List[Dict]) -> None:
        for frag in fragments or []:
            if not isinstance(frag, dict):
                continue
            key = frag.get("index")
            if key is None:
                key = frag.get("id")
            fn = frag.get("function") or {}
            if key is None:
                if self._order and not fn.get("name"):
                    key = self._order[-1]  # args-only fragment: continue
                else:
                    key = f"auto_{self._auto}"
                    self._auto += 1
            if key not in self._calls:
                self._calls[key] = {"id": None, "name": "", "args": ""}
                self._order.append(key)
            call = self._calls[key]
            if frag.get("id"):
                call["id"] = frag["id"]
            name = fn.get("name")
            if name:
                call["name"] = (call["name"] or "") + name
            args = fn.get("arguments")
            if isinstance(args, str):
                call["args"] += args

    def pop_all(self) -> List[_AttrDict]:
        """Return (and clear) every accumulated call, oldest first, as
        complete native-shaped calls with index fields."""
        out = []
        for i, key in enumerate(list(self._order)):
            call = self._calls.pop(key)
            out.append(_complete_tool_call(call["name"], call["args"],
                                           index=i, call_id=call["id"]))
        self._order.clear()
        return out


class _NativeToolCallTracker:
    """Tracks tool calls from Ollama's native /api/chat STREAMING chunks.

    Current Ollama servers emit each finished tool call as a complete
    message.tool_calls entry (full dict arguments); older/experimental
    builds streamed argument fragments. Rules that handle both:

      - a fragment CARRYING a function name starts a NEW call — even if
        the same tool was already called (calling a tool twice in one
        turn is legal and must produce two calls, not a merged one);
      - a fragment WITHOUT a name merges into the most recent call
        (dict arguments update-merge; string arguments append);
      - the i-th entry of a chunk that carries multiple complete calls
        (some builds emit the whole batch at once) starts new calls too.
    """

    def __init__(self):
        self._calls: List[Dict[str, Any]] = []

    def feed(self, tool_calls: Optional[List[Dict]]) -> None:
        for frag in tool_calls or []:
            if not isinstance(frag, dict):
                continue
            fn = frag.get("function") or {}
            name = fn.get("name") or ""
            args = fn.get("arguments")
            if name:
                self._calls.append({"name": name, "args": args})
            elif self._calls:
                last = self._calls[-1]
                if isinstance(args, dict):
                    merged = last["args"] if isinstance(last["args"], dict) else {}
                    merged = dict(merged)
                    merged.update(args)
                    last["args"] = merged
                elif isinstance(args, str):
                    prev = last["args"] if isinstance(last["args"], str) else ""
                    last["args"] = prev + args
            else:
                # Nameless fragment with no prior call — nothing to merge
                # into; drop it rather than invent a nameless call.
                continue

    def pop_all(self) -> List[_AttrDict]:
        out = [_complete_tool_call(c["name"], c["args"], index=i)
               for i, c in enumerate(self._calls)]
        self._calls.clear()
        return out


class OllamaClient:
    """
    Synchronous, thread-safe LLM client bound to one endpoint, speaking
    either Ollama's native /api/chat protocol or the OpenAI-compatible
    /v1 protocol (see the module docstring for the full story).

    transport:
        "auto" (default) – probe the endpoint once; Ollama servers use
        the native protocol, everything else uses /v1.
        "ollama"         – force native /api/chat (per-request num_ctx,
                           native tool calls, message names).
        "openai"         – force /v1/chat/completions.

    Behaviour notes:

    THINKING / REASONING. `think=True` (the default) routes reasoning to
    the `thinking` channel and keeps it out of `content`:
      - native transport: the server's `message.thinking` field is used
        when present; otherwise `<think>...</think>` tags are extracted
        client-side (including tags split across chunks and R1-style
        reasoning with no opening tag);
      - openai transport: the server's `reasoning_content`/`reasoning`
        delta fields are used when present, otherwise client-side tag
        extraction as above.
    `think=False` disables tag extraction (content passes through
    verbatim). The native `think` REQUEST field is not sent
    automatically (Ollama errors with think=true on models that don't
    support thinking); set `native_think=True/False` to send it
    explicitly, or leave None to omit it.

    num_ctx. Sent per-request on the native transport
    (options.num_ctx). ACCEPTED BUT NOT SENT on the openai transport —
    the /v1 protocol has no per-request context size; set it server-side
    instead (llama.cpp --ctx-size, vLLM --max-model-len, Ollama
    OLLAMA_CONTEXT_LENGTH or a Modelfile PARAMETER).

    TOOL CALLS. Both transports deliver COMPLETE native-shaped tool
    calls (dict arguments, explicit "index" field) ONCE, together in a
    single list, attached to the chunk that ends generation. No
    fragment reassembly is ever left to the consumer, and no call is
    delivered twice.

    MESSAGE HISTORY. Pass history in the app's native shape
    (dict tool arguments, tool responses with `name`, `images` as local
    file paths); each transport sanitizes it to its own wire format.
    """

    def __init__(self, endpoint: str = "local",
                 request_timeout: int = 120,
                 max_retries: int = 3,
                 transport: str = TRANSPORT_AUTO,
                 api_key: Optional[str] = None,
                 extra_body: Optional[Dict[str, Any]] = None,
                 verify_ssl: bool = True,
                 trust_env: bool = False,
                 leading_reasoning_limit: int = 32768,
                 native_think: Optional[bool] = None):
        """
        `transport`   – "auto" | "ollama" | "openai" (aliases like
                        "native"/"v1"/"standalone" are accepted).
        `api_key`     – sent as `Authorization: Bearer ...` when set
                        (llama.cpp --api-key, vLLM --api-key, ...).
        `extra_body`  – extra top-level fields merged into every request
                        payload (engine-specific knobs, e.g. keep_alive,
                        top_k). Applied AFTER the standard fields, so a
                        key like "options" REPLACES the built-in options
                        dict — use with care.
        `verify_ssl`  – False for self-signed https endpoints.
        `trust_env`   – False (default) ignores HTTP(S)_PROXY/ALL_PROXY
                        env vars: local-engine traffic is LAN/local.
        `native_think` – None (default): the native `think` request
                        field is NOT sent. True/False: sent literally
                        (Ollama 0.9+ thinking control).
        """
        self.endpoint = endpoint if endpoint else "local"
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.transport = _normalize_transport(transport)
        self.api_key = api_key
        self.extra_body = dict(extra_body) if extra_body else {}
        self.verify_ssl = verify_ssl
        self.trust_env = trust_env
        self.leading_reasoning_limit = leading_reasoning_limit
        self.native_think = native_think
        self._client: Optional[requests.Session] = None
        self._stop_flag = threading.Event()
        self._last_success = time.time()
        self._consecutive_failures = 0
        self._detected_transport: Optional[str] = None
        self._detect_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Transport resolution
    # ------------------------------------------------------------------
    def _resolve_transport(self) -> str:
        """Return the effective transport, probing once for "auto"."""
        if self.transport != TRANSPORT_AUTO:
            return self.transport
        if self._detected_transport is None:
            with self._detect_lock:
                if self._detected_transport is None:
                    self._detected_transport = self._probe_transport()
        return self._detected_transport

    def _probe_transport(self) -> str:
        """Detect which protocol the endpoint speaks.

        Ollama servers uniquely expose GET /api/tags (the model list
        used by the app's LAN scanner); every OpenAI-compatible server
        exposes GET /v1/models. Ollama exposes both — native wins there
        because of per-request num_ctx and native tool calls.
        """
        origin = self._get_host().rstrip("/")
        session = self._get_client()
        try:
            response = session.get(f"{origin}/api/tags",
                                   timeout=min(float(self.request_timeout), 5.0))
            if response.status_code == 200:
                return TRANSPORT_OLLAMA
        except Exception:
            pass
        try:
            response = session.get(f"{self._get_base_url().rstrip('/')}/models",
                                   timeout=min(float(self.request_timeout), 5.0))
            if response.status_code == 200:
                return TRANSPORT_OPENAI
        except Exception:
            pass
        # Endpoint unreachable / nothing recognisable: fall back to the
        # OpenAI transport so subsequent errors reference /v1.
        print(f"ollama_client: could not detect protocol at {self.endpoint}; "
              f"defaulting to OpenAI-compatible /v1")
        return TRANSPORT_OPENAI

    # ------------------------------------------------------------------
    # Endpoint / session helpers
    # ------------------------------------------------------------------
    def _get_host(self) -> str:
        """Origin URL (scheme://host:port, no /v1) of this endpoint."""
        return _origin_url(self.endpoint)

    def _get_base_url(self) -> str:
        """OpenAI-style base URL (ends with /v1) of this endpoint."""
        return _base_url(self.endpoint)

    def _get_client(self) -> requests.Session:
        if self._client is None:
            session = requests.Session()
            # Local/LAN engine traffic must not be diverted by
            # HTTP(S)_PROXY / ALL_PROXY environment variables.
            session.trust_env = self.trust_env
            session.verify = self.verify_ssl
            if self.api_key:
                session.headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = session
        return self._client

    def _close_client(self):
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        self._client = None

    def _post_json(self, url: str, payload: Dict[str, Any]) -> requests.Response:
        client = self._get_client()
        response = client.post(url, json=payload,
                               timeout=self.request_timeout,
                               stream=bool(payload.get("stream")))
        if response.status_code >= 400:
            snippet = (response.text or "")[:300]
            response.close()
            raise RuntimeError(f"HTTP {response.status_code} from {url}: {snippet}")
        return response

    # ------------------------------------------------------------------
    # Model unload / stop
    # ------------------------------------------------------------------
    def _safe_stop_model(self, model: str):
        """Best-effort model unload. Only Ollama has an unload API; on
        other engines this is a harmless no-op (the request 404s)."""
        try:
            if self.endpoint == "local" or not self.endpoint:
                subprocess.Popen(['ollama', 'stop', model],
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
            else:
                origin = self._get_host()
                session = requests.Session()
                session.trust_env = self.trust_env
                session.delete(f"{origin.rstrip('/')}/api/generate",
                               json={"model": model}, timeout=5)
        except Exception as e:
            print(f"Model stop warning for {model} on {self.endpoint}: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def stop(self):
        """Signal the current stream to stop at the next chunk."""
        self._stop_flag.set()

    def stop_model(self, model: str):
        """Unload a specific model from this endpoint (Ollama only)."""
        self._safe_stop_model(model)

    def ensure_ready(self, model: str = None) -> bool:
        """Check that the endpoint is reachable on its effective
        transport (/api/tags for native, /v1/models for openai). For
        transport="auto" this also triggers (and caches) the probe."""
        try:
            transport = self._resolve_transport()
            if transport == TRANSPORT_OLLAMA:
                url = f"{self._get_host().rstrip('/')}/api/tags"
            else:
                url = f"{self._get_base_url().rstrip('/')}/models"
            response = self._get_client().get(
                url, timeout=min(float(self.request_timeout), 5.0))
            ok = response.status_code == 200
            if not ok:
                print(f"Engine at {self.endpoint} answered "
                      f"HTTP {response.status_code} on {url} "
                      f"({transport} transport)")
            return ok
        except Exception as e:
            print(f"Engine at {self.endpoint} not reachable: {e}")
            self._close_client()
            return False

    def get_transport(self) -> str:
        """Effective transport after auto-detection ("ollama"/"openai")."""
        return self._resolve_transport()

    # ------------------------------------------------------------------
    # Non-streaming chat
    # ------------------------------------------------------------------
    def chat(self, model: str, messages: List[Dict],
             tools: Optional[List[Dict]] = None,
             num_ctx: int = 32000,
             temperature: float = 0.5,
             think: bool = True) -> Optional[_AttrDict]:
        """
        Non-streaming chat call. Returns an Ollama-native-shaped
        response (dict AND attribute access both work), or None after
        exhausting retries. See the class docstring for thinking /
        num_ctx / tool-call semantics.
        """
        return self._chat_with_retry(model, messages, tools, num_ctx,
                                     temperature, think)

    def _chat_with_retry(self, model: str, messages: List[Dict],
                         tools: Optional[List[Dict]], num_ctx: int,
                         temperature: float, think: bool) -> Optional[_AttrDict]:
        for attempt in range(self.max_retries):
            try:
                result = self._execute_chat(model, messages, tools,
                                            num_ctx, temperature, think)
                if result is not None:
                    self._last_success = time.time()
                    self._consecutive_failures = 0
                    return result
            except Exception as e:
                self._consecutive_failures += 1
                print(f"Attempt {attempt + 1} failed for {model} on "
                      f"{self.endpoint}: {e}")
                self._close_client()
                self._safe_stop_model(model)
                if attempt < self.max_retries - 1:
                    wait_time = min(2 ** attempt, 10)
                    print(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
        print(f"All retries exhausted for {model} on {self.endpoint}")
        return None

    def _execute_chat(self, model: str, messages: List[Dict],
                      tools: Optional[List[Dict]], num_ctx: int,
                      temperature: float, think: bool) -> Optional[_AttrDict]:
        if self._resolve_transport() == TRANSPORT_OLLAMA:
            return self._chat_native(model, messages, tools, num_ctx,
                                     temperature, think)
        return self._chat_openai(model, messages, tools, num_ctx,
                                 temperature, think)

    # ---- native /api/chat, non-streaming --------------------------------
    def _native_payload(self, model: str, messages: List[Dict],
                        tools: Optional[List[Dict]], num_ctx: int,
                        temperature: float, stream: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": _sanitize_messages_native(messages),
            "stream": stream,
            "options": {"temperature": temperature},
        }
        if num_ctx and int(num_ctx) > 0:
            payload["options"]["num_ctx"] = int(num_ctx)
        if tools:
            payload["tools"] = _normalize_tools(tools)
        if self.native_think is not None:
            payload["think"] = bool(self.native_think)
        payload.update(self.extra_body)
        return payload

    def _chat_native(self, model: str, messages: List[Dict],
                     tools: Optional[List[Dict]], num_ctx: int,
                     temperature: float, think: bool) -> Optional[_AttrDict]:
        url = f"{self._get_host().rstrip('/')}/api/chat"
        payload = self._native_payload(model, messages, tools, num_ctx,
                                       temperature, stream=False)
        response = self._post_json(url, payload)
        try:
            data = response.json()
        except ValueError as e:
            raise RuntimeError(f"Non-JSON response from {self.endpoint}: "
                               f"{response.text[:300]}") from e
        finally:
            response.close()

        message = data.get("message") or {}
        raw_content = message.get("content") or ""
        thinking = message.get("thinking") or ""
        if think:
            splitter = _ThinkSplitter(self.leading_reasoning_limit)
            content, t1 = splitter.feed(raw_content)
            c2, t2 = splitter.flush()
            content += c2
            thinking = (thinking + t1 + t2).replace("<think>", "").replace("</think>", "")
        else:
            content = raw_content

        result_message: Dict[str, Any] = {
            "role": "assistant",
            "content": content,
            "thinking": thinking,
        }
        tcs = message.get("tool_calls")
        if tcs:
            result_message["tool_calls"] = [
                _complete_tool_call((tc.get("function") or {}).get("name"),
                                    (tc.get("function") or {}).get("arguments"),
                                    index=i)
                for i, tc in enumerate(tcs)
                if isinstance(tc, dict) and (tc.get("function") or {}).get("name")
            ]

        return _AttrDict({
            "model": data.get("model", model),
            "created_at": str(data.get("created_at", "")),
            "message": result_message,
            "done": True,
            "done_reason": data.get("done_reason") or "stop",
        })

    # ---- OpenAI /v1, non-streaming ---------------------------------------
    def _openai_payload(self, model: str, messages: List[Dict],
                        tools: Optional[List[Dict]], temperature: float,
                        stream: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra_body)
        payload.update({
            "model": model,
            "messages": _sanitize_messages_openai(messages),
            "temperature": temperature,
            "stream": stream,
        })
        if tools:
            payload["tools"] = _normalize_tools(tools)
        return payload

    def _chat_openai(self, model: str, messages: List[Dict],
                     tools: Optional[List[Dict]], num_ctx: int,
                     temperature: float, think: bool) -> Optional[_AttrDict]:
        url = f"{self._get_base_url().rstrip('/')}/chat/completions"
        payload = self._openai_payload(model, messages, tools, temperature,
                                       stream=False)
        response = self._post_json(url, payload)
        try:
            data = response.json()
        except ValueError as e:
            raise RuntimeError(f"Non-JSON response from {self.endpoint}: "
                               f"{response.text[:300]}") from e
        finally:
            response.close()

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        raw_content = message.get("content") or ""
        thinking = message.get("reasoning_content") or message.get("reasoning") or ""
        if think:
            splitter = _ThinkSplitter(self.leading_reasoning_limit)
            content, t1 = splitter.feed(raw_content)
            c2, t2 = splitter.flush()
            content += c2
            thinking = (thinking + t1 + t2).replace("<think>", "").replace("</think>", "")
        else:
            content = raw_content

        finish_reason = choice.get("finish_reason") or "stop"
        result_message: Dict[str, Any] = {
            "role": "assistant",
            "content": content,
            "thinking": thinking,
        }
        if message.get("tool_calls"):
            result_message["tool_calls"] = _translate_complete_tool_calls(
                message["tool_calls"])

        return _AttrDict({
            "model": data.get("model", model),
            "created_at": str(data.get("created", "")),
            "message": result_message,
            "done": True,
            "done_reason": "length" if finish_reason == "length" else "stop",
        })

    # ------------------------------------------------------------------
    # Streaming chat (dispatch + both transports)
    # ------------------------------------------------------------------
    def chat_stream(self, model: str, messages: List[Dict],
                    tools: Optional[List[Dict]] = None,
                    num_ctx: int = 32000,
                    temperature: float = 0.5,
                    think: bool = True) -> Generator[Dict[str, Any], None, None]:
        """
        Synchronous streaming generator. Yields dicts with the same keys
        on both transports: content, thinking, tool_calls, done.

        - `thinking` carries native reasoning fields (message.thinking /
          reasoning_content) or client-side <think> extraction.
        - `tool_calls`: complete calls (dict arguments + "index") are
          delivered ONCE, all together in a single list, attached to the
          chunk that ends generation; None on every other chunk.
        - The final chunk has done=True. After stop() no done chunk is
          emitted.
        """
        self._stop_flag.clear()
        if self._resolve_transport() == TRANSPORT_OLLAMA:
            yield from self._stream_native(model, messages, tools,
                                           num_ctx, temperature, think)
        else:
            yield from self._stream_openai(model, messages, tools,
                                           num_ctx, temperature, think)

    # ---- native /api/chat, streaming (NDJSON lines) ----------------------
    def _stream_native(self, model: str, messages: List[Dict],
                       tools: Optional[List[Dict]], num_ctx: int,
                       temperature: float, think: bool):
        url = f"{self._get_host().rstrip('/')}/api/chat"
        payload = self._native_payload(model, messages, tools, num_ctx,
                                       temperature, stream=True)
        splitter = _ThinkSplitter(self.leading_reasoning_limit) if think else None
        tracker = _NativeToolCallTracker()

        try:
            response = self._post_json(url, payload)
            with response:
                for raw_line in response.iter_lines():
                    if self._stop_flag.is_set():
                        break
                    if not raw_line:
                        continue
                    line = (raw_line.decode("utf-8", errors="replace")
                            if isinstance(raw_line, bytes) else str(raw_line)).strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        print(f"Skipping unparseable stream line: {line[:120]!r}")
                        continue

                    message = event.get("message") or {}
                    content = message.get("content") or ""
                    thinking = message.get("thinking") or ""

                    if thinking and splitter is not None:
                        # Server does native thinking extraction; stop
                        # client-side tag parsing and release any
                        # buffered leading text as content.
                        c_rel, t_rel = splitter.disable()
                        content = (c_rel or "") + content
                        thinking = thinking + (t_rel or "")
                        splitter = None
                    elif content and splitter is not None:
                        content, tag_thinking = splitter.feed(content)
                        thinking = thinking + tag_thinking

                    if message.get("tool_calls"):
                        tracker.feed(message["tool_calls"])

                    if event.get("done"):
                        break

                    yield {
                        'content': content,
                        'thinking': thinking,
                        'tool_calls': None,
                        'done': False,
                    }

            # Final done chunk (unless the caller asked to stop).
            if not self._stop_flag.is_set():
                content = thinking = ""
                if splitter is not None:
                    content, thinking = splitter.flush()
                final_calls = tracker.pop_all()
                yield {
                    'content': content,
                    'thinking': thinking,
                    'tool_calls': final_calls if final_calls else None,
                    'done': True,
                }
        except Exception as e:
            print(f"Streaming error for {model} on {self.endpoint}: {e}")
            raise

    # ---- OpenAI /v1, streaming (SSE) --------------------------------------
    def _stream_openai(self, model: str, messages: List[Dict],
                       tools: Optional[List[Dict]], num_ctx: int,
                       temperature: float, think: bool):
        url = f"{self._get_base_url().rstrip('/')}/chat/completions"
        payload = self._openai_payload(model, messages, tools, temperature,
                                       stream=True)
        splitter = _ThinkSplitter(self.leading_reasoning_limit) if think else None
        tool_acc = _OpenAIToolCallAccumulator()

        try:
            response = self._post_json(url, payload)
            with response:
                for raw_line in response.iter_lines():
                    if self._stop_flag.is_set():
                        break
                    if not raw_line:
                        continue
                    line = (raw_line.decode("utf-8", errors="replace")
                            if isinstance(raw_line, bytes) else str(raw_line)).strip()
                    if not line or line.startswith(":"):
                        continue  # SSE comment / keepalive
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except ValueError:
                        print(f"Skipping unparseable stream line: {data[:120]!r}")
                        continue

                    choice = (event.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""

                    if thinking and splitter is not None:
                        c_rel, t_rel = splitter.disable()
                        content = (c_rel or "") + content
                        thinking = thinking + (t_rel or "")
                        splitter = None
                    elif content and splitter is not None:
                        content, tag_thinking = splitter.feed(content)
                        thinking = thinking + tag_thinking

                    fragments = delta.get("tool_calls")
                    if fragments:
                        tool_acc.feed(fragments)

                    if choice.get("finish_reason"):
                        # Generation finished: flush buffered text and
                        # deliver ALL complete tool calls in one list.
                        if splitter is not None:
                            c_flush, t_flush = splitter.flush()
                            content += c_flush
                            thinking += t_flush
                            splitter = None
                        final_calls = tool_acc.pop_all()
                        yield {
                            'content': content,
                            'thinking': thinking,
                            'tool_calls': final_calls if final_calls else None,
                            'done': False,
                        }
                        break

                    yield {
                        'content': content,
                        'thinking': thinking,
                        'tool_calls': None,
                        'done': False,
                    }

            if not self._stop_flag.is_set():
                content = thinking = ""
                if splitter is not None:
                    content, thinking = splitter.flush()
                final_calls = tool_acc.pop_all()
                yield {
                    'content': content,
                    'thinking': thinking,
                    'tool_calls': final_calls if final_calls else None,
                    'done': True,
                }
        except Exception as e:
            print(f"Streaming error for {model} on {self.endpoint}: {e}")
            raise

    # ------------------------------------------------------------------
    # Engine introspection (Ollama-only extras, endpoint-level)
    # ------------------------------------------------------------------
    def get_model_usage(self) -> Dict[str, dict]:
        """Return loaded-model memory usage for this endpoint, if the
        engine exposes Ollama's /api/ps control endpoint:
            {model_name: {"size": total_bytes, "size_vram": vram_bytes}}

        There is no OpenAI-standard equivalent, so on other engines
        (llama.cpp, vLLM, LM Studio, ...) this returns {} instead of
        raising — callers should treat an empty dict as "unknown".
        """
        origin = (self._get_host() or _DEFAULT_LOCAL_ORIGIN).rstrip("/")
        session = requests.Session()
        # /api/ps is a direct LAN/local control-plane request. Do not let
        # HTTP(S)_PROXY / ALL_PROXY environment variables divert it.
        session.trust_env = self.trust_env
        try:
            response = session.get(f"{origin}/api/ps",
                                   timeout=min(float(self.request_timeout), 5.0))
            if response.status_code != 200:
                return {}  # engine has no Ollama-compatible control API
            payload = response.json()
        except Exception:
            return {}

        usage = {}
        for model_info in payload.get("models", []) or []:
            if not isinstance(model_info, dict):
                continue
            name = str(model_info.get("name") or model_info.get("model") or "").strip()
            if not name:
                continue
            try:
                usage[name] = {
                    "size": int(model_info.get("size", 0) or 0),
                    "size_vram": int(model_info.get("size_vram", 0) or 0),
                }
            except (TypeError, ValueError):
                continue
        return usage

    def health_check(self, model: str = "qwen3.5:9b") -> bool:
        return False  # Placeholder (unchanged from the original client)

    def close(self):
        self._close_client()


# Alias kept from the pure-/v1 version: new code may use the accurate
# name, existing imports of OllamaClient keep working.
OpenAICompatClient = OllamaClient


class ClientManager:
    """
    Manages one OllamaClient per (endpoint, transport). Multiple
    BackendThreads (one per endpoint) obtain their default client via
    get_client(endpoint); per-agent transport overrides obtain a
    separate client for the same endpoint via
    get_client(endpoint, agent.transport).

    Thread-safe: clients are created under a lock and reused for every
    subsequent request with the same key. Stop / shutdown operations are
    also routed through here.
    """

    def __init__(self, request_timeout: int = 180, max_retries: int = 2,
                 api_key: Optional[str] = None,
                 extra_body: Optional[Dict[str, Any]] = None,
                 verify_ssl: bool = True,
                 trust_env: bool = False,
                 leading_reasoning_limit: int = 32768,
                 native_think: Optional[bool] = None):
        self._clients: Dict[Tuple[str, str], OllamaClient] = {}
        self._lock = threading.Lock()
        self._request_timeout = request_timeout
        self._max_retries = max_retries
        self._api_key = api_key
        self._extra_body = dict(extra_body) if extra_body else {}
        self._verify_ssl = verify_ssl
        self._trust_env = trust_env
        self._leading_reasoning_limit = leading_reasoning_limit
        self._native_think = native_think

    def get_client(self, endpoint: str,
                   transport: str = TRANSPORT_AUTO) -> OllamaClient:
        """Get or create the client for an endpoint + transport.

        `transport` accepts "auto" (default), "ollama" or "openai" (or
        the friendly aliases); pass an agent's `transport` attribute to
        honour its per-model protocol choice.

        An "auto" client probes its endpoint once and then shares its
        instance with the explicit key for the protocol it resolved to,
        so get_client(ep) and get_client(ep, "ollama") return the SAME
        client on an Ollama server (one stream, one stop flag per
        endpoint+protocol).
        """
        ep = endpoint if endpoint else "local"
        tr = _normalize_transport(transport)
        key = (ep, tr)
        with self._lock:
            if key in self._clients:
                return self._clients[key]
            client = OllamaClient(
                endpoint=ep,
                request_timeout=self._request_timeout,
                max_retries=self._max_retries,
                transport=tr,
                api_key=self._api_key,
                extra_body=self._extra_body,
                verify_ssl=self._verify_ssl,
                trust_env=self._trust_env,
                leading_reasoning_limit=self._leading_reasoning_limit,
                native_think=self._native_think,
            )
            if tr == TRANSPORT_AUTO:
                # Resolve now and alias the concrete protocol's key to
                # this same instance (detection is cached per client, so
                # the alias cannot drift within this manager's lifetime).
                resolved = client._resolve_transport()
                rkey = (ep, resolved)
                existing = self._clients.get(rkey)
                if existing is not None:
                    self._clients[key] = existing
                    return existing
                self._clients[rkey] = client
            self._clients[key] = client
            return client

    def stop_endpoint(self, endpoint: str):
        """Signal stop on every client for the given endpoint (all
        transports — a stop must reach whichever stream is running)."""
        ep = endpoint if endpoint else "local"
        with self._lock:
            for (client_ep, _tr), client in self._clients.items():
                if client_ep == ep:
                    client.stop()

    def stop_all(self):
        """Signal stop on all clients (used on app shutdown)."""
        with self._lock:
            for client in self._clients.values():
                client.stop()

    def shutdown(self):
        """Close all clients (used on app shutdown)."""
        with self._lock:
            for client in self._clients.values():
                try:
                    client.close()
                except Exception:
                    pass
            self._clients.clear()
