# Llamarchy backend — edit changelog

This is your `llamarchy_backend` fork with all six requested changes applied.
Every file in this folder is the FULL current version — copy the whole tree over
your fork (layout note at the bottom).

Verified: 38 unit checks + 20 live API checks pass (offline, no Ollama needed).

---

## 1. OpenAI compatibility (dual-transport client)

**Files: `ollama_client.py` (replaced), `requirements.txt`, `config.py`, `app_context.py`, `agent.py`, `agent_manager.py`, `api_models.py`, `state.py`, `engine.py`, `webui.html`, `ollama_scan.py`**

`ollama_client.py` is now the proven dual-transport client from the `_solid`
version, ported verbatim (it no longer uses the `ollama` Python package — pure
`requests`):

- `transport="auto"` (default) probes the endpoint once: an Ollama server
  (answers `GET /api/tags`) uses native `/api/chat`; anything else
  (llama.cpp llama-server, vLLM, LM Studio) automatically uses
  OpenAI-compatible `/v1/chat/completions`. Zero configuration.
- `transport="ollama"` / `"openai"` can be forced **per agent** (new Transport
  selector in the agent dialog next to Endpoint; persisted with the agent,
  round-trips through the REST API and session files).
- The OpenAI path handles: tool-call fragment reassembly, `tool_call_id`
  linkage, `reasoning_content`/`reasoning` thinking fields, images as
  `image_url` data-URL parts (mime sniffed), `.wav` audio as `input_audio`
  parts, media on tool results re-attached as follow-up user messages.
- ClientManager keys clients by (endpoint, transport) and shares the "auto"
  client with its resolved transport.
- `ML_LLM_API_KEY` (sent as `Authorization: Bearer …`) and
  `ML_LLM_VERIFY_SSL=false` (self-signed https) are read by the backend config
  and applied to every LLM client.
- `/control/endpoints/models` now falls back to `/v1/models` after
  `/api/tags`, so the Model dropdown fills for OpenAI-only engines too.
- `requirements.txt`: `ollama` dependency removed, `python-multipart` added
  (needed for the upload endpoint).

## 2. Thinking-400 fix ("…does not support thinking (status code: 400)")

**File: `ollama_client.py` (the replacement)**

The fork's client passed `"think": True` on EVERY request; models without
thinking support (e.g. `hf.co/YoSaNoo/Forge-1-E2B:Q4_K_M`) answer
`400 does not support thinking`. The solid client never sends the native
`think` request field unless `native_think=True` is set explicitly — reasoning
is instead extracted client-side (leading `⊖…`/R1-style blocks, tags split
across chunks, native `message.thinking` / `reasoning_content` fields when the
server provides them). This is exactly the behaviour that made the solid
version work with those models, ported unchanged.

## 3. MCP edit / remove tools (no more duplicate entries on edit)

**Files: `core_tools.py` (tools `mcp_edit_server`, `mcp_remove_server`), `mcp_manager.py` (`edit_server()` + `MANAGEMENT_TOOL_NAMES`), `agent.py` (doc)**

- `mcp_edit_server(server, command=None, args=None, env=None, url=None,
  transport=None, description=None, new_name=None)` — edits the registry entry
  IN PLACE; only provided fields change. Optional rename moves the entry,
  restarts the connection and rewrites every agent subscription. A changed
  definition auto-restarts a live connection (same as register_server).
- `mcp_remove_server(server)` — deletes the definition, disconnects, and
  unsubscribes every agent.
- Both are auto-available to any agent with the MCP capability on (like the
  other six management tools), so you can prompt: "change the filesystem
  server's path to /data" and the model now edits the existing entry instead
  of registering `filesystem-2`, `filesystem-3`, …
- The engine's `edit_server`/`remove_server` REST surface already existed;
  the manager method is new.

## 4. Better model picker (no hardcoded qwen3.5 default)

**File: `webui.html`**

- The Model field starts EMPTY (the hardcoded `qwen3.5:9b` prefill is gone) and
  its dropdown is populated automatically: when the agent dialog opens and
  whenever the Endpoint field changes (debounced), the browser fetches
  `/control/endpoints/models?endpoint=…` and fills the `#modellist` datalist.
  A live hint next to the field shows `N models @ <endpoint>` (or the error).
- When the field is empty and models loaded, the FIRST available model is
  pre-filled — a real model from the endpoint, never a hardcoded one.
- Submitting an agent without a model is rejected with a clear toast (no
  silent fallback to qwen3.5). Typing a model manually still works.
- Works for OpenAI-compatible engines too (see feature 1 — `/v1/models`).

## 5. Save session + better load behavior

**Files: `api_control.py` (`/control/session/save` default path), `session_store.py` (`manual_save_path`), `webui.html` (Save cards, list refresh, resume option)**

- "Save session now" button in TWO places: the active-session card (Queue tab)
  and a dedicated card at the top of the Sessions tab → `POST
  /control/session/save`.
- The default save path is now `<app_dir>/sessions/<name>_saved_<timestamp>.json`
  (was: bare `<name>.json` in the server's CWD, which the sessions list never
  scanned). Saved sessions appear in the Sessions-on-disk list immediately
  (the list refreshes after saving) and repeated saves build the per-session
  "Backups" roll-down.
- Sessions-on-disk card: "↻ Refresh" button + a "resume immediately" checkbox.
  Unchecked (default) Load waits for your next message (desktop behaviour);
  checked, the loaded session starts running right away
  (`wait_user_input: false`). The Load toast says which happened.
- Manual saves are distinguishable from auto-saves by the `_saved_` marker and
  the `sessions/` folder label in the row sub-line.

## 6. Upload files from YOUR PC (browser side)

**Files: `api_control.py` (`POST /control/upload`), `webui.html` (file input + handler)**

- New `POST /control/upload` (multipart, `X-API-Key` supported): the browser
  sends the file's actual BYTES; the backend streams them to
  `<app_dir>/uploads/<timestamp>_<name>` and (form field `attach=1`, default)
  queues the resulting server-side path as a pending user message of the
  active session — exactly what `/control/attach` does for backend-local
  files, but the file no longer needs to exist on the backend machine first.
  Response: `{ok, name, path, size, attached, hint}`.
- **No validation whatsoever** (no size cap, no type/extension/content
  checks) — per your request, private-trust deployment. The only handling is
  taking the basename of the provided filename (so `../../x` can't escape the
  uploads dir) and a timestamp prefix to avoid collisions.
- Chat pane: new "Upload from this PC" file input (multiple files supported,
  uploaded sequentially with a toast per file) next to the old
  "Attach file (backend path)" input, which still works for backend-side files.
- `python-multipart` added to requirements (FastAPI multipart parsing).

---

## Other notes

- `engine.py`: per-turn client now honours the agent's transport override;
  Stop/shutdown stops every transport's client on the endpoint (a stop must
  reach whichever stream is actually running).
- Session / agent files saved by older versions load fine: the new
  `transport` field defaults to `"auto"` when missing.

## Folder layout

Your `.txt` dump was flat; the real backend is two-level (the `server/*`
modules import each other relatively). This tree matches what the code expects:

```
<backend root>/          ← run from here:  python run_server.py
  run_server.py  webui.html  requirements.txt
  agent.py  agent_manager.py  app_paths.py  context.py  core_tools.py
  dialogue_store.py  event_bus.py  markdown_renderer.py  mcp_manager.py
  ollama_client.py  ollama_scan.py  tool_injection.py
  server/
    __init__.py  app.py  app_context.py  api_control.py  api_files.py
    api_models.py  api_output.py  api_queue.py  broadcast.py  config.py
    engine.py  media_links.py  queue_manager.py  runner.py  session_store.py
    state.py  tcp_events.py
  tools/  prompts/  autosave/  sessions/  uploads/   ← created at runtime
```

## Edited files (full contents in this folder)

| File | Changed |
|---|---|
| `ollama_client.py` | **replaced** with the dual-transport client (features 1+2) |
| `agent.py` | `transport` field + normalization; MCP tool list docs |
| `agent_manager.py` | transport through create/save/load/export/import |
| `api_models.py` | `transport` on create/update requests |
| `state.py` | `transport` in the public agent snapshot |
| `engine.py` | per-agent transport client; transport-aware stop |
| `mcp_manager.py` | `edit_server()`; MANAGEMENT_TOOL_NAMES + edit/remove |
| `core_tools.py` | `mcp_edit_server` + `mcp_remove_server` tools |
| `api_control.py` | `POST /control/upload`; save-session default path; overview |
| `session_store.py` | `manual_save_path()`; save_to_path creates parent dir |
| `ollama_scan.py` | `/v1/models` fallback |
| `config.py` | `llm_api_key`, `llm_verify_ssl` (ML_LLM_API_KEY, ML_LLM_VERIFY_SSL) |
| `app_context.py` | passes LLM auth options to ClientManager |
| `requirements.txt` | `ollama` removed, `python-multipart` added |
| `webui.html` | model picker, transport select, save-session UI, sessions list, upload UI |
| `server/*` moved | same content as the flat dump, just placed in the package dir |

Unchanged: `markdown_renderer.py`, `dialogue_store.py`, `context.py`,
`app_paths.py`, `tool_injection.py`, `event_bus.py`, `media_links.py`,
`broadcast.py`, `tcp_events.py`, `api_output.py`, `api_queue.py`,
`api_files.py`, `app.py`, `queue_manager.py`, `runner.py`, `run_server.py`,
`__init__.py`.
