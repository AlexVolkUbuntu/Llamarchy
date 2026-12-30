
import json
import shlex

from agent import current_agent_name


def _mgr():
    """Return the app-wide native MCP engine (None when unavailable)."""
    try:
        import mcp_manager
        return mcp_manager.get_manager()
    except Exception:
        return None


def _engine_error():
    return ("Error: the native MCP engine is not available on this machine. "
            "Make sure mcp_manager.py sits next to the app and the app was "
            "started through main.py.")


def _fresh_registry(mgr):
    """Auto re-read of mcp_servers.json before any listing — servers
    registered by the operator, by OTHER AGENTS or by other processes
    appear immediately, without restarting the app (the proven PyQt
    behaviour: the list is re-read whenever it is called)."""
    fn = getattr(mgr, "maybe_reload_registry", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


def _me():
    """Name of the calling agent (for per-agent subscription lookups)."""
    name = current_agent_name.get()
    return name if name and name != "unknown" else ""


def _parse_args_list(value):
    """Accept a list, a JSON array string, shell-style text, or CSV text."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(a) for a in value]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(a) for a in parsed]
        except json.JSONDecodeError:
            pass
        try:
            return shlex.split(s)
        except ValueError:
            return [p for p in s.replace(",", " ").split() if p]
    return [str(value)]


def _parse_env(value):
    """Accept a dict, a JSON object string, or KEY=VALUE lines."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except json.JSONDecodeError:
            pass
        out = {}
        for line in s.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
        return out
    return {}


def mcp_list_servers() -> list:
    """
    List the MCP servers available in this app (the native MCP registry).

    For every server you see: its name, transport (stdio / sse / http),
    what it runs (command or URL), its live connection state and how many
    tools it exposes. Servers marked SUBSCRIBED are the ones whose tools
    you can already call DIRECTLY as regular tools named
    mcp__<server>__<tool> (they are in your tool list — no wrapper needed).

    Use mcp_subscribe(server) to connect yourself to one of them; use
    mcp_subscribe(server=..., command=..., args=...) to register a NEW
    server from info you were given, then subscribe. To CHANGE an
    existing server use mcp_edit_server(server=..., <field to change>)
    — it edits the entry in place instead of adding a duplicate; to
    delete one entirely use mcp_remove_server(server).

    Returns:
        list[str]: One line per registry server plus a summary line.
    """
    mgr = _mgr()
    if mgr is None:
        return [_engine_error()]
    _fresh_registry(mgr)      # registry definitions fresh before listing
    me = _me()
    lines = []
    registry = mgr.list_registry_servers()
    if not registry:
        lines.append("MCP registry is empty. Register a server with "
                     "mcp_subscribe(server=<name>, command=<cmd>, args=[...]) "
                     "or url=..., then it will be subscribed automatically.")
        return lines
    my_subs = set(mgr.get_agent_subscriptions(me)) if me else set()
    for name in sorted(registry, key=str.lower):
        cfg = registry[name]
        status = mgr.status_info_for(name)
        tag = "SUBSCRIBED (native tools available to you)" if name in my_subs \
              else "not subscribed (use mcp_subscribe to get its tools)"
        desc = (cfg.get("description") or "").strip()
        desc_part = f" — {desc}" if desc else ""
        lines.append(f"{name} [{tag}] — {status}{desc_part}")
    lines.append(f"({len(registry)} server(s) in the registry; you are "
                 f"subscribed to {len(my_subs)}).")
    return lines


def mcp_subscribe(server: str, command: str = None, args: list = None,
                  env: dict = None, url: str = None, transport: str = None,
                  description: str = "") -> str:
    """
    Subscribe yourself to an MCP server — its tools become YOUR tools.

    TWO ways to use it:

    1) Subscribe to a server that is already in the registry:
         mcp_subscribe(server="godot")

    2) Register a NEW server from info you were given AND subscribe in one
       step. For a local command server (stdio):
         mcp_subscribe(server="filesystem",
                       command="npx",
                       args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                       description="Filesystem access")
       For a remote server (sse or streamable-http):
         mcp_subscribe(server="my-remote", url="http://192.168.3.5:3000/sse",
                       transport="sse")

    After a successful subscription every tool of that server is callable
    DIRECTLY as a normal tool named mcp__<server>__<tool> (for example
    mcp__godot__godot_get_version) — with its real arguments, no wrapper
    syntax. The subscription is saved into your agent configuration and
    survives save/load of the session and of your agent file.

    Args:
        server (str): Short name for the server (used in tool names — keep
                it short, lowercase, no spaces).
        command (str, optional): For stdio servers — the executable to run
                (e.g. "npx" or an absolute path like
                "/home/alex/.local/bin/godot-mcp"). Providing it registers
                a new server.
        args (list, optional): Command arguments (list of strings, e.g.
                ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]).
        env (dict, optional): Extra environment variables for the command
                (e.g. {"GODOT_PATH": "/usr/bin/godot"}).
        url (str, optional): For remote servers — the http(s) URL of the
                sse or streamable-http endpoint. Providing it registers a
                new remote server.
        transport (str, optional): "stdio" (default), "sse" or "http".
        description (str, optional): One line about what the server does.

    Returns:
        str: Confirmation including the exact tool names you gained, or a
        readable error (unknown server, bad definition, connection
        failure...).
    """
    mgr = _mgr()
    if mgr is None:
        return _engine_error()

    server = str(server or "").strip()
    if not server:
        return "Error: 'server' (a short name) is required."

    has_definition = (command is not None and str(command).strip()) or \
                     (url is not None and str(url).strip())
    if has_definition:
        try:
            mgr.register_server(
                name=server,
                transport=(str(transport).strip().lower()
                           if transport and str(transport).strip() else
                           ("http" if (url and str(url).strip()) else "stdio")),
                command=str(command or "").strip(),
                args=_parse_args_list(args),
                env=_parse_env(env),
                url=str(url or "").strip(),
                description=str(description or "").strip(),
            )
        except Exception as e:
            return f"Error registering MCP server '{server}': {e}"

    me = _me()
    if not me:
        return ("Error: mcp_subscribe can only be called from inside an "
                "agent's tool execution (no calling agent identified).")
    return mgr.subscribe_agent(me, server)


def mcp_unsubscribe(server: str) -> str:
    """
    Remove your subscription to an MCP server.

    The server's native tools (mcp__<server>__*) disappear from your tool
    list; your past calls to them are dropped from your context. The
    server DEFINITION stays in the registry (other agents may still use
    it), and the server process is shut down when no agent needs it.

    Args:
        server (str): Name of the server (as shown by mcp_list_servers).

    Returns:
        str: Confirmation or an error message.
    """
    mgr = _mgr()
    if mgr is None:
        return _engine_error()
    me = _me()
    if not me:
        return ("Error: mcp_unsubscribe can only be called from inside an "
                "agent's tool execution.")
    return mgr.unsubscribe_agent(me, str(server or "").strip())


def mcp_edit_server(server: str, command: str = None, args: list = None,
                    env: dict = None, url: str = None, transport: str = None,
                    description: str = None, new_name: str = None) -> str:
    """
    EDIT an existing MCP server definition IN PLACE — change its command,
    args, env, url, transport or description without creating a new entry.

    Use this whenever you want to CHANGE an existing server. Do NOT call
    mcp_subscribe with a slightly different name to "fix" a server — that
    leaves the old entry in the registry and adds a new one every time.

    Only the arguments you actually pass are changed; everything else in
    the definition stays exactly as it is (pass None / omit to keep a
    field unchanged). The new definition is saved to mcp_servers.json
    immediately; a live connection is restarted automatically when the
    definition changed. Agents subscribed to the server keep their
    subscription (and their mcp__<server>__* tools) — when you pass
    new_name, every subscription is moved to the new name for you.

    Examples:
        Change what a stdio server runs:
          mcp_edit_server(server="filesystem",
                          args=["-y", "@modelcontextprotocol/server-filesystem", "/new/path"])
        Point a server at a different machine / fix a broken URL:
          mcp_edit_server(server="my-remote", url="http://192.168.3.9:3000/sse")
        Rename it at the same time:
          mcp_edit_server(server="my-remote", url="http://...", new_name="remote-2")
        Update only the description:
          mcp_edit_server(server="godot", description="Godot game engine control")

    Args:
        server (str): Name of the EXISTING server to edit (exactly as
                shown by mcp_list_servers).
        command (str, optional): New executable for stdio servers (None =
                keep current). Ignored for sse/http servers.
        args (list, optional): New command arguments (replaces the whole
                list; None = keep current).
        env (dict, optional): New extra environment variables (replaces
                the whole dict; None = keep current).
        url (str, optional): New http(s) URL for sse/http servers (None =
                keep current).
        transport (str, optional): New transport: "stdio", "sse" or "http"
                (None = keep current).
        description (str, optional): New one-line description (None = keep
                current; pass "" to clear it).
        new_name (str, optional): Rename the server (and every agent
                subscription to it). Empty/None = keep the name.

    Returns:
        str: The full resulting definition, or a readable error (unknown
        server name, invalid merged definition, name conflict...).
    """
    mgr = _mgr()
    if mgr is None:
        return _engine_error()

    server = str(server or "").strip()
    if not server:
        return "Error: 'server' (the name of the existing server) is required."

    # Treat empty strings as "not provided" EXCEPT description, where an
    # explicit empty string means "clear the description".
    def _provided(value):
        return value is not None and str(value).strip() != ""

    kwargs = {}
    if command is not None and str(command).strip():
        kwargs["command"] = str(command).strip()
    if args is not None:
        kwargs["args"] = _parse_args_list(args)
    if env is not None:
        kwargs["env"] = _parse_env(env)
    if _provided(url):
        kwargs["url"] = str(url).strip()
    if _provided(transport):
        kwargs["transport"] = str(transport).strip().lower()
    if description is not None:
        kwargs["description"] = str(description).strip()
    if _provided(new_name):
        kwargs["new_name"] = str(new_name).strip()
    if not kwargs:
        return ("Nothing to edit: pass at least one of command / args / env / "
                "url / transport / description / new_name.")

    _fresh_registry(mgr)      # definitions fresh before editing
    try:
        cfg = mgr.edit_server(server, **kwargs)
    except Exception as e:
        return f"Error editing MCP server '{server}': {e}"

    final_name = str(kwargs.get("new_name") or server)
    renamed = bool(kwargs.get("new_name")) and kwargs["new_name"] != server
    parts = [f"Edited MCP server '{server}'" + (f" -> renamed to '{final_name}'" if renamed else "") + "."]
    parts.append("New definition:")
    parts.append(json.dumps(cfg, indent=2))
    if renamed:
        parts.append("Every agent subscription to the old name was moved to "
                     "the new name; tool names are now "
                     f"mcp__{final_name}__<tool>.")
    if cfg.get("transport") == "stdio":
        parts.append("(A live connection restarts automatically in the "
                     "background when the definition changed.)")
    return "\n".join(parts)


def mcp_remove_server(server: str) -> str:
    """
    REMOVE an MCP server from the registry completely.

    Deletes the server's definition from mcp_servers.json, disconnects
    its process / connection, and unsubscribes EVERY agent that was
    subscribed to it. Its mcp__<server>__* tools disappear from every
    agent's tool list. This is permanent — to get the server back it
    must be registered again (mcp_subscribe with a full definition).

    Use mcp_unsubscribe(server) instead when you only want YOUR OWN
    subscription removed but the server kept for other agents.

    Args:
        server (str): Name of the server to remove (exactly as shown by
                mcp_list_servers).

    Returns:
        str: Confirmation, or a readable error (unknown server name).
    """
    mgr = _mgr()
    if mgr is None:
        return _engine_error()

    server = str(server or "").strip()
    if not server:
        return "Error: 'server' (the name of the server to remove) is required."

    _fresh_registry(mgr)      # definitions fresh before removing
    try:
        existed = mgr.remove_server(server)
    except Exception as e:
        return f"Error removing MCP server '{server}': {e}"
    if not existed:
        return (f"Error: no MCP server named '{server}' in the registry. "
                f"Call mcp_list_servers() for the exact names.")
    return (f"Removed MCP server '{server}' completely: definition deleted, "
            f"connection stopped, and every agent subscription to it "
            f"dropped. Its mcp__{server}__* tools are gone. Re-register "
            f"with mcp_subscribe(server=..., command=..., args=[...]) if "
            f"you ever need it back.")


def mcp_list_tools(server: str = None) -> list:
    """
    List the tools of your subscribed MCP servers (names + arguments).

    Every listed tool is ALREADY callable directly by its full name —
    mcp__<server>__<tool> — exactly like a built-in tool, with the
    arguments shown. Use this to inspect argument shapes before calling.

    Args:
        server (str, optional): Restrict the listing to one server by
                name. When omitted, all of your subscribed servers are
                listed (or, if you have none yet, all connected servers).

    Returns:
        list[str]: Tool entries (name, short description, arguments,
        required arguments), grouped per server.
    """
    mgr = _mgr()
    if mgr is None:
        return [_engine_error()]
    _fresh_registry(mgr)      # registry definitions fresh before listing
    me = _me()
    server = str(server or "").strip() or None

    # Default: the calling agent's subscriptions; fall back to any
    # connected server when the caller has none (e.g. exploring).
    if server is None and me:
        subs = mgr.get_agent_subscriptions(me)
        if subs:
            return mgr.list_tools_info_multi(subs)
        return mgr.list_tools_info_multi([])
    return mgr.list_tools_info(server)


def mcp_call_tool(tool: str, arguments: dict = None, timeout: int = 300) -> str:
    """
    Call a tool on one of your subscribed MCP servers by name (fallback).

    Normally you do NOT need this: every tool of your subscribed servers
    is already a direct tool of yours (mcp__<server>__<tool>) — call those
    directly. Use this tool only as a fallback (e.g. to pass a longer
    timeout, or to reach a tool you know exists but that was not yet in
    your tool list).

    Accepted tool spellings:
        mcp__<server>__<tool>   (the full namespaced name — preferred)
        <server>:<tool>
        <tool>                  (only when unambiguous across your servers)

    Args:
        tool (str): The MCP tool to call (see mcp_list_tools for names).
        arguments (dict, optional): The tool's arguments as an object.
        timeout (int, optional): Per-call timeout in seconds (default 300).

    Returns:
        str: The tool's text result, or a readable error message.
    """
    mgr = _mgr()
    if mgr is None:
        return _engine_error()
    me = _me()
    if not me:
        return ("Error: mcp_call_tool can only be called from inside an "
                "agent's tool execution.")
    tool = str(tool or "").strip()
    if not tool:
        return "Error: 'tool' is required."
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return "Error: 'arguments' must be a JSON object."
    if arguments is not None and not isinstance(arguments, dict):
        return "Error: 'arguments' must be a JSON object."
    try:
        timeout_s = max(5, int(float(timeout)))
    except (TypeError, ValueError):
        timeout_s = 300
    return mgr.call_tool(me, tool, arguments or {}, timeout=timeout_s)


def mcp_status() -> list:
    """
    Health report of the native MCP engine: every registry server, its
    connection state and tool count — plus your own subscriptions.

    Returns:
        list[str]: One status line per server + a summary of your
        subscriptions.
    """
    mgr = _mgr()
    if mgr is None:
        return [_engine_error()]
    _fresh_registry(mgr)      # registry definitions fresh before reporting
    lines = mgr.status_info()
    me = _me()
    if me:
        subs = mgr.get_agent_subscriptions(me)
        lines.append(f"You ({me}) are subscribed to: "
                     f"{', '.join(subs) if subs else '(none)'}")
    return lines
