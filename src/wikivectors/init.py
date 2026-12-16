"""One-command MCP setup (`wikivectors init` / `uvx wikivectors init`) for AI tools.

Auto-detects installed AI coding tools and chat apps, merges WikiVectors
non-destructively into each config file (preserving every other server), and
never prints raw API keys. Pure Python stdlib (zero dependencies).
"""

import json
import os
import re
import sys
from pathlib import Path

from .client import DEFAULT_BASE_URL

INIT_HELP = """Set up WikiVectors MCP in your installed AI tools in one command.

  uvx wikivectors init [options]
  wikivectors init [options]

Options:
  --client <list>   Only configure specific tools (comma-separated or repeated):
                    claude-code, claude-desktop, cursor, vscode, codex,
                    gemini-cli, opencode, pi, copilot-cli, openclaw,
                    hermes, windsurf, kiro, goose, zed, cline, lm-studio
  --key <key>       Use an API key (default: one-click OAuth at /mcp/connect)
  --keyless         Use keyless free tries (search and pages, 500/hour, no login)
  --workspace       Write workspace-local config for VS Code (.vscode/mcp.json),
                    OpenCode (opencode.json), Pi (.pi/mcp.json),
                    Kiro (.kiro/settings/mcp.json), and Zed (.zed/settings.json)
  --force           Replace an existing wikivectors entry instead of skipping it
  --dry-run         Show what would change without writing any files
  --json            Print the result as JSON
  -h, --help        Show this help

Free key (1,000 searches/month, no card): https://wikivectors.com/account
Docs: https://wikivectors.com/docs/mcp
"""

PI_DESCRIPTION = "Fresh English Wikipedia: search, cited answers, claim checks, facts, tables, and edits."


def _claude_desktop_path(ctx):
    if ctx["platform"] == "darwin":
        return os.path.join(ctx["home"], "Library", "Application Support", "Claude", "claude_desktop_config.json")
    if ctx["platform"] == "win32":
        app_data = ctx["app_data"] or os.path.join(ctx["home"], "AppData", "Roaming")
        return os.path.join(app_data, "Claude", "claude_desktop_config.json")
    xdg = ctx["xdg_config"] or os.path.join(ctx["home"], ".config")
    return os.path.join(xdg, "Claude", "claude_desktop_config.json")


def _stdio_entry(key=""):
    entry = {"command": "npx", "args": ["-y", "wikivectors"]}
    if key:
        entry["env"] = {"WIKIVECTORS_KEY": key}
    return entry


def _yaml_quote(value):
    return json.dumps(value, ensure_ascii=False)


def _goose_config_path(ctx):
    if ctx["goose_config_dir"]:
        return os.path.join(ctx["goose_config_dir"], "config.yaml")
    if ctx["platform"] == "win32":
        app_data = ctx["app_data"] or os.path.join(ctx["home"], "AppData", "Roaming")
        return os.path.join(app_data, "Block", "goose", "config", "config.yaml")
    xdg = ctx["xdg_config"] or os.path.join(ctx["home"], ".config")
    return os.path.join(xdg, "goose", "config.yaml")


def _zed_global_path(ctx):
    if ctx["platform"] == "win32":
        app_data = ctx["app_data"] or os.path.join(ctx["home"], "AppData", "Roaming")
        return os.path.join(app_data, "Zed", "settings.json")
    xdg = ctx["xdg_config"] or os.path.join(ctx["home"], ".config")
    return os.path.join(xdg, "zed", "settings.json")


def _vscode_cline_settings_path(ctx):
    if ctx["platform"] == "darwin":
        base = os.path.join(ctx["home"], "Library", "Application Support")
    elif ctx["platform"] == "win32":
        base = ctx["app_data"] or os.path.join(ctx["home"], "AppData", "Roaming")
    else:
        base = ctx["xdg_config"] or os.path.join(ctx["home"], ".config")
    return os.path.join(
        base, "Code", "User", "globalStorage", "saoudrizwan.claude-dev", "settings", "cline_mcp_settings.json"
    )


def _cline_config_path(ctx):
    if ctx["cline_settings_path"]:
        return ctx["cline_settings_path"]
    vs_path = _vscode_cline_settings_path(ctx)
    if os.path.exists(os.path.dirname(vs_path)) or os.path.exists(vs_path):
        return vs_path
    return os.path.join(ctx["home"], ".cline", "data", "settings", "cline_mcp_settings.json")


CLIENTS = [
    {
        "id": "claude-code",
        "name": "Claude Code",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: os.path.join(ctx["home"], ".claude.json"),
        "detect": lambda ctx: os.path.exists(os.path.join(ctx["home"], ".claude.json"))
        or os.path.exists(os.path.join(ctx["home"], ".claude")),
        "build_entry": lambda mode, key, base: (
            _stdio_entry("")
            if mode == "keyless"
            else {"type": "http", "url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else {"type": "http", "url": f"{base}/mcp/connect"}
        ),
        "next_step": lambda mode: (
            "Start Claude Code and run /mcp to sign in once." if mode == "oauth" else "Restart Claude Code."
        ),
    },
    {
        "id": "claude-desktop",
        "name": "Claude Desktop",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": _claude_desktop_path,
        "detect": lambda ctx: os.path.exists(os.path.dirname(_claude_desktop_path(ctx))),
        "build_entry": lambda mode, key, base: _stdio_entry(key if mode == "key" else ""),
        "next_step": lambda mode: "Restart Claude Desktop.",
    },
    {
        "id": "cursor",
        "name": "Cursor",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: os.path.join(ctx["home"], ".cursor", "mcp.json"),
        "detect": lambda ctx: os.path.exists(os.path.join(ctx["home"], ".cursor")),
        "build_entry": lambda mode, key, base: (
            _stdio_entry("")
            if mode == "keyless"
            else {"url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else {"url": f"{base}/mcp/connect"}
        ),
        "next_step": lambda mode: (
            "Reload Cursor and sign in when prompted." if mode == "oauth" else "Reload Cursor."
        ),
    },
    {
        "id": "vscode",
        "name": "VS Code",
        "format": "json",
        "server_path": ["servers"],
        "config_path": lambda ctx: (
            os.path.join(ctx["cwd"], ".vscode", "mcp.json")
            if ctx["workspace"]
            else os.path.join(ctx["home"], ".vscode", "mcp.json")
        ),
        "detect": lambda ctx: (ctx["workspace"] and os.path.exists(os.path.join(ctx["cwd"], ".vscode")))
        or os.path.exists(os.path.join(ctx["home"], ".vscode")),
        "build_entry": lambda mode, key, base: (
            {"type": "stdio", "command": "npx", "args": ["-y", "wikivectors"]}
            if mode == "keyless"
            else {"type": "http", "url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else {"type": "http", "url": f"{base}/mcp/connect"}
        ),
        "next_step": lambda mode: (
            "Open VS Code and approve the one-time email sign-in." if mode == "oauth" else "Reload VS Code."
        ),
    },
    {
        "id": "codex",
        "name": "OpenAI Codex",
        "format": "toml",
        "config_path": lambda ctx: os.path.join(
            ctx["codex_home"] or os.path.join(ctx["home"], ".codex"), "config.toml"
        ),
        "detect": lambda ctx: os.path.exists(ctx["codex_home"] or os.path.join(ctx["home"], ".codex")),
        "build_toml": lambda mode, key, base: (
            '[mcp_servers.wikivectors]\ncommand = "npx"\nargs = ["-y", "wikivectors"]\n'
            if mode == "keyless"
            else f'[mcp_servers.wikivectors]\nurl = "{base}/mcp"\nbearer_token_env_var = "WIKIVECTORS_KEY"\n'
            if mode == "key"
            else f'[mcp_servers.wikivectors]\nurl = "{base}/mcp/connect"\n'
        ),
        "next_step": lambda mode: (
            "Run `codex mcp login wikivectors` or sign in on first use."
            if mode == "oauth"
            else "Export WIKIVECTORS_KEY in your shell before running codex."
            if mode == "key"
            else "Start Codex."
        ),
    },
    {
        "id": "gemini-cli",
        "name": "Gemini CLI",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: os.path.join(ctx["home"], ".gemini", "settings.json"),
        "detect": lambda ctx: os.path.exists(os.path.join(ctx["home"], ".gemini")),
        "build_entry": lambda mode, key, base: (
            _stdio_entry("")
            if mode == "keyless"
            else {"httpUrl": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else {"httpUrl": f"{base}/mcp/connect"}
        ),
        "next_step": lambda mode: (
            "Start Gemini CLI and run `/mcp auth wikivectors`." if mode == "oauth" else "Restart Gemini CLI."
        ),
    },
    {
        "id": "opencode",
        "name": "OpenCode",
        "format": "json",
        "server_path": ["mcp"],
        "config_path": lambda ctx: (
            os.path.join(ctx["cwd"], "opencode.json")
            if ctx["workspace"]
            else os.path.join(ctx["xdg_config"] or os.path.join(ctx["home"], ".config"), "opencode", "opencode.json")
        ),
        "detect": lambda ctx: (ctx["workspace"] and os.path.exists(os.path.join(ctx["cwd"], "opencode.json")))
        or os.path.exists(os.path.join(ctx["xdg_config"] or os.path.join(ctx["home"], ".config"), "opencode")),
        "build_entry": lambda mode, key, base: (
            {
                "type": "remote",
                "url": f"{base}/mcp",
                "oauth": False,
                "headers": {"X-WikiVectors-Keyless": "1"},
                "enabled": True,
            }
            if mode == "keyless"
            else {
                "type": "remote",
                "url": f"{base}/mcp",
                "oauth": False,
                "headers": {"Authorization": f"Bearer {key}"},
                "enabled": True,
            }
            if mode == "key"
            else {"type": "remote", "url": f"{base}/mcp/connect", "enabled": True}
        ),
        "next_step": lambda mode: (
            "Run `opencode mcp auth wikivectors` to sign in once." if mode == "oauth" else "Restart OpenCode."
        ),
    },
    {
        "id": "pi",
        "name": "Pi Coding Agent",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: (
            os.path.join(ctx["cwd"], ".pi", "mcp.json")
            if ctx["workspace"]
            else os.path.join(ctx["pi_agent_dir"] or os.path.join(ctx["home"], ".pi", "agent"), "mcp.json")
        ),
        "detect": lambda ctx: (ctx["workspace"] and os.path.exists(os.path.join(ctx["cwd"], ".pi")))
        or os.path.exists(ctx["pi_agent_dir"] or os.path.join(ctx["home"], ".pi", "agent"))
        or os.path.exists(os.path.join(ctx["home"], ".pi")),
        "build_entry": lambda mode, key, base: (
            {"url": f"{base}/mcp", "headers": {"X-WikiVectors-Keyless": "1"}, "description": PI_DESCRIPTION}
            if mode == "keyless"
            else {"url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}, "description": PI_DESCRIPTION}
            if mode == "key"
            else {"url": f"{base}/mcp/connect", "description": PI_DESCRIPTION}
        ),
        "next_step": lambda mode: (
            "Run `pi mcp login wikivectors` (or `/mcp login wikivectors` inside Pi) to sign in once."
            if mode == "oauth"
            else "Run `pi mcp list` or restart Pi."
        ),
    },
    {
        "id": "copilot-cli",
        "name": "GitHub Copilot CLI",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: os.path.join(
            ctx["copilot_home"] or os.path.join(ctx["home"], ".copilot"), "mcp-config.json"
        ),
        "detect": lambda ctx: os.path.exists(ctx["copilot_home"] or os.path.join(ctx["home"], ".copilot")),
        "build_entry": lambda mode, key, base: (
            {"type": "local", "command": "npx", "args": ["-y", "wikivectors"], "tools": ["*"]}
            if mode == "keyless"
            else {"type": "http", "url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}, "tools": ["*"]}
            if mode == "key"
            else {"type": "http", "url": f"{base}/mcp/connect", "tools": ["*"]}
        ),
        "next_step": lambda mode: (
            "Start Copilot CLI and sign in via /mcp." if mode == "oauth" else "Start Copilot CLI."
        ),
    },
    {
        "id": "openclaw",
        "name": "OpenClaw",
        "format": "json",
        "server_path": ["mcp", "servers"],
        "config_path": lambda ctx: ctx["openclaw_config"]
        or os.path.join(ctx["openclaw_state_dir"] or os.path.join(ctx["home"], ".openclaw"), "openclaw.json"),
        "detect": lambda ctx: (bool(ctx["openclaw_config"]) and os.path.exists(ctx["openclaw_config"]))
        or os.path.exists(ctx["openclaw_state_dir"] or os.path.join(ctx["home"], ".openclaw")),
        "build_entry": lambda mode, key, base: (
            {
                "url": f"{base}/mcp",
                "transport": "streamable-http",
                "headers": {"X-WikiVectors-Keyless": "1"},
                "enabled": True,
            }
            if mode == "keyless"
            else {
                "url": f"{base}/mcp",
                "transport": "streamable-http",
                "headers": {"Authorization": f"Bearer {key}"},
                "enabled": True,
            }
            if mode == "key"
            else {
                "url": f"{base}/mcp/connect",
                "transport": "streamable-http",
                "auth": "oauth",
                "enabled": True,
            }
        ),
        "next_step": lambda mode: (
            "Run `openclaw mcp login wikivectors` (or click Sign in under Settings -> MCP)."
            if mode == "oauth"
            else "Run `openclaw mcp doctor wikivectors --probe` to verify."
        ),
    },
    {
        "id": "hermes",
        "name": "Hermes Agent",
        "format": "yaml",
        "section_key": "mcp_servers",
        "config_path": lambda ctx: os.path.join(
            ctx["hermes_home"] or os.path.join(ctx["home"], ".hermes"), "config.yaml"
        ),
        "detect": lambda ctx: os.path.exists(ctx["hermes_home"] or os.path.join(ctx["home"], ".hermes")),
        "build_yaml_lines": lambda mode, key, base: (
            [
                "wikivectors:",
                f"  url: {_yaml_quote(f'{base}/mcp')}",
                "  headers:",
                '    X-WikiVectors-Keyless: "1"',
            ]
            if mode == "keyless"
            else [
                "wikivectors:",
                f"  url: {_yaml_quote(f'{base}/mcp')}",
                "  headers:",
                f"    Authorization: {_yaml_quote(f'Bearer {key}')}",
            ]
            if mode == "key"
            else [
                "wikivectors:",
                f"  url: {_yaml_quote(f'{base}/mcp/connect')}",
                '  auth: "oauth"',
            ]
        ),
        "next_step": lambda mode: (
            "Run `hermes mcp login wikivectors` to sign in once."
            if mode == "oauth"
            else "Restart Hermes (or run `hermes mcp list`)."
        ),
    },
    {
        "id": "windsurf",
        "name": "Windsurf",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: os.path.join(ctx["home"], ".codeium", "windsurf", "mcp_config.json"),
        "detect": lambda ctx: os.path.exists(os.path.join(ctx["home"], ".codeium", "windsurf")),
        "build_entry": lambda mode, key, base: (
            _stdio_entry("")
            if mode == "keyless"
            else {"serverUrl": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else {"serverUrl": f"{base}/mcp/connect"}
        ),
        "next_step": lambda mode: "Click Refresh in Windsurf's Cascade MCP panel (or restart Windsurf).",
    },
    {
        "id": "kiro",
        "name": "Kiro",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: (
            os.path.join(ctx["cwd"], ".kiro", "settings", "mcp.json")
            if ctx["workspace"]
            else os.path.join(ctx["home"], ".kiro", "settings", "mcp.json")
        ),
        "detect": lambda ctx: (ctx["workspace"] and os.path.exists(os.path.join(ctx["cwd"], ".kiro")))
        or os.path.exists(os.path.join(ctx["home"], ".kiro")),
        "build_entry": lambda mode, key, base: (
            _stdio_entry("")
            if mode == "keyless"
            else {"url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else {"url": f"{base}/mcp/connect"}
        ),
        "next_step": lambda mode: (
            "Reload Kiro's MCP servers and sign in when prompted."
            if mode == "oauth"
            else "Reload Kiro's MCP servers."
        ),
    },
    {
        "id": "goose",
        "name": "Goose",
        "format": "yaml",
        "section_key": "extensions",
        "config_path": _goose_config_path,
        "detect": lambda ctx: os.path.exists(os.path.dirname(_goose_config_path(ctx))),
        "build_yaml_lines": lambda mode, key, base: (
            [
                "wikivectors:",
                "  name: WikiVectors",
                "  type: streamable_http",
                f"  uri: {_yaml_quote(f'{base}/mcp')}",
                "  headers:",
                '    X-WikiVectors-Keyless: "1"',
                "  enabled: true",
                "  timeout: 300",
            ]
            if mode == "keyless"
            else [
                "wikivectors:",
                "  name: WikiVectors",
                "  type: streamable_http",
                f"  uri: {_yaml_quote(f'{base}/mcp')}",
                "  headers:",
                f"    Authorization: {_yaml_quote(f'Bearer {key}')}",
                "  enabled: true",
                "  timeout: 300",
            ]
            if mode == "key"
            else [
                "wikivectors:",
                "  name: WikiVectors",
                "  type: streamable_http",
                f"  uri: {_yaml_quote(f'{base}/mcp/connect')}",
                "  enabled: true",
                "  timeout: 300",
            ]
        ),
        "next_step": lambda mode: (
            "Start Goose (or open Extensions in Goose Desktop) and approve the one-time email sign-in."
            if mode == "oauth"
            else "Restart Goose (or run `goose session`)."
        ),
    },
    {
        "id": "zed",
        "name": "Zed",
        "format": "json",
        "server_path": ["context_servers"],
        "config_path": lambda ctx: (
            os.path.join(ctx["cwd"], ".zed", "settings.json") if ctx["workspace"] else _zed_global_path(ctx)
        ),
        "detect": lambda ctx: (ctx["workspace"] and os.path.exists(os.path.join(ctx["cwd"], ".zed")))
        or os.path.exists(os.path.dirname(_zed_global_path(ctx))),
        "build_entry": lambda mode, key, base: (
            {"url": f"{base}/mcp", "headers": {"X-WikiVectors-Keyless": "1"}}
            if mode == "keyless"
            else {"url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else {"url": f"{base}/mcp/connect"}
        ),
        "next_step": lambda mode: (
            "Open Zed (Settings -> AI -> MCP Servers) and approve the one-time email sign-in."
            if mode == "oauth"
            else "Open Zed and check Settings -> AI -> MCP Servers."
        ),
    },
    {
        "id": "cline",
        "name": "Cline",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": _cline_config_path,
        "detect": lambda ctx: (bool(ctx["cline_settings_path"]) and os.path.exists(ctx["cline_settings_path"]))
        or os.path.exists(os.path.dirname(_vscode_cline_settings_path(ctx)))
        or os.path.exists(os.path.join(ctx["home"], ".cline")),
        "build_entry": lambda mode, key, base: (
            {
                "type": "streamableHttp",
                "url": f"{base}/mcp",
                "headers": {"X-WikiVectors-Keyless": "1"},
                "disabled": False,
                "autoApprove": [],
            }
            if mode == "keyless"
            else {
                "type": "streamableHttp",
                "url": f"{base}/mcp",
                "headers": {"Authorization": f"Bearer {key}"},
                "disabled": False,
                "autoApprove": [],
            }
            if mode == "key"
            else {
                "type": "streamableHttp",
                "url": f"{base}/mcp/connect",
                "disabled": False,
                "autoApprove": [],
            }
        ),
        "next_step": lambda mode: (
            "Open Cline (MCP Servers -> Authorize OAuth, or run `cline mcp`) to sign in once."
            if mode == "oauth"
            else "Reload Cline's MCP Servers panel (or run `cline mcp`)."
        ),
    },
    {
        "id": "lm-studio",
        "name": "LM Studio",
        "format": "json",
        "server_path": ["mcpServers"],
        "config_path": lambda ctx: os.path.join(ctx["home"], ".lmstudio", "mcp.json"),
        "detect": lambda ctx: os.path.exists(os.path.join(ctx["home"], ".lmstudio")),
        "build_entry": lambda mode, key, base: (
            {"url": f"{base}/mcp", "headers": {"Authorization": f"Bearer {key}"}}
            if mode == "key"
            else _stdio_entry("")
        ),
        "next_step": lambda mode: "Restart LM Studio.",
    },
]

CLIENT_BY_ID = {c["id"]: c for c in CLIENTS}


def _parse_init_args(argv):
    opts = {
        "clients": [],
        "key": "",
        "keyless": False,
        "force": False,
        "dry_run": False,
        "workspace": False,
        "json": False,
        "help": False,
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            opts["help"] = True
        elif a == "--dry-run":
            opts["dry_run"] = True
        elif a == "--force":
            opts["force"] = True
        elif a == "--keyless":
            opts["keyless"] = True
        elif a == "--workspace":
            opts["workspace"] = True
        elif a == "--json":
            opts["json"] = True
        elif a == "--key" or a.startswith("--key="):
            if "=" in a:
                val = a.split("=", 1)[1]
            else:
                i += 1
                val = argv[i] if i < len(argv) else ""
            if not val.strip():
                raise ValueError("--key requires a value (e.g. --key wv_live_...).")
            opts["key"] = val.strip()
        elif a in ("--client", "--clients") or a.startswith("--client=") or a.startswith("--clients="):
            if "=" in a:
                val = a.split("=", 1)[1]
            else:
                i += 1
                val = argv[i] if i < len(argv) else ""
            if not val.strip():
                raise ValueError("--client requires one or more tool names.")
            for name in val.split(","):
                cleaned = name.strip().lower()
                if cleaned:
                    opts["clients"].append(cleaned)
        else:
            raise ValueError(f'Unknown option "{a}". Run `wikivectors init --help` for options.')
        i += 1
    return opts


def _write_text(file_path, text):
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(file_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _strip_jsonc(raw):
    no_comments = []
    in_string = False
    escaped = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if in_string:
            no_comments.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            no_comments.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
        else:
            no_comments.append(ch)
            i += 1

    cleaned = "".join(no_comments)
    out = []
    in_string = False
    escaped = False
    i = 0
    m = len(cleaned)
    while i < m:
        ch = cleaned[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
        elif ch == ",":
            j = i + 1
            while j < m and cleaned[j].isspace():
                j += 1
            if j < m and cleaned[j] in ("}", "]"):
                i += 1
                continue
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _merge_json_config(file_path, server_path, entry, force=False, dry_run=False):
    cfg = {}
    exists = os.path.exists(file_path)
    if exists:
        raw = Path(file_path).read_text(encoding="utf-8").strip()
        if raw:
            try:
                cfg = json.loads(raw)
            except json.JSONDecodeError as exc:
                try:
                    cfg = json.loads(_strip_jsonc(raw))
                except json.JSONDecodeError:
                    return {"status": "error", "reason": f"Invalid JSON in {file_path}: {exc}"}
            if not isinstance(cfg, dict):
                return {"status": "error", "reason": f"{file_path} does not contain a JSON object."}

    parent = cfg
    for k in server_path[:-1]:
        if k in parent and not isinstance(parent[k], dict):
            return {"status": "error", "reason": f'{file_path} has a non-object "{k}" field.'}
        if k not in parent:
            parent[k] = {}
        parent = parent[k]

    leaf_key = server_path[-1]
    if leaf_key in parent and not isinstance(parent[leaf_key], dict):
        return {"status": "error", "reason": f'{file_path} has a non-object "{leaf_key}" field.'}

    servers = parent.get(leaf_key) if isinstance(parent.get(leaf_key), dict) else {}
    if "wikivectors" in servers and not force:
        return {"status": "skipped", "reason": "already configured (use --force to replace)"}
    if dry_run:
        return {
            "status": "would_configure",
            "reason": "would update existing file" if exists else "would create file",
        }

    merged = dict(servers)
    merged["wikivectors"] = entry
    parent[leaf_key] = merged
    _write_text(file_path, json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    return {"status": "configured"}


def _line_indent(line):
    return len(line) - len(line.lstrip(" \t"))


def _is_blank_or_comment(line):
    stripped = line.strip()
    return stripped == "" or stripped.startswith("#")


def _merge_yaml_server_config(file_path, section_key, entry_lines, force=False, dry_run=False):
    exists = os.path.exists(file_path)
    raw = Path(file_path).read_text(encoding="utf-8").replace("\r\n", "\n") if exists else ""
    lines = [] if raw == "" else raw.removesuffix("\n").split("\n")

    sec_re = re.compile(rf"^{re.escape(section_key)}\s*:(.*)$")
    sec_idx = -1
    inline_val = ""
    for i, line in enumerate(lines):
        m = sec_re.match(line)
        if m:
            sec_idx = i
            inline_val = re.sub(r"#.*$", "", m.group(1)).strip()
            break

    def fmt_entry(indent):
        pad = " " * indent
        return [pad + item for item in entry_lines]

    if sec_idx == -1:
        if dry_run:
            return {
                "status": "would_configure",
                "reason": "would update existing file" if exists else "would create file",
            }
        block = [f"{section_key}:", *fmt_entry(2)]
        if lines:
            sep = [] if lines[-1].strip() == "" else [""]
            out_lines = [*lines, *sep, *block]
        else:
            out_lines = block
        _write_text(file_path, "\n".join(out_lines) + "\n")
        return {"status": "configured"}

    if inline_val not in ("", "{}", "null", "~"):
        return {
            "status": "error",
            "reason": f"Inline {section_key} value in {file_path} is not a YAML block mapping.",
        }

    sec_end = len(lines)
    for i in range(sec_idx + 1, len(lines)):
        if not _is_blank_or_comment(lines[i]) and _line_indent(lines[i]) == 0:
            sec_end = i
            break

    child_indent = None
    for i in range(sec_idx + 1, sec_end):
        if not _is_blank_or_comment(lines[i]):
            ind = _line_indent(lines[i])
            if ind > 0 and (child_indent is None or ind < child_indent):
                child_indent = ind
    indent = 2 if child_indent is None else child_indent

    entry_start = -1
    for i in range(sec_idx + 1, sec_end):
        if (
            not _is_blank_or_comment(lines[i])
            and _line_indent(lines[i]) == indent
            and re.match(r"^\s*wikivectors\s*:", lines[i])
        ):
            entry_start = i
            break

    if entry_start != -1:
        if not force:
            return {"status": "skipped", "reason": "already configured (use --force to replace)"}
        if dry_run:
            return {"status": "would_configure", "reason": "would update existing file"}
        entry_end = sec_end
        for i in range(entry_start + 1, sec_end):
            if not _is_blank_or_comment(lines[i]) and _line_indent(lines[i]) <= indent:
                entry_end = i
                break
        while entry_end > entry_start + 1 and lines[entry_end - 1].strip() == "":
            entry_end -= 1
        next_lines = [*lines[:entry_start], *fmt_entry(indent), *lines[entry_end:]]
        _write_text(file_path, "\n".join(next_lines) + "\n")
        return {"status": "configured"}

    if dry_run:
        return {"status": "would_configure", "reason": "would update existing file"}

    next_lines = list(lines)
    if inline_val != "":
        next_lines[sec_idx] = f"{section_key}:"
    insert_at = sec_idx + 1
    for i in range(sec_end - 1, sec_idx, -1):
        if next_lines[i].strip() != "":
            insert_at = i + 1
            break
    next_lines[insert_at:insert_at] = fmt_entry(indent)
    _write_text(file_path, "\n".join(next_lines) + "\n")
    return {"status": "configured"}


def _merge_toml_config(file_path, section, force=False, dry_run=False):
    exists = os.path.exists(file_path)
    existing = Path(file_path).read_text(encoding="utf-8").replace("\r\n", "\n") if exists else ""
    has_section = bool(re.search(r"^\s*\[mcp_servers\.wikivectors\]\s*$", existing, re.MULTILINE))
    if has_section and not force:
        return {"status": "skipped", "reason": "already configured (use --force to replace)"}
    if dry_run:
        return {
            "status": "would_configure",
            "reason": "would update existing file" if existing else "would create file",
        }
    if has_section:
        replacement = section.rstrip() + "\n"
        next_text = re.sub(
            r"^\s*\[mcp_servers\.wikivectors\][\s\S]*?(?=^\s*\[|\Z)",
            lambda m: replacement + ("\n" if m.group(0).endswith("\n\n") else ""),
            existing,
            count=1,
            flags=re.MULTILINE,
        )
    else:
        prefix = existing.rstrip()
        next_text = f"{prefix}\n\n{section}" if prefix else section
    _write_text(file_path, next_text)
    return {"status": "configured"}


def run_init(argv, env=None, cwd=None, platform=None, stdout=None, stderr=None):
    """Run `wikivectors init`. Returns exit code: 0 ok, 1 write/parse error, 2 bad usage."""
    env = os.environ if env is None else env
    cwd = os.getcwd() if cwd is None else cwd
    platform = sys.platform if platform is None else platform
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr

    try:
        opts = _parse_init_args(argv)
    except ValueError as exc:
        stderr.write(f"wikivectors init: {exc}\n")
        return 2

    if opts["help"]:
        stdout.write(INIT_HELP)
        return 0
    if opts["key"] and opts["keyless"]:
        stderr.write("wikivectors init: pick either --key or --keyless, not both.\n")
        return 2
    for cid in opts["clients"]:
        if cid not in CLIENT_BY_ID:
            supported = ", ".join(c["id"] for c in CLIENTS)
            stderr.write(f'wikivectors init: unknown client "{cid}". Supported: {supported}\n')
            return 2

    home = env.get("HOME") or env.get("USERPROFILE") or str(Path.home())
    ctx = {
        "home": home,
        "app_data": env.get("APPDATA", ""),
        "xdg_config": env.get("XDG_CONFIG_HOME", ""),
        "codex_home": env.get("CODEX_HOME", ""),
        "copilot_home": env.get("COPILOT_HOME", ""),
        "pi_agent_dir": env.get("PI_CODING_AGENT_DIR", ""),
        "openclaw_state_dir": env.get("OPENCLAW_STATE_DIR", ""),
        "openclaw_config": env.get("OPENCLAW_CONFIG_PATH", ""),
        "hermes_home": env.get("HERMES_HOME", ""),
        "goose_config_dir": env.get("GOOSE_CONFIG_DIR", ""),
        "cline_settings_path": env.get("CLINE_MCP_SETTINGS_PATH", ""),
        "cwd": cwd,
        "platform": platform,
        "workspace": opts["workspace"],
    }
    base = (env.get("WIKIVECTORS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    mode = "keyless" if opts["keyless"] else ("key" if opts["key"] else "oauth")

    if opts["clients"]:
        seen = set()
        selected = []
        for cid in opts["clients"]:
            if cid not in seen:
                seen.add(cid)
                selected.append(CLIENT_BY_ID[cid])
    else:
        selected = [c for c in CLIENTS if c["detect"](ctx)]

    results = []
    had_error = False
    for client in selected:
        file_path = client["config_path"](ctx)
        fmt = client["format"]
        if fmt == "toml":
            outcome = _merge_toml_config(
                file_path,
                client["build_toml"](mode, opts["key"], base),
                force=opts["force"],
                dry_run=opts["dry_run"],
            )
        elif fmt == "yaml":
            outcome = _merge_yaml_server_config(
                file_path,
                client["section_key"],
                client["build_yaml_lines"](mode, opts["key"], base),
                force=opts["force"],
                dry_run=opts["dry_run"],
            )
        else:
            outcome = _merge_json_config(
                file_path,
                client["server_path"],
                client["build_entry"](mode, opts["key"], base),
                force=opts["force"],
                dry_run=opts["dry_run"],
            )
        if outcome["status"] == "error":
            had_error = True
        item = {
            "client": client["id"],
            "name": client["name"],
            "path": file_path,
            "mode": mode,
            "status": outcome["status"],
            "nextStep": client["next_step"](mode),
        }
        if outcome.get("reason"):
            item["reason"] = outcome["reason"]
        results.append(item)

    if opts["json"]:
        stdout.write(json.dumps({"mode": mode, "dryRun": opts["dry_run"], "results": results}, indent=2) + "\n")
        return 1 if had_error else 0

    if not selected:
        supported = ", ".join(c["id"] for c in CLIENTS)
        stdout.write(
            "No supported AI tool config directories were detected automatically.\n"
            f"Specify one or more with --client ({supported}):\n"
            "  uvx wikivectors init --client cursor,claude-code\n"
        )
        return 0

    if opts["dry_run"]:
        stdout.write("Dry run — no files written.\n")
    for r in results:
        note = f" ({r['reason']})" if r.get("reason") else ""
        stdout.write(f"{r['status']}: {r['name']} [{r['client']}] -> {r['path']}{note}\n")

    if any(r["status"] == "configured" for r in results) and mode == "oauth":
        stdout.write(
            "\nNext: open your tool and approve the one-time email sign-in link "
            "(1,000 free searches/month, no card).\n"
        )
    return 1 if had_error else 0
