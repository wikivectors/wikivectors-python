"""TDD tests for `wikivectors init` (`uvx wikivectors init`):
auto-detects installed AI coding tools, writes non-destructive MCP configs
(OAuth /mcp/connect by default, or --key / --keyless) across all 14 tools,
supports --dry-run, --client, --force, --workspace, and --json, and never
echoes raw API keys.
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from wikivectors import cli

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


class Sandbox:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="wv-py-init-")
        self.base = Path(self._tmp.name)
        self.home = self.base / "home"
        self.app_data = self.base / "appdata"
        self.cwd = self.base / "workspace"
        self.home.mkdir(parents=True, exist_ok=True)
        self.app_data.mkdir(parents=True, exist_ok=True)
        self.cwd.mkdir(parents=True, exist_ok=True)

    def env(self, **extra):
        e = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(self.home),
            "USERPROFILE": str(self.home),
            "APPDATA": str(self.app_data),
            "XDG_CONFIG_HOME": str(self.home / ".config"),
            "CODEX_HOME": str(self.home / ".codex"),
            "COPILOT_HOME": str(self.home / ".copilot"),
            "PI_CODING_AGENT_DIR": str(self.home / ".pi" / "agent"),
            "OPENCLAW_STATE_DIR": str(self.home / ".openclaw"),
            "HERMES_HOME": str(self.home / ".hermes"),
        }
        e.update(extra)
        return e

    def cleanup(self):
        self._tmp.cleanup()


def run_init(args, sandbox, **extra_env):
    out, err = io.StringIO(), io.StringIO()
    old_cwd = os.getcwd()
    try:
        os.chdir(sandbox.cwd)
        code = cli.main(["init", *args], stdout=out, stderr=err, env=sandbox.env(**extra_env))
    finally:
        os.chdir(old_cwd)
    return code, out.getvalue(), err.getvalue()


class InitCommandTest(unittest.TestCase):
    def test_auto_detects_core_tools_and_merges_oauth_non_destructively(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        (sb.home / ".cursor").mkdir(parents=True)
        (sb.home / ".cursor" / "mcp.json").write_text(
            json.dumps({"mcpServers": {"other": {"url": "https://other.example/mcp"}}}, indent=2),
            encoding="utf-8",
        )
        (sb.home / ".claude.json").write_text(
            json.dumps(
                {"theme": "dark", "mcpServers": {"keepme": {"type": "http", "url": "https://keep.example"}}},
                indent=2,
            ),
            encoding="utf-8",
        )
        (sb.home / ".codex").mkdir(parents=True)
        (sb.home / ".codex" / "config.toml").write_text(
            'model = "gpt-5"\n\n[mcp_servers.other]\nurl = "https://other.example/mcp"\n',
            encoding="utf-8",
        )
        (sb.home / ".copilot").mkdir(parents=True)
        (sb.home / ".config" / "opencode").mkdir(parents=True)

        code, out, err = run_init(["--json"], sb)
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report["mode"], "oauth")
        self.assertFalse(report["dryRun"])
        by_id = {x["client"]: x for x in report["results"]}
        for cid in ("cursor", "claude-code", "codex", "copilot-cli", "opencode"):
            self.assertEqual(by_id[cid]["status"], "configured", cid)

        cursor_cfg = json.loads((sb.home / ".cursor" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(cursor_cfg["mcpServers"]["other"], {"url": "https://other.example/mcp"})
        self.assertEqual(cursor_cfg["mcpServers"]["wikivectors"], {"url": "https://wikivectors.com/mcp/connect"})

        claude_cfg = json.loads((sb.home / ".claude.json").read_text(encoding="utf-8"))
        self.assertEqual(claude_cfg["theme"], "dark")
        self.assertEqual(claude_cfg["mcpServers"]["keepme"], {"type": "http", "url": "https://keep.example"})
        self.assertEqual(
            claude_cfg["mcpServers"]["wikivectors"],
            {"type": "http", "url": "https://wikivectors.com/mcp/connect"},
        )

        codex_toml = (sb.home / ".codex" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('model = "gpt-5"', codex_toml)
        self.assertIn("[mcp_servers.other]", codex_toml)
        self.assertIn('[mcp_servers.wikivectors]\nurl = "https://wikivectors.com/mcp/connect"', codex_toml)

        copilot_cfg = json.loads((sb.home / ".copilot" / "mcp-config.json").read_text(encoding="utf-8"))
        self.assertEqual(
            copilot_cfg["mcpServers"]["wikivectors"],
            {"type": "http", "url": "https://wikivectors.com/mcp/connect", "tools": ["*"]},
        )

        oc_cfg = json.loads((sb.home / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
        self.assertEqual(
            oc_cfg["mcp"]["wikivectors"],
            {"type": "remote", "url": "https://wikivectors.com/mcp/connect", "enabled": True},
        )

        # Re-running without --force skips every configured client cleanly.
        code2, out2, err2 = run_init(["--json"], sb)
        self.assertEqual(code2, 0, err2)
        for item in json.loads(out2)["results"]:
            self.assertEqual(item["status"], "skipped", item["client"])

    def test_dry_run_reports_planned_changes_without_writing_files(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        code, out, err = run_init(["--client", "cursor,gemini-cli", "--dry-run"], sb)
        self.assertEqual(code, 0, err)
        self.assertIn("cursor", out.lower())
        self.assertIn("gemini-cli", out.lower())
        self.assertIn("dry run", out.lower())
        self.assertFalse((sb.home / ".cursor" / "mcp.json").exists())
        self.assertFalse((sb.home / ".gemini" / "settings.json").exists())

    def test_key_writes_bearer_auth_and_never_echoes_secret(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        secret = "wv_live_supersecret99999"
        code, out, err = run_init(
            ["--client", "cursor,vscode,claude-desktop,lm-studio,codex,gemini-cli", "--key", secret, "--workspace"],
            sb,
        )
        self.assertEqual(code, 0, err)
        self.assertNotIn(secret, out)
        self.assertNotIn(secret, err)

        vs_cfg = json.loads((sb.cwd / ".vscode" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(
            vs_cfg["servers"]["wikivectors"],
            {"type": "http", "url": "https://wikivectors.com/mcp", "headers": {"Authorization": f"Bearer {secret}"}},
        )

        lm_cfg = json.loads((sb.home / ".lmstudio" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(
            lm_cfg["mcpServers"]["wikivectors"],
            {"url": "https://wikivectors.com/mcp", "headers": {"Authorization": f"Bearer {secret}"}},
        )

        gem_cfg = json.loads((sb.home / ".gemini" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(
            gem_cfg["mcpServers"]["wikivectors"],
            {"httpUrl": "https://wikivectors.com/mcp", "headers": {"Authorization": f"Bearer {secret}"}},
        )

        codex_toml = (sb.home / ".codex" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('bearer_token_env_var = "WIKIVECTORS_KEY"', codex_toml)
        self.assertNotIn(secret, codex_toml)

    def test_env_wikivectors_key_does_not_override_default_oauth_mode(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        code, out, err = run_init(["--client", "cursor", "--json"], sb, WIKIVECTORS_KEY="wv_live_should_not_write")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["mode"], "oauth")
        cfg = json.loads((sb.home / ".cursor" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["mcpServers"]["wikivectors"], {"url": "https://wikivectors.com/mcp/connect"})

    def test_keyless_and_force_overwrite_existing_entries(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        (sb.home / ".cursor").mkdir(parents=True)
        (sb.home / ".cursor" / "mcp.json").write_text(
            json.dumps({"mcpServers": {"wikivectors": {"url": "https://old.example"}}}),
            encoding="utf-8",
        )
        (sb.home / ".codex").mkdir(parents=True)
        (sb.home / ".codex" / "config.toml").write_text(
            '[mcp_servers.wikivectors]\nurl = "https://old.example/mcp"\n\n[mcp_servers.other]\nurl = "https://other.example/mcp"\n',
            encoding="utf-8",
        )

        code, out, err = run_init(
            ["--client", "cursor,opencode,codex", "--keyless", "--force", "--workspace"],
            sb,
        )
        self.assertEqual(code, 0, err)

        cursor_cfg = json.loads((sb.home / ".cursor" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(cursor_cfg["mcpServers"]["wikivectors"], {"command": "npx", "args": ["-y", "wikivectors"]})

        oc_cfg = json.loads((sb.cwd / "opencode.json").read_text(encoding="utf-8"))
        self.assertEqual(
            oc_cfg["mcp"]["wikivectors"],
            {
                "type": "remote",
                "url": "https://wikivectors.com/mcp",
                "oauth": False,
                "headers": {"X-WikiVectors-Keyless": "1"},
                "enabled": True,
            },
        )

        codex_toml = (sb.home / ".codex" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('command = "npx"\nargs = ["-y", "wikivectors"]', codex_toml)
        self.assertIn("[mcp_servers.other]", codex_toml)
        self.assertNotIn("old.example", codex_toml)

    def test_rejects_unknown_client_and_conflicting_flags_with_exit_2(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        code, _, err = run_init(["--client", "not-a-tool"], sb)
        self.assertEqual(code, 2)
        self.assertIn("unknown client", err.lower())
        for expected in ("cursor", "openclaw", "hermes", "pi", "windsurf", "kiro"):
            self.assertIn(expected, err)

        code2, _, err2 = run_init(["--key", "wv_live_abc", "--keyless"], sb)
        self.assertEqual(code2, 2)
        self.assertIn("not both", err2.lower())

    def test_auto_detects_and_merges_pi_openclaw_hermes_windsurf_kiro(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        (sb.home / ".pi" / "agent").mkdir(parents=True)
        (sb.home / ".pi" / "agent" / "mcp.json").write_text(
            json.dumps(
                {
                    "$schema": "https://pi.dev/schemas/mcp.schema.json",
                    "mcpServers": {"other": {"url": "https://other.example/mcp"}},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        (sb.home / ".openclaw").mkdir(parents=True)
        (sb.home / ".openclaw" / "openclaw.json").write_text(
            json.dumps(
                {
                    "gateway": {"mode": "local"},
                    "mcp": {
                        "servers": {
                            "docs": {
                                "url": "https://docs.example/mcp",
                                "transport": "streamable-http",
                                "enabled": True,
                            }
                        }
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        (sb.home / ".hermes").mkdir(parents=True)
        (sb.home / ".hermes" / "config.yaml").write_text(
            "\n".join(
                [
                    "# Hermes config",
                    "model: claude-sonnet",
                    "mcp_servers:",
                    "  existing_tool:",
                    '    url: "https://existing.example/mcp"',
                    "terminal:",
                    "  backend: local",
                    "",
                ]
            ),
            encoding="utf-8",
        )

        (sb.home / ".codeium" / "windsurf").mkdir(parents=True)
        (sb.home / ".codeium" / "windsurf" / "mcp_config.json").write_text(
            json.dumps({"mcpServers": {"keep": {"serverUrl": "https://keep.example/mcp"}}}, indent=2),
            encoding="utf-8",
        )

        (sb.home / ".kiro" / "settings").mkdir(parents=True)
        (sb.home / ".kiro" / "settings" / "mcp.json").write_text(
            json.dumps({"mcpServers": {"keep": {"url": "https://keep.example/mcp"}}}, indent=2),
            encoding="utf-8",
        )

        code, out, err = run_init(["--json"], sb)
        self.assertEqual(code, 0, err)
        by_id = {x["client"]: x for x in json.loads(out)["results"]}
        for cid in ("pi", "openclaw", "hermes", "windsurf", "kiro"):
            self.assertEqual(by_id[cid]["status"], "configured", cid)

        pi_cfg = json.loads((sb.home / ".pi" / "agent" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(pi_cfg["$schema"], "https://pi.dev/schemas/mcp.schema.json")
        self.assertEqual(pi_cfg["mcpServers"]["other"], {"url": "https://other.example/mcp"})
        self.assertEqual(pi_cfg["mcpServers"]["wikivectors"]["url"], "https://wikivectors.com/mcp/connect")

        claw_cfg = json.loads((sb.home / ".openclaw" / "openclaw.json").read_text(encoding="utf-8"))
        self.assertEqual(claw_cfg["gateway"], {"mode": "local"})
        self.assertEqual(
            claw_cfg["mcp"]["servers"]["wikivectors"],
            {
                "url": "https://wikivectors.com/mcp/connect",
                "transport": "streamable-http",
                "auth": "oauth",
                "enabled": True,
            },
        )

        hermes_yaml = (sb.home / ".hermes" / "config.yaml").read_text(encoding="utf-8")
        self.assertIn("# Hermes config", hermes_yaml)
        self.assertIn('  existing_tool:\n    url: "https://existing.example/mcp"', hermes_yaml)
        self.assertIn(
            '  wikivectors:\n    url: "https://wikivectors.com/mcp/connect"\n    auth: "oauth"',
            hermes_yaml,
        )
        self.assertIn("\nterminal:\n  backend: local", hermes_yaml)

        ws_cfg = json.loads((sb.home / ".codeium" / "windsurf" / "mcp_config.json").read_text(encoding="utf-8"))
        self.assertEqual(ws_cfg["mcpServers"]["keep"], {"serverUrl": "https://keep.example/mcp"})
        self.assertEqual(ws_cfg["mcpServers"]["wikivectors"], {"serverUrl": "https://wikivectors.com/mcp/connect"})

        kiro_cfg = json.loads((sb.home / ".kiro" / "settings" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(kiro_cfg["mcpServers"]["keep"], {"url": "https://keep.example/mcp"})
        self.assertEqual(kiro_cfg["mcpServers"]["wikivectors"], {"url": "https://wikivectors.com/mcp/connect"})

        # Re-run skips all 5 cleanly.
        code2, out2, err2 = run_init(["--json"], sb)
        self.assertEqual(code2, 0, err2)
        for item in json.loads(out2)["results"]:
            self.assertEqual(item["status"], "skipped", item["client"])

    def test_key_and_workspace_for_new_clients_and_hermes_yaml_edge_cases(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        secret = "wv_live_secret_py_5clients_42"
        code, out, err = run_init(
            ["--client", "pi,openclaw,hermes,windsurf,kiro", "--key", secret, "--workspace"],
            sb,
        )
        self.assertEqual(code, 0, err)
        self.assertNotIn(secret, out)
        self.assertNotIn(secret, err)

        pi_cfg = json.loads((sb.cwd / ".pi" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(pi_cfg["mcpServers"]["wikivectors"]["headers"], {"Authorization": f"Bearer {secret}"})
        kiro_cfg = json.loads((sb.cwd / ".kiro" / "settings" / "mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(
            kiro_cfg["mcpServers"]["wikivectors"],
            {"url": "https://wikivectors.com/mcp", "headers": {"Authorization": f"Bearer {secret}"}},
        )

        # Hermes YAML edge case 1: empty inline mcp_servers: {}
        cfg_path = sb.home / ".hermes" / "config.yaml"
        cfg_path.write_text("model: gpt-5\nmcp_servers: {}\nterminal:\n  backend: local\n", encoding="utf-8")
        code1, _, err1 = run_init(["--client", "hermes", "--keyless"], sb)
        self.assertEqual(code1, 0, err1)
        self.assertEqual(
            cfg_path.read_text(encoding="utf-8"),
            'model: gpt-5\nmcp_servers:\n  wikivectors:\n    url: "https://wikivectors.com/mcp"\n'
            '    headers:\n      X-WikiVectors-Keyless: "1"\nterminal:\n  backend: local\n',
        )

        # Hermes YAML edge case 2: --force replaces wikivectors between two sibling servers
        cfg_path.write_text(
            "\n".join(
                [
                    "mcp_servers:",
                    "  alpha:",
                    '    url: "https://alpha.example/mcp"',
                    "  wikivectors:",
                    '    url: "https://old.example/mcp"',
                    "    headers:",
                    '      Authorization: "Bearer old"',
                    "  zeta:",
                    '    command: "npx"',
                    "other_section:",
                    "  enabled: true",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        code2, _, err2 = run_init(["--client", "hermes", "--force"], sb)
        self.assertEqual(code2, 0, err2)
        yaml2 = cfg_path.read_text(encoding="utf-8")
        self.assertIn('  alpha:\n    url: "https://alpha.example/mcp"', yaml2)
        self.assertIn('  wikivectors:\n    url: "https://wikivectors.com/mcp/connect"\n    auth: "oauth"', yaml2)
        self.assertIn('  zeta:\n    command: "npx"', yaml2)
        self.assertIn("\nother_section:\n  enabled: true", yaml2)
        self.assertNotIn("old.example", yaml2)

    def test_openclaw_config_path_and_invalid_json_fails_safely(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        custom_path = sb.base / "custom-openclaw.json"
        custom_path.write_text("{ not valid json", encoding="utf-8")
        code, out, _ = run_init(["--client", "openclaw", "--json"], sb, OPENCLAW_CONFIG_PATH=str(custom_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["results"][0]["status"], "error")
        self.assertEqual(custom_path.read_text(encoding="utf-8"), "{ not valid json")

    def test_no_tools_detected_prints_helpful_hint(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        code, out, err = run_init([], sb)
        self.assertEqual(code, 0, err)
        self.assertIn("No supported AI tool config directories", out)
        self.assertIn("wikivectors init --client", out)

    def test_python_m_wikivectors_init_help_and_dry_run(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)
        env = sb.env(PYTHONPATH=SRC, PYTHONIOENCODING="utf-8")
        r = subprocess.run(
            [sys.executable, "-m", "wikivectors", "init", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            cwd=sb.cwd,
            timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("wikivectors init", r.stdout)
        for kw in ("openclaw", "hermes", "goose", "zed", "cline", ".zed/settings.json"):
            self.assertIn(kw, r.stdout)

    def test_auto_detects_goose_zed_and_cline_with_jsonc_and_oauth(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        goose_dir = (
            sb.app_data / "Block" / "goose" / "config"
            if sys.platform == "win32"
            else sb.home / ".config" / "goose"
        )
        goose_dir.mkdir(parents=True)
        goose_cfg = goose_dir / "config.yaml"
        goose_cfg.write_text(
            "GOOSE_PROVIDER: anthropic\nextensions:\n  developer:\n    enabled: true\n    type: builtin\n    name: developer\n",
            encoding="utf-8",
        )

        zed_dir = sb.app_data / "Zed" if sys.platform == "win32" else sb.home / ".config" / "zed"
        zed_dir.mkdir(parents=True)
        zed_cfg = zed_dir / "settings.json"
        zed_cfg.write_text(
            "\n".join(
                [
                    "{",
                    "  // Zed settings with JSONC comments and trailing commas",
                    '  "theme": "One Dark",',
                    '  "docs_url": "https://example.com/keep", /* keep URL intact */',
                    '  "context_servers": {',
                    '    "other": {',
                    '      "url": "https://other.example/mcp",',
                    "    },",
                    "  },",
                    "}",
                ]
            ),
            encoding="utf-8",
        )

        cline_dir = sb.home / ".cline" / "data" / "settings"
        cline_dir.mkdir(parents=True)
        cline_cfg = cline_dir / "cline_mcp_settings.json"
        cline_cfg.write_text(
            json.dumps({"mcpServers": {"existing": {"type": "streamableHttp", "url": "https://existing.example/mcp"}}}, indent=2),
            encoding="utf-8",
        )

        code, out, err = run_init(["--json"], sb)
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(sorted(item["client"] for item in report["results"]), ["cline", "goose", "zed"])
        for item in report["results"]:
            self.assertEqual(item["status"], "configured", item["client"])

        goose_yaml = goose_cfg.read_text(encoding="utf-8")
        self.assertIn("GOOSE_PROVIDER: anthropic\n", goose_yaml)
        self.assertIn("  developer:\n    enabled: true", goose_yaml)
        self.assertIn(
            '  wikivectors:\n    name: WikiVectors\n    type: streamable_http\n    uri: "https://wikivectors.com/mcp/connect"\n    enabled: true\n    timeout: 300',
            goose_yaml,
        )

        zed_data = json.loads(zed_cfg.read_text(encoding="utf-8"))
        self.assertEqual(zed_data["theme"], "One Dark")
        self.assertEqual(zed_data["docs_url"], "https://example.com/keep")
        self.assertEqual(zed_data["context_servers"]["other"], {"url": "https://other.example/mcp"})
        self.assertEqual(zed_data["context_servers"]["wikivectors"], {"url": "https://wikivectors.com/mcp/connect"})

        cline_data = json.loads(cline_cfg.read_text(encoding="utf-8"))
        self.assertEqual(
            cline_data["mcpServers"]["wikivectors"],
            {
                "type": "streamableHttp",
                "url": "https://wikivectors.com/mcp/connect",
                "disabled": False,
                "autoApprove": [],
            },
        )

    def test_key_keyless_workspace_force_and_overrides_for_goose_zed_cline(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        secret = "wv_live_secret_py_gzc_99"
        custom_goose = sb.base / "custom-goose"
        custom_cline = sb.base / "custom-cline" / "cline_mcp_settings.json"

        code, out, err = run_init(
            ["--client", "goose,zed,cline", "--key", secret, "--workspace"],
            sb,
            GOOSE_CONFIG_DIR=str(custom_goose),
            CLINE_MCP_SETTINGS_PATH=str(custom_cline),
        )
        self.assertEqual(code, 0, err)
        self.assertNotIn(secret, out)
        self.assertNotIn(secret, err)

        goose_yaml = (custom_goose / "config.yaml").read_text(encoding="utf-8")
        self.assertEqual(
            goose_yaml,
            "extensions:\n  wikivectors:\n    name: WikiVectors\n    type: streamable_http\n"
            f'    uri: "https://wikivectors.com/mcp"\n    headers:\n      Authorization: "Bearer {secret}"\n'
            "    enabled: true\n    timeout: 300\n",
        )

        zed_ws = json.loads((sb.cwd / ".zed" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(
            zed_ws["context_servers"]["wikivectors"],
            {"url": "https://wikivectors.com/mcp", "headers": {"Authorization": f"Bearer {secret}"}},
        )

        cline_data = json.loads(custom_cline.read_text(encoding="utf-8"))
        self.assertEqual(
            cline_data["mcpServers"]["wikivectors"],
            {
                "type": "streamableHttp",
                "url": "https://wikivectors.com/mcp",
                "headers": {"Authorization": f"Bearer {secret}"},
                "disabled": False,
                "autoApprove": [],
            },
        )

        # --keyless --force replaces all 3 cleanly
        code2, _, err2 = run_init(
            ["--client", "goose,zed,cline", "--keyless", "--workspace", "--force"],
            sb,
            GOOSE_CONFIG_DIR=str(custom_goose),
            CLINE_MCP_SETTINGS_PATH=str(custom_cline),
        )
        self.assertEqual(code2, 0, err2)
        goose_keyless = (custom_goose / "config.yaml").read_text(encoding="utf-8")
        self.assertIn('X-WikiVectors-Keyless: "1"', goose_keyless)
        self.assertNotIn(secret, goose_keyless)

        zed_keyless = json.loads((sb.cwd / ".zed" / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(
            zed_keyless["context_servers"]["wikivectors"],
            {"url": "https://wikivectors.com/mcp", "headers": {"X-WikiVectors-Keyless": "1"}},
        )

        cline_keyless = json.loads(custom_cline.read_text(encoding="utf-8"))
        self.assertEqual(
            cline_keyless["mcpServers"]["wikivectors"],
            {
                "type": "streamableHttp",
                "url": "https://wikivectors.com/mcp",
                "headers": {"X-WikiVectors-Keyless": "1"},
                "disabled": False,
                "autoApprove": [],
            },
        )

    def test_detects_vscode_cline_global_storage(self):
        sb = Sandbox()
        self.addCleanup(sb.cleanup)

        if sys.platform == "win32":
            vs_dir = sb.app_data / "Code" / "User" / "globalStorage" / "saoudrizwan.claude-dev" / "settings"
        elif sys.platform == "darwin":
            vs_dir = sb.home / "Library" / "Application Support" / "Code" / "User" / "globalStorage" / "saoudrizwan.claude-dev" / "settings"
        else:
            vs_dir = sb.home / ".config" / "Code" / "User" / "globalStorage" / "saoudrizwan.claude-dev" / "settings"
        vs_dir.mkdir(parents=True)

        code, out, err = run_init(["--json"], sb)
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(len(report["results"]), 1)
        self.assertEqual(report["results"][0]["client"], "cline")
        self.assertEqual(report["results"][0]["path"], str(vs_dir / "cline_mcp_settings.json"))
        self.assertEqual(report["results"][0]["status"], "configured")


if __name__ == "__main__":
    unittest.main()
