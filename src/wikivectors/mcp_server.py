"""Zero-dependency Python stdio MCP server (`wikivectors mcp` / `uvx wikivectors mcp`).

Forwards one JSON-RPC 2.0 line at a time over stdin/stdout to
https://wikivectors.com/mcp with full MCP 2026-07-28 and 2025-11-25 support.
Works with WIKIVECTORS_KEY, WIKIVECTORS_API_KEY, --key, or keyless free tries
(search_wikipedia and get_pages, 500 an hour).
"""

import json
import os
import re
import socket
import sys
import urllib.error
import urllib.request

from .client import DEFAULT_BASE_URL, _clean_api_key, _net_why

MCP_HELP = """WikiVectors stdio MCP server (Python, zero dependencies).

  uvx wikivectors mcp
  wikivectors mcp [--key <key>]

Options:
  --key <key>   API key (default: WIKIVECTORS_KEY, or WIKIVECTORS_API_KEY)
  -h, --help    Show this help

Reads JSON-RPC 2.0 lines on stdin and forwards them to https://wikivectors.com/mcp.
With no key, search_wikipedia and get_pages still work as free tries (500 an hour).
Free key (1,000 searches/month): https://wikivectors.com/account
Docs: https://wikivectors.com/docs/mcp
"""


def _utf8(stream):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    return stream


def _parse_args(argv):
    key = ""
    words = []
    show_help = False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            show_help = True
        elif a == "--key" and i + 1 < len(argv):
            key = argv[i + 1]
            i += 1
        elif a.startswith("--key="):
            key = a.split("=", 1)[1]
        elif a != "--":
            words.append(a)
        i += 1
    return show_help, key, words


def _resolve_key(flag_key, env):
    k = _clean_api_key(flag_key)
    if k:
        return k, "--key"
    k = _clean_api_key(env.get("WIKIVECTORS_KEY", ""))
    if k:
        return k, "WIKIVECTORS_KEY"
    k = _clean_api_key(env.get("WIKIVECTORS_API_KEY", ""))
    if k:
        return k, "WIKIVECTORS_API_KEY"
    return "", "WIKIVECTORS_KEY"


def _bad_key_message(key, key_env, raw_why):
    why = re.sub(r"\s*Check or make a key at \S+", "", raw_why or "", flags=re.IGNORECASE).strip()
    source = "the --key flag" if key_env == "--key" else f"The key in {key_env}"
    msg = source + " was not accepted" + (": " + why.rstrip(".!") + "." if why else ".")
    if not key.startswith("wv_live_"):
        msg += " It does not start with wv_live_, so it may be another service's key."
    msg += (
        " Copy your key again from https://wikivectors.com/account (free key, 1,000 searches a month)"
        " into this MCP server's env in your app's settings,"
        " or call the get_key tool with your email to get one by email."
    )
    if key_env == "--key":
        msg += " Omit --key to use free tries (search and page lookup, 500 an hour)."
    else:
        msg += f" Remove {key_env} to use free tries (search and page lookup, 500 an hour)."
    return msg


def _meta_proto(msg):
    params = msg.get("params") if isinstance(msg, dict) else None
    meta = params.get("_meta") if isinstance(params, dict) else None
    val = meta.get("io.modelcontextprotocol/protocolVersion") if isinstance(meta, dict) else None
    return val.strip() if isinstance(val, str) else ""


def _write_json(stdout, payload):
    stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stdout.flush()


def _fail(stdout, req_id, code, message):
    _write_json(stdout, {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def run_mcp(argv=None, env=None, stdin=None, stdout=None, stderr=None):
    """Run the stdio MCP bridge. Returns exit code 0 on clean EOF or --help."""
    argv = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if env is None else env
    stdin = sys.stdin if stdin is None else stdin
    stdout = _utf8(stdout or sys.stdout)
    stderr = _utf8(stderr or sys.stderr)

    show_help, flag_key, extra_words = _parse_args(argv)
    if show_help:
        stdout.write(MCP_HELP)
        stdout.flush()
        return 0

    from . import __version__

    key, key_env = _resolve_key(flag_key, env)
    url = (env.get("WIKIVECTORS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/") + "/mcp"

    assume_tty = env.get("WIKIVECTORS_ASSUME_TTY") == "1"
    is_tty = assume_tty or (hasattr(stdin, "isatty") and stdin.isatty())
    if extra_words:
        stderr.write(
            f'wikivectors mcp: ignored the words "{" ".join(extra_words)}" (it takes none). Serving MCP on stdin.\n'
        )
        stderr.flush()
    elif is_tty:
        stderr.write(
            "WikiVectors MCP server: waiting for an MCP app on stdin (Ctrl+C to quit)."
            " Setup: uvx wikivectors init or uvx wikivectors mcp --help\n"
        )
        stderr.flush()
        if assume_tty:
            return 0

    protocol_version = ""
    ua = f"wikivectors-mcp-python/{__version__}"

    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            _fail(stdout, None, -32700, "Expected one JSON-RPC 2.0 message per line.")
            continue
        if not isinstance(msg, dict):
            _fail(stdout, None, -32700, "Expected one JSON-RPC 2.0 message per line.")
            continue

        has_id = "id" in msg
        req_id = msg.get("id")
        method = msg.get("method")

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": ua,
        }
        proto = _meta_proto(msg) or (protocol_version if method != "initialize" else "")
        if proto:
            headers["MCP-Protocol-Version"] = proto
        if key:
            headers["Authorization"] = f"Bearer {key}"
        else:
            headers["X-WikiVectors-Keyless"] = "1"

        req = urllib.request.Request(url, data=line.encode("utf-8"), headers=headers, method="POST")
        status = 0
        resp_headers = {}
        resp_text = ""
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = resp.status
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                resp_text = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            status = e.code
            resp_headers = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
            resp_text = e.read().decode("utf-8", "replace")
            e.close()
        except (urllib.error.URLError, OSError) as e:
            if has_id:
                reason = getattr(e, "reason", e)
                connecting = isinstance(e, urllib.error.URLError)
                if isinstance(reason, (TimeoutError, socket.timeout)) and not connecting:
                    net_msg = "no answer in 120 seconds. Try again in a minute."
                else:
                    net_msg = (
                        f"{_net_why(reason)}. Check this computer's internet connection, proxy or firewall,"
                        " then try again. Status: https://wikivectors.com/health"
                    )
                _fail(stdout, req_id, -32603, f"Could not reach {url}: {net_msg}")
            continue

        body = None
        if resp_text:
            try:
                body = json.loads(resp_text)
            except ValueError:
                body = None

        if method == "initialize" and 200 <= status < 300:
            hdr_proto = (resp_headers.get("mcp-protocol-version") or "").strip()
            body_proto = ""
            if isinstance(body, dict) and isinstance(body.get("result"), dict):
                pv = body["result"].get("protocolVersion")
                if isinstance(pv, str):
                    body_proto = pv.strip()
            if hdr_proto or body_proto:
                protocol_version = hdr_proto or body_proto

        if not has_id:
            continue

        if status == 401:
            err_obj = body.get("error") if isinstance(body, dict) else None
            raw_why = err_obj.get("message") if isinstance(err_obj, dict) else ""
            _write_json(
                stdout,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"isError": True, "content": [{"type": "text", "text": _bad_key_message(key, key_env, raw_why)}]},
                },
            )
            continue

        if isinstance(body, dict) and body.get("jsonrpc") == "2.0" and ("result" in body or "error" in body):
            _write_json(stdout, body)
            continue

        err_obj = body.get("error") if isinstance(body, dict) else None
        why = (
            (err_obj.get("message") if isinstance(err_obj, dict) else None)
            or resp_text[:200]
            or f"HTTP {status}"
        )
        _fail(stdout, req_id, -32603, f"WikiVectors answered {status}: {why}")

    return 0


def main(argv=None):
    """Console entry point for `wikivectors-mcp`."""
    return run_mcp(argv=argv)


if __name__ == "__main__":
    sys.exit(main())
