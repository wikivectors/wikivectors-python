"""The `wikivectors` command: search Wikipedia from a terminal.

    uvx wikivectors "who designed the Eiffel Tower"
    wikivectors answer "who won the 2026 FIFA World Cup"
    wikivectors page "Ada Lovelace"
    wikivectors facts Tokyo
    wikivectors tables "List of tallest buildings"

With no key, search and page still work: free tries, 500 an hour. Set
WIKIVECTORS_KEY (free key, 1,000 searches a month) for everything else.
"""

import argparse
import concurrent.futures
import contextlib
import io
import json
import os
import re
import sys
import urllib.parse

from . import __version__
from .client import DEFAULT_BASE_URL, WikiVectors, WikiVectorsError, _call, _clean_api_key, _env_key
from .init import run_init
from .mcp_server import run_mcp

COMMANDS = ("search", "answer", "page", "facts", "tables", "init", "mcp")
GET_KEY = "Get a free key (1,000 searches a month) at https://wikivectors.com/account, then set WIKIVECTORS_KEY."
NO_KEY_NOTE = "(No key: free tries, 500 an hour. " + GET_KEY + ")"


class NeedsKey(Exception):
    pass


CSV = object()  # _run's "show" for tables --csv: print the CSV as is


def main(argv=None, stdout=None, stderr=None, env=None, stdin=None):
    """Run the command. Returns the exit code: 0 ok, 1 the API said no, 2 bad usage."""
    argv = list(sys.argv[1:] if argv is None else argv)
    stdout = stdout or _utf8(sys.stdout)
    stderr = stderr or _utf8(sys.stderr)
    env = os.environ if env is None else env

    # --key and --json belong to each command, but people put them first:
    # `wikivectors --key X answer ...`. Move them after the command word.
    front = []
    while argv:
        if argv[0] in ("--json", "--quiet") or argv[0].startswith("--key="):
            front.append(argv.pop(0))
        elif argv[0] == "--key" and len(argv) > 1:
            front += [argv.pop(0), argv.pop(0)]
        else:
            break
    first = argv[0] if argv else ""
    bare = bool(argv) and argv[0] not in COMMANDS and not argv[0].startswith("-")
    if bare:
        argv.insert(0, "search")  # wikivectors "a question" means search
    if argv and argv[0] in COMMANDS:
        argv[1:1] = front
    else:
        argv = front + argv  # nothing to move them after: let argparse say what's wrong
    if argv and argv[0] == "init":
        return run_init(argv[1:], env=env, stdout=stdout, stderr=stderr)
    if argv and argv[0] == "mcp":
        return run_mcp(argv[1:], env=env, stdin=stdin, stdout=stdout, stderr=stderr)
    parser = _parser()
    if not argv:
        parser.print_help(stdout)
        return 2
    errbuf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(errbuf):
            args = parser.parse_args(argv)
    except SystemExit as e:
        code = int(e.code or 0)
        note = ""
        if code == 2:
            note = _usage_note(first, argv, bare)
            if not note and argv[0] in COMMANDS:
                note = _command_error(parser, argv, errbuf.getvalue())
        print(note, file=stderr) if note else stderr.write(errbuf.getvalue())
        return code
    stderr.write(errbuf.getvalue())

    key = _clean_api_key(args.key) or _env_key(env)
    base = (env.get("WIKIVECTORS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    queries = _search_queries(args) if args.cmd == "search" else None
    text = (queries[0] if queries else " ".join(args.words).strip())
    hint = _command_hint(args.words) if bare else ""
    if args.cmd == "search" and len(queries) > 5:
        print(f"wikivectors search: at most 5 queries at once (got {len(queries)}).", file=stderr)
        return 2
    if not text:
        print(_say_what(args.cmd), file=stderr)
        return 2
    try:
        data, show = _run(args, text, key, base, queries=queries)
    except NeedsKey as e:
        print(f"wikivectors {args.cmd}{e} needs a key. {GET_KEY}", file=stderr)
        return 2
    except WikiVectorsError as e:
        print(f"wikivectors: {_cli_message(e, text)}", file=stderr)
        return 1
    except OSError as e:
        print(f"wikivectors: can't reach {base}: {e}", file=stderr)
        return 1

    if show is CSV:
        # Bytes as sent (CRLF rows), so > file.csv is a clean CSV on Windows too.
        buf = getattr(stdout, "buffer", None)
        if buf is not None:
            stdout.flush()
            buf.write(data["csv"].encode("utf-8"))
            buf.flush()
        else:
            stdout.write(data["csv"])
        if data.get("attribution"):
            print(f"Source: {data['attribution']}", file=stderr)
        return 0
    if show is _show_pages and data and not any(p.get("found", True) for p in data):
        # Nothing found: an error, so `wikivectors page X && ...` stops here.
        print(f"{_show_pages(data)} {_try_search(text)}", file=stderr)
        return 1
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2), file=stdout)
    else:
        print(show(data).rstrip(), file=stdout)
    if not key and not args.quiet:
        stdout.flush()
        print(NO_KEY_NOTE, file=stderr)
    if hint:
        stdout.flush()
        print(hint, file=stderr)
    return 0


# API calls the command line does not have: name the SDK call instead of
# quietly searching for "similar Ada Lovelace".
API_ONLY = ("similar", "identify", "titles", "changes", "checks", "watches")


WHAT = {"search": "QUESTION", "answer": "QUESTION", "page": "TITLE", "facts": "TITLE", "tables": "TITLE", "init": ""}
COMMAND_LIST = "Commands: " + ", ".join(COMMANDS) + "."


def _not_a_command(word, rest="", lead="The command line has no {w} command: in"):
    """What to say when `word` looks like a command we don't have ("" if it doesn't)."""
    import difflib

    low = word.lower()
    if " " in word:
        return ""
    if low in API_ONLY:
        return (lead.format(w=low) + f" Python use wv.{low}(...), "
                f"see https://wikivectors.com/docs#{low}")
    close = difflib.get_close_matches(low, COMMANDS, n=1, cutoff=0.8)
    if close:
        if close[0] == "init":
            return "Did you mean: wikivectors init"
        return f"Did you mean: wikivectors {close[0]} " + (f'"{rest}"' if rest else WHAT[close[0]])
    return ""


def _command_hint(words):
    """A note for `wikivectors serch x` or `wikivectors similar X`, which run as a search."""
    rest = " ".join(words[1:]).strip()
    note = _not_a_command(words[0], rest)
    if not note:
        return ""
    return f'(Searched for "{" ".join(words).strip()}". {note})'


def _usage_note(first, argv, bare):
    """A plain error for usage argparse would explain badly ("" = keep argparse's)."""
    if bare:
        note = _not_a_command(first, lead="In")
        if note:
            return f'wikivectors: there is no "{first}" command. {note}. {COMMAND_LIST}'
        return ""
    if first.startswith("-") and first not in ("-h", "--help", "--version"):
        opts = argv[argv.index(first):]
        words = [a for a in opts[1:] if not a.startswith("-")]
        example = 'wikivectors search -n 3 "who designed the Eiffel Tower"'
        if first in ("-n", "--limit", "--max-age-days") and len(words) >= 2:
            example = f'wikivectors search {first} {words[0]} "{" ".join(words[1:])}"'
        return (f"wikivectors: unknown option {first}. Options go after the command, e.g. {example}. "
                f"{COMMAND_LIST} See wikivectors --help.")
    return ""


EXAMPLE = {
    "search": '"who designed the Eiffel Tower"', "answer": '"who designed the Eiffel Tower"',
    "page": '"Ada Lovelace"', "facts": "Tokyo", "tables": '"List of tallest buildings"',
}


def _say_what(cmd):
    what = "what to look for" if WHAT[cmd] == "QUESTION" else "which page"
    return f"wikivectors {cmd}: say {what}, e.g. wikivectors {cmd} {EXAMPLE[cmd]}"


def _options(sub):
    """{option string: takes a value} for one command, without -h/--help."""
    out = {}
    for a in sub._actions:
        for o in a.option_strings:
            if o not in ("-h", "--help"):
                out[o] = a.nargs != 0
    return out


def _command_error(parser, argv, err):
    """A plain error for a mistake inside a command ("" = keep argparse's)."""
    import difflib

    cmd = argv[0]
    help_ = f"See wikivectors {cmd} --help."
    if "arguments are required" in err:
        return _say_what(cmd)
    m = re.search(r"unrecognized arguments: (.*)", err)
    if not m:
        m = re.search(r"error: (.*)", err)
        return f"wikivectors {cmd}: {m.group(1).strip()}. {help_}" if m else ""
    bad = next((t for t in m.group(1).split() if t.startswith("-")), "")
    if not bad:
        return ""
    name = bad.split("=", 1)[0]
    mine = _options(parser.commands[cmd])
    # The words of the question or title, for an example line.
    words, skip = [], False
    for t in argv[1:]:
        if skip:
            skip = False
        elif t.startswith("-"):
            skip = "=" not in t and mine.get(t, False)
        else:
            words.append(t)
    text = " ".join(words)
    head = f"wikivectors {cmd}: no option {name}."
    fixed = name.replace("_", "-")
    if fixed != name and fixed in mine:
        return f"{head} Did you mean {fixed}? {help_}"
    for other, sub in parser.commands.items():
        theirs = _options(sub)
        if other != cmd and fixed in theirs and fixed not in mine:
            i = argv.index(bad)
            val = ""
            if theirs[fixed] and "=" not in bad and i + 1 < len(argv):
                val = " " + argv[i + 1]  # `page Tokyo -n 3`: 3 is -n's, not the title's
                text = " ".join(t for j, t in enumerate(argv[1:], 1) if t in words and j != i + 1)
            return f'{head} {fixed} is for {other}: wikivectors {other} "{text}" {fixed}{val}'
    close = difflib.get_close_matches(fixed, [o for o in mine if o.startswith("--")], n=1, cutoff=0.6)
    if close:
        return f"{head} Did you mean {close[0]}? {help_}"
    listed = ", ".join(sorted((o + (" " + o.lstrip("-").upper().replace("-", "_") if v else "")
                               for o, v in mine.items() if o.startswith("--")), key=lambda s: s.lstrip("-")))
    return f"{head} {cmd} options: {listed}. {help_}"


def _search_queries(args):
    """Resolve 1-5 search queries from -q/--query flags or quoted multi-word phrases."""
    out = [q.strip() for q in (getattr(args, "queries", None) or []) if q and q.strip()]
    words = [w for w in (args.words or []) if w]
    if words:
        if not out and len(words) >= 2 and all(any(ch.isspace() for ch in w.strip()) for w in words):
            out.extend(w.strip() for w in words if w.strip())
        else:
            joined = " ".join(words).strip()
            if joined:
                out.append(joined)
    return out


def _run_one_search(args, query, key, base):
    if not key:
        a = {"query": query}
        if args.limit is not None:
            a["limit"] = args.limit
        if args.max_age_days is not None:
            a["max_age_days"] = args.max_age_days
        return _keyless(base, "search_wikipedia", a)["results"]
    wv = WikiVectors(api_key=key, base_url=base)
    return wv.search(query, limit=args.limit, max_age_days=args.max_age_days)


def _run(args, text, key, base, queries=None):
    """Make the call. Returns (the API's JSON, a function that turns it into text)."""
    if args.cmd == "search":
        qs = queries if queries is not None else [text]
        if len(qs) == 1:
            return _run_one_search(args, qs[0], key, base), _show_search
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(qs)) as pool:
            futs = [pool.submit(_run_one_search, args, q, key, base) for q in qs]
            batches = [{"query": q, "results": f.result()} for q, f in zip(qs, futs)]
        return batches, _show_multi_search
    if not key:
        if args.cmd in ("answer", "facts", "tables"):
            raise NeedsKey("")
        if args.cmd == "page" and args.full:
            raise NeedsKey(" --full")
        return _keyless(base, "get_pages", {"titles": [text]})["pages"], _show_pages

    wv = WikiVectors(api_key=key, base_url=base)
    if args.cmd == "answer":
        return wv.answer(text), _show_answer
    if args.cmd == "page":
        return wv.pages(text, full=args.full), _show_pages
    if args.cmd == "tables":
        if args.csv:
            return wv.table_csv(text, table=args.table or 1), CSV
        return wv.tables(text, table=args.table), lambda t: _show_tables(t, args.rows)
    return wv.facts(text, as_of=args.as_of), _show_facts


def _try_search(text):
    return f'Find it with: wikivectors search "{text}"'


def _cli_message(e, text):
    """The API's message, with its API words (/v1/search, table=N) said the terminal's way."""
    msg = e.message
    if e.code == "page_not_found":
        msg = msg.split(" Check the spelling")[0] + f" Check the spelling. {_try_search(text)}"
    elif e.code == "table_not_found":
        msg = re.sub(r"\btable=(\d+)", r"--table \1", msg).replace("leave table out", "leave --table out")
    return msg


def _keyless(base, tool, arguments):
    """One keyless call through /mcp, as the npx launcher makes it. Returns the tool's JSON."""
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    _, res = _call("POST", base + "/mcp", body, 30, headers={"X-WikiVectors-Keyless": "1"})
    if (res or {}).get("error"):
        raise WikiVectorsError(400, "mcp_error", res["error"].get("message", "The call failed."))
    result = res.get("result") or {}
    if result.get("isError") or "structuredContent" not in result:
        msg = " ".join(c.get("text", "") for c in result.get("content") or []) or "The call failed."
        raise WikiVectorsError(429 if "free tries" in msg else 400, "keyless", msg)
    return result["structuredContent"]


# --- text output ----------------------------------------------------------


def _where(x):
    s = x.get("title", "")
    if x.get("description"):
        s += f" ({x['description']})"
    if x.get("section"):
        s += f" › {x['section']}"
    return s


def _source(x):
    link = x.get("permalink") or x.get("url") or ""
    notes = []
    if x.get("revised_at"):
        notes.append("edited " + x["revised_at"][:10])
    if x.get("license"):
        notes.append(x["license"])
    return f"{link} ({', '.join(notes)})" if notes else link


def _show_search(results):
    if not results:
        return "No paragraphs found."
    return "\n\n".join(f"[{i}] {_where(x)}\n{x.get('text', '')}\n{_source(x)}" for i, x in enumerate(results, 1))


def _show_multi_search(batches):
    return "\n\n".join(f"## {b['query']}\n{_show_search(b['results'])}" for b in batches)


def _show_answer(a):
    if not a.get("answered"):
        out = "No answer."
        if a.get("no_answer_reason"):
            out += " " + a["no_answer_reason"]
    else:
        out = a.get("answer") or ""
        if a.get("detail"):
            out += "\n\n" + a["detail"]
    srcs = a.get("sources") or []
    if srcs:
        out += "\n\nSources:\n" + "\n".join(
            f"[{s.get('ref', i)}] {s.get('title', '')}" + (f" › {s['section']}" if s.get("section") else "") + f"  {_source(s)}"
            for i, s in enumerate(srcs, 1))
    return out


def _show_pages(pages):
    out = []
    for p in pages:
        if not p.get("found", True):
            out.append(f"{p.get('query', '')}: no such page.")
            continue
        head = p.get("title", "")
        if p.get("description"):
            head += f" ({p['description']})"
        parts = [head]
        if p.get("passages"):
            section = None
            for x in p["passages"]:
                if x.get("section") and x["section"] != section:
                    section = x["section"]
                    parts.append(f"\n== {section} ==")
                parts.append(x.get("text", ""))
        else:
            parts.append(p.get("text", ""))
        parts.append(_source(p))
        out.append("\n".join(parts))
    return "\n\n".join(out) or "No pages."


def _show_facts(f):
    if not f.get("found", True):
        return f"{f.get('query', '')}: no such page."
    box = f.get("infobox")
    if not box or not box.get("facts"):
        return f"{f.get('title', '')}: no infobox" + (f" ({f['status']})." if f.get("status") not in (None, "ok") else ".")
    lines = [f.get("title", "")]
    section = None
    for x in box["facts"]:
        s = x.get("section")
        if s != section:
            section = s
            if s:
                lines.append(s)
        pad = "  " if s else ""
        lines.append(f"{pad}{x.get('label', '')}: {x.get('value', '')}")
    lines.append(_source(f))
    return "\n".join(lines)


def _show_tables(t, max_rows=20):
    if not t.get("found", True):
        return f"{t.get('query', '')}: no such page."
    tables = t.get("tables") or []
    if not tables:
        return f"{t.get('title', '')}: no tables" + (f" ({t['status']})." if t.get("status") not in (None, "ok", "none") else ".")
    out = []
    for i, x in enumerate(tables, t.get("table") or 1):
        head = " › ".join(p for p in (x.get("caption"), x.get("section")) if p)
        lines = [f"[{i}] {head}".rstrip()]
        if x.get("columns"):
            lines.append(" | ".join(x["columns"]))
        rows = x.get("rows") or []
        shown = rows if max_rows is None or max_rows < 0 else rows[:max_rows]
        lines += [" | ".join(r) for r in shown]
        total = x.get("rows_total") or len(rows)
        if len(shown) < total:
            lines.append(f"({len(shown):,} of {total:,} rows)")
        out.append("\n".join(lines))
    out.append(_source(t))
    return "\n\n".join(out)


# --- plumbing -------------------------------------------------------------


def _parser():
    p = argparse.ArgumentParser(
        prog="wikivectors",
        description="Fresh English Wikipedia from your terminal: cited paragraphs, answers, pages, infobox facts and tables.",
        epilog='Examples:\n  wikivectors init --dry-run\n  wikivectors search "who designed the Eiffel Tower"\n  wikivectors answer "who won the 2026 FIFA World Cup"\n'
               '  wikivectors page "Ada Lovelace"\n  wikivectors facts Tokyo\n  wikivectors tables "List of tallest buildings"\n\n'
               "No key: search and page work, 500 free tries an hour.\n" + GET_KEY,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"wikivectors {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="{search,answer,page,facts,tables,init,mcp}")

    def cmd(name, help_, what, nargs="+"):
        c = sub.add_parser(name, help=help_, description=help_)
        c.add_argument("words", nargs=nargs, metavar=what)
        c.add_argument("--json", action="store_true", help="print the API's JSON")
        c.add_argument("--key", help="API key (default: WIKIVECTORS_KEY)")
        c.add_argument("--quiet", action="store_true", help="suppress informational notes on stderr")
        return c

    s = cmd("search", "best-matching paragraphs, each with its link and revision (up to 5 queries in parallel)", "QUESTION", nargs="*")
    s.add_argument("-q", "--query", dest="queries", action="append", help="add a query to run in parallel (repeatable, up to 5)")
    s.add_argument("-n", "--limit", type=int, help="how many (1-20; 5 without a key)")
    s.add_argument("--max-age-days", type=int, help="only pages edited in the last N days")
    cmd("answer", "a short answer that cites its paragraphs, or no answer (needs a key)", "QUESTION")
    pg = cmd("page", "a page's opening paragraph (--full: every paragraph, needs a key)", "TITLE")
    pg.add_argument("--full", action="store_true", help="every paragraph, by section")
    f = cmd("facts", "a page's infobox as facts (needs a key)", "TITLE")
    f.add_argument("--as-of", help="the infobox as it was on a date, e.g. 2020-06-01")
    tb = cmd("tables", "a page's tables as columns and rows (needs a key)", "TITLE")
    tb.add_argument("--rows", type=int, default=20, help="rows to print per table (default 20; -1 for all, or use --json)")
    tb.add_argument("--table", type=int, help="only table N (1 is the first)")
    tb.add_argument("--csv", action="store_true", help="print one table as CSV (table 1 unless --table); the credit line goes to stderr")
    sub.add_parser("init", help="configure WikiVectors MCP in your installed AI tools (14 tools supported)", add_help=False)
    sub.add_parser("mcp", help="run the stdio MCP server (for Claude Desktop, Cursor, VS Code, etc.)", add_help=False)
    p.commands = sub.choices
    return p


def _utf8(stream):
    """Windows consoles default to a code page that can't print most of Wikipedia."""
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    return stream


if __name__ == "__main__":
    sys.exit(main())
