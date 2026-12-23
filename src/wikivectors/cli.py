"""The `wikivectors` command: search Wikipedia from a terminal.

    uvx wikivectors "who designed the Eiffel Tower"
    wikivectors answer "who won the 2026 FIFA World Cup"
    wikivectors check "Ada Lovelace was born in 1815"
    wikivectors page "Ada Lovelace"
    wikivectors facts Tokyo
    wikivectors tables "List of tallest buildings"
    wikivectors identify "Michael Jordan" --hint "professor"
    wikivectors similar "Ada Lovelace"
    wikivectors changes --prefix "2026 in "
    wikivectors titles "2026 in "
    wikivectors watches
    wikivectors get-key ada@example.com

With no key, search, page, and get-key still work: free tries, 500 an hour. Set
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
from .client import DEFAULT_BASE_URL, WikiVectors, WikiVectorsError, _call, _clean_api_key, _env_key, request_key
from .init import run_init
from .mcp_server import run_mcp

COMMANDS = (
    "search", "answer", "check", "page", "facts", "tables",
    "identify", "similar", "changes", "titles", "watches", "get-key", "init", "mcp",
)
GET_KEY = "Get a free key (1,000 searches a month) at https://wikivectors.com/account, then set WIKIVECTORS_KEY."
NO_KEY_NOTE = "(No key: free tries, 500 an hour. " + GET_KEY + ")"
WATCH_DELETE_ACTIONS = ("delete", "remove", "rm")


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
    queries = _split_items(getattr(args, "queries", None), args.words) if args.cmd == "search" else None
    claims = _split_items(getattr(args, "claims", None), args.words) if args.cmd == "check" else None
    raw_joined = " ".join(args.words)
    text = (queries[0] if queries else claims[0] if claims else raw_joined.strip())
    hint = _command_hint(args.words) if bare else ""
    if args.cmd == "search" and len(queries) > 5:
        print(f"wikivectors search: at most 5 queries at once (got {len(queries)}).", file=stderr)
        return 2
    if args.cmd == "check":
        if len(claims) > 10:
            print(f"wikivectors check: at most 10 claims at once (got {len(claims)}).", file=stderr)
            return 2
        if not claims:
            print(_say_what("check"), file=stderr)
            return 2
        if args.type == "choice" and len(args.options or []) < 2:
            print("wikivectors check: --type choice needs at least 2 --option values.", file=stderr)
            return 2
    elif args.cmd == "similar":
        if bool(text) and args.passage_id is not None:
            print("wikivectors similar: pass a page title or --passage-id, not both.", file=stderr)
            return 2
        if not text and args.passage_id is None:
            print('wikivectors similar: say which page or pass --passage-id N, e.g. wikivectors similar "Ada Lovelace"', file=stderr)
            return 2
    elif args.cmd == "titles":
        pos_prefix = raw_joined if any(w.strip() for w in args.words) else None
        if args.prefix is not None and pos_prefix is not None:
            print("wikivectors titles: pass a prefix once (positional or --prefix), not both.", file=stderr)
            return 2
        prefix = args.prefix if args.prefix is not None else pos_prefix
        if prefix is not None and args.pattern is not None:
            print("wikivectors titles: pass a prefix or --pattern, not both.", file=stderr)
            return 2
        if (prefix is None or not prefix.strip()) and (args.pattern is None or not args.pattern.strip()):
            print(_say_what("titles"), file=stderr)
            return 2
        args.resolved_prefix = prefix
    elif args.cmd == "watches":
        sub_cmd = args.words[0].lower() if args.words else "list"
        args.watch_sub = sub_cmd
        if sub_cmd == "list":
            if len(args.words) > 1 or args.callback or args.page or args.prefix is not None or args.pattern is not None:
                print("wikivectors watches list: takes no target or --callback flags. For adding, use `wikivectors watches add ...`.", file=stderr)
                return 2
        elif sub_cmd == "add":
            rest = " ".join(args.words[1:]).strip()
            page = args.page or (rest or None)
            if args.page and rest:
                print("wikivectors watches add: pass the page title once (positional or --page), not both.", file=stderr)
                return 2
            targets = [v for v in (page, args.prefix, args.pattern) if v is not None and v != ""]
            if len(targets) != 1:
                print("wikivectors watches add: pass exactly one of --page, --prefix, or --pattern.", file=stderr)
                return 2
            if not args.callback:
                print("wikivectors watches add: pass --callback <https://url>.", file=stderr)
                return 2
            args.resolved_page = page
        elif sub_cmd in WATCH_DELETE_ACTIONS:
            if len(args.words) != 2 or not args.words[1].isdigit() or int(args.words[1]) < 1:
                print("wikivectors watches delete: pass a numeric watch ID, e.g. wikivectors watches delete 12", file=stderr)
                return 2
            args.watch_id = int(args.words[1])
        else:
            print(f'wikivectors watches: unknown subcommand "{args.words[0]}". Use list, add, or delete.', file=stderr)
            return 2
    elif args.cmd == "get-key":
        if args.poll and text:
            print("wikivectors get-key: pass either an email address or --poll <request>, not both.", file=stderr)
            return 2
        if args.poll and args.no_wait:
            print("wikivectors get-key: pass either --no-wait or --poll <request>, not both.", file=stderr)
            return 2
        if args.wait is not None and args.wait < 1:
            print(f'wikivectors get-key: invalid --wait value "{args.wait}".', file=stderr)
            return 2
        if not args.poll:
            if not text:
                print(_say_what("get-key"), file=stderr)
                return 2
            if "@" not in text:
                print(f"wikivectors get-key: enter a valid email address, e.g. wikivectors get-key {EXAMPLE['get-key']}", file=stderr)
                return 2
    elif args.cmd != "changes" and not text:
        print(_say_what(args.cmd), file=stderr)
        return 2

    if args.cmd == "get-key":
        try:
            if args.no_wait:
                _, start = _call("POST", base + "/v1/keys/agent", {"email": text, "app": args.app}, 30)
                if args.json:
                    print(json.dumps(start, ensure_ascii=False, indent=2), file=stdout)
                else:
                    print(
                        f"Code: {start['code']}\nRequest: {start['request']}\n"
                        f"Check your email and approve code {start['code']}, then run:\n"
                        f"  wikivectors get-key --poll {start['request']}",
                        file=stdout,
                    )
                return 0
            if args.poll:
                poll_url = base + "/v1/keys/agent/" + urllib.parse.quote(args.poll, safe="")
                _, res = _call("GET", poll_url, None, 30, raw=True)
                if (res or {}).get("status") == "approved" and res.get("key"):
                    if args.json:
                        print(json.dumps(res, ensure_ascii=False, indent=2), file=stdout)
                    else:
                        print(res["key"], file=stdout)
                        if not args.quiet:
                            print('Key ready (1,000 free searches a month). Set it with:\n  export WIKIVECTORS_KEY="<key printed above>"', file=stderr)
                    return 0
                if args.json and isinstance(res, dict):
                    print(json.dumps(res, ensure_ascii=False, indent=2), file=stdout)
                else:
                    print(f"wikivectors get-key: {(res or {}).get('message') or 'No key was made.'}", file=stderr)
                return 1
            issued = request_key(
                text,
                args.app,
                on_code=lambda code, msg: print(msg or f"Check your email and approve code {code}.", file=stderr),
                base_url=base,
                wait=args.wait,
            )
            if args.json:
                print(json.dumps({"status": "approved", "key": issued}, ensure_ascii=False, indent=2), file=stdout)
            else:
                print(issued, file=stdout)
                if not args.quiet:
                    print('Key ready (1,000 free searches a month). Set it with:\n  export WIKIVECTORS_KEY="<key printed above>"', file=stderr)
            return 0
        except WikiVectorsError as e:
            print(f"wikivectors: {_cli_message(e, text)}", file=stderr)
            return 1
        except OSError as e:
            print(f"wikivectors: can't reach {base}: {e}", file=stderr)
            return 1
    try:
        data, show = _run(args, text, key, base, queries=queries, claims=claims)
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


# API calls the command line does not have (currently none).
API_ONLY = ()


WHAT = {
    "search": "QUESTION", "answer": "QUESTION", "check": "CLAIM",
    "page": "TITLE", "facts": "TITLE", "tables": "TITLE",
    "identify": "NAME", "similar": "TITLE", "changes": "TITLE",
    "titles": "PREFIX", "watches": "SUBCOMMAND", "get-key": "EMAIL", "init": "",
}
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
    "check": '"Ada Lovelace was born in 1815"', "page": '"Ada Lovelace"',
    "facts": "Tokyo", "tables": '"List of tallest buildings"',
    "identify": '"Michael Jordan" --hint "professor"', "similar": '"Ada Lovelace"',
    "changes": '--prefix "2026 in "', "titles": '"2026 in "',
    "watches": 'add "Ada Lovelace" --callback https://example.com/hook',
    "get-key": "ada@example.com",
}


def _say_what(cmd):
    kind = WHAT[cmd]
    if kind == "QUESTION":
        what = "what to look for"
    elif kind == "CLAIM":
        what = "what claim to check"
    elif kind == "NAME":
        what = "what name to look up"
    elif kind == "PREFIX":
        what = "a title prefix or --pattern"
    elif kind == "EMAIL":
        what = "your email address"
    else:
        what = "which page"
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


def _split_items(flag_items, raw_words):
    """Resolve 1-N items from repeatable flag values or quoted multi-word phrases."""
    out = [q.strip() for q in (flag_items or []) if q and q.strip()]
    words = [w for w in (raw_words or []) if w]
    if words:
        if not out and len(words) >= 2 and all(any(ch.isspace() for ch in w.strip()) for w in words):
            out.extend(w.strip() for w in words if w.strip())
        else:
            joined = " ".join(words).strip()
            if joined:
                out.append(joined)
    return out


def _run_one_search(args, query, key, base):
    rerank = False if args.no_rerank else None
    one_per_page = True if args.one_per_page else None
    deep = False if args.no_deep else None
    max_chars = args.max_chars
    if not key:
        a = {"query": query}
        if args.limit is not None:
            a["limit"] = args.limit
        if args.max_age_days is not None:
            a["max_age_days"] = args.max_age_days
        if rerank is not None:
            a["rerank"] = rerank
        if one_per_page is not None:
            a["one_per_page"] = one_per_page
        if deep is not None:
            a["deep"] = deep
        if max_chars is not None:
            a["max_chars"] = max_chars
        return _keyless(base, "search_wikipedia", a)["results"]
    wv = WikiVectors(api_key=key, base_url=base)
    return wv.search(query, limit=args.limit, max_age_days=args.max_age_days,
                     rerank=rerank, one_per_page=one_per_page, deep=deep, max_chars=max_chars)


def _run(args, text, key, base, queries=None, claims=None):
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
        if args.cmd in ("answer", "check", "facts", "tables", "identify", "similar", "changes", "titles", "watches"):
            raise NeedsKey("")
        if args.cmd == "page" and (args.full or args.as_of):
            raise NeedsKey(" --full" if args.full else " --as-of")
        return _keyless(base, "get_pages", {"titles": [text]})["pages"], _show_pages

    wv = WikiVectors(api_key=key, base_url=base)
    if args.cmd == "answer":
        return wv.answer(text), _show_answer
    if args.cmd == "check":
        payload = [{"question": q, **({"options": args.options} if args.options else {})} for q in (claims or [text])]
        return wv.checks(payload, type=args.type), _show_checks
    if args.cmd == "page":
        return wv.pages(text, full=args.full, as_of=args.as_of), _show_pages
    if args.cmd == "tables":
        if args.csv:
            return wv.table_csv(text, table=args.table or 1), CSV
        return wv.tables(text, table=args.table), lambda t: _show_tables(t, args.rows)
    if args.cmd == "identify":
        return wv.identify(text, hint=args.hint, kind=args.kind), _show_identify
    if args.cmd == "similar":
        return wv.similar(title=text or None, passage_id=args.passage_id, limit=args.limit), _show_similar
    if args.cmd == "changes":
        pages = list(args.pages or []) + ([text] if text else [])
        return wv.changes(pages=pages or None, prefix=args.prefix, pattern=args.pattern,
                          since=args.since, after=args.after, limit=args.limit), _show_changes
    if args.cmd == "titles":
        return wv.titles(prefix=args.resolved_prefix, pattern=args.pattern, sort=args.sort,
                         limit=args.limit, offset=args.offset), _show_titles
    if args.cmd == "watches":
        if args.watch_sub == "list":
            return wv.watches(), _show_watches
        if args.watch_sub == "add":
            return wv.watch(args.callback, page=args.resolved_page, prefix=args.prefix,
                            pattern=args.pattern), _show_watch_created
        wv.unwatch(args.watch_id)
        return {"deleted": True, "id": args.watch_id}, lambda _: f"Watch {args.watch_id} deleted."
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


def _show_checks(r):
    out = []
    for i, c in enumerate(r.get("checks") or [], 1):
        if not c.get("answered"):
            reason = c.get("no_answer_reason")
            verdict = f"No answer ({reason})" if reason else "No answer"
        else:
            val = c.get("value")
            if isinstance(val, bool):
                verdict = "True" if val else "False"
            elif val is not None and str(val) != "":
                verdict = str(val)
            else:
                verdict = c.get("answer") or "Answered"
        lines = [f"[{i}] {verdict} — {c.get('question', '')}"]
        detail = (c.get("detail") or "").strip()
        ans = (c.get("answer") or "").strip()
        if detail:
            lines.append(f"  {detail}")
        elif ans and ans.lower() not in (verdict.lower(), "yes", "no"):
            lines.append(f"  {ans}")
        srcs = c.get("sources") or []
        if srcs:
            lines.append("  Sources:")
            for j, s in enumerate(srcs, 1):
                sec = f" › {s['section']}" if s.get("section") else ""
                lines.append(f"    [{s.get('ref', j)}] {s.get('title', '')}{sec}  {_source(s)}")
        out.append("\n".join(lines))
    return "\n\n".join(out) or "No checks."


def _show_identify(r):
    m = r.get("match")
    if not m:
        return f"{(r.get('query') or {}).get('name', '')}: no match found."
    status = "sure" if r.get("sure") else "ambiguous"
    head = m.get("title", "") + (f" ({m['description']})" if m.get("description") else "") + f" [{status}]"
    parts = [head]
    if m.get("wikidata_id"):
        parts.append(f"Wikidata: {m['wikidata_id']}")
    if m.get("text"):
        parts.append(m["text"])
    parts.append(_source(m))
    others = [c for c in (r.get("candidates") or []) if c.get("page_id") != m.get("page_id")]
    if others:
        parts.append("")
        parts.append("Other candidates:")
        for c in others:
            desc = f" ({c['description']})" if c.get("description") else ""
            parts.append(f"  {c.get('title', '')}{desc} — {_source(c)}")
    return "\n".join(parts)


def _show_similar(r):
    src = r.get("source") or {}
    head = f"Similar to {src.get('title', '')}"
    if src.get("redirected_from"):
        head += f" (redirected from {src['redirected_from']})"
    return f"{head}\n\n{_show_search(r.get('results') or [])}"


def _show_changes(r):
    items = r.get("changes") or []
    if not items:
        return "No changes found."
    marks = {"added": "+", "changed": "~", "removed": "-"}
    out = []
    for i, ch in enumerate(items, 1):
        kind = ch.get("kind") or "edited"
        if ch.get("old_title"):
            kind += f", from {ch['old_title']}"
        ts = (ch.get("changed_at") or ch.get("recorded_at") or "")[:16].replace("T", " ")
        head = f"[{i}] {ch.get('title', '')} ({kind})" + (f" — {ts}" if ts else "")
        lines = [head]
        paras = ch.get("paragraphs") or []
        for p in paras[:3]:
            mark = marks.get(p.get("kind"), "~")
            sec = f"[{p['section']}] " if p.get("section") else ""
            txt = " ".join((p.get("text") or "").split())
            if len(txt) > 180:
                txt = txt[:177] + "..."
            lines.append(f"  {mark} {sec}{txt}")
        extra = max(0, len(paras) - 3) + (ch.get("paragraphs_more") or 0)
        if extra:
            lines.append(f"  (+{extra} more paragraphs)")
        elif not paras and ch.get("text_changed") is False:
            lines.append("  (no paragraph text changed)")
        link = ch.get("diff_url") or ch.get("url") or ""
        if link:
            lines.append(f"  {link}")
        out.append("\n".join(lines))
    body = "\n\n".join(out)
    if r.get("next_after"):
        body += f"\n\nNext page: --after {r['next_after']}"
    return body


def _show_titles(r):
    items = r.get("titles") or []
    if not items:
        return "No matching titles."
    out = []
    for i, t in enumerate(items, 1):
        desc = f" ({t['description']})" if t.get("description") else ""
        link = t.get("url") or ""
        out.append(f"[{i}] {t.get('title', '')}{desc}\n  {link}" if link else f"[{i}] {t.get('title', '')}{desc}")
    body = "\n\n".join(out)
    if r.get("more") and r.get("next_offset") is not None:
        body += f"\n\nNext page: --offset {r['next_offset']}"
    return body


def _watch_target(w):
    if w.get("title"):
        return w["title"]
    if w.get("prefix"):
        return f'prefix "{w["prefix"]}"'
    if w.get("pattern"):
        return f'pattern "{w["pattern"]}"'
    return f"page {w.get('page_id', '')}".strip()


def _show_watches(r):
    items = r.get("watches") or []
    if not items:
        return "No watches."
    out = []
    for w in items:
        lines = [f"[{w.get('id')}] {_watch_target(w)} ({w.get('status') or 'active'})",
                 f"  -> {w.get('callback_url', '')}"]
        if w.get("last_sent_at"):
            lines.append(f"  last sent {str(w['last_sent_at'])[:19].replace('T', ' ')}")
        if w.get("failing_since"):
            lines.append(f"  failing since {str(w['failing_since'])[:19].replace('T', ' ')}")
        out.append("\n".join(lines))
    return "\n\n".join(out)


def _show_watch_created(r):
    w = (r or {}).get("watch") or r or {}
    lines = [f"Watch {w.get('id')} created for {_watch_target(w)} ({w.get('status') or 'active'})",
             f"  -> {w.get('callback_url', '')}"]
    if w.get("secret"):
        lines.append(f"  Signing secret (shown once): {w['secret']}")
    return "\n".join(lines)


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
               '  wikivectors check "Ada Lovelace was born in 1815" "The Eiffel Tower is in Lyon"\n'
               '  wikivectors page "Ada Lovelace"\n  wikivectors facts Tokyo\n  wikivectors tables "List of tallest buildings"\n'
               '  wikivectors identify "Michael Jordan" --hint "professor"\n  wikivectors similar "Ada Lovelace"\n'
               '  wikivectors changes --prefix "2026 in "\n  wikivectors titles "2026 in "\n'
               '  wikivectors watches\n  wikivectors get-key ada@example.com\n\n'
               "No key: search, page, and get-key work, 500 free tries an hour.\n" + GET_KEY,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"wikivectors {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="{search,answer,check,page,facts,tables,identify,similar,changes,titles,watches,get-key,init,mcp}")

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
    s.add_argument("--no-rerank", action="store_true", help="skip neural reranking for faster hybrid results")
    s.add_argument("--one-per-page", action="store_true", help="keep only the top passage per Wikipedia page")
    s.add_argument("--no-deep", action="store_true", help="fast mode: skip deep full-page prose scan for lower latency")
    s.add_argument("--max-chars", type=int, help="cap total passage text across results (200-50000 chars)")
    cmd("answer", "a short answer that cites its paragraphs, or no answer (needs a key)", "QUESTION")
    ck = cmd("check", "check 1-10 claims against Wikipedia in parallel (needs a key)", "CLAIM", nargs="*")
    ck.add_argument("-c", "--claim", dest="claims", action="append", help="add a claim to check (repeatable, up to 10)")
    ck.add_argument("--type", choices=("yes_no", "choice", "number", "text"), default="yes_no",
                    help="answer type (default: yes_no)")
    ck.add_argument("--option", dest="options", action="append", help="choice option (repeatable, for --type choice)")
    pg = cmd("page", "a page's opening paragraph (--full or --as-of needs a key)", "TITLE")
    pg.add_argument("--full", action="store_true", help="every paragraph, by section")
    pg.add_argument("--as-of", help="the page as it was on a date, e.g. 2020-06-01")
    f = cmd("facts", "a page's infobox as facts (needs a key)", "TITLE")
    f.add_argument("--as-of", help="the infobox as it was on a date, e.g. 2020-06-01")
    tb = cmd("tables", "a page's tables as columns and rows (needs a key)", "TITLE")
    tb.add_argument("--rows", type=int, default=20, help="rows to print per table (default 20; -1 for all, or use --json)")
    tb.add_argument("--table", type=int, help="only table N (1 is the first)")
    tb.add_argument("--csv", action="store_true", help="print one table as CSV (table 1 unless --table); the credit line goes to stderr")
    id_ = cmd("identify", "find which Wikipedia page a name means (needs a key)", "NAME")
    id_.add_argument("--hint", help="context clue, e.g. \"machine learning professor\"")
    id_.add_argument("--kind", choices=("person", "organization"), help="narrow to person or organization")
    sim = cmd("similar", "find pages most like a page or passage by meaning (needs a key)", "TITLE", nargs="*")
    sim.add_argument("--passage-id", type=int, help="passage_id from a search result instead of a title")
    sim.add_argument("-n", "--limit", type=int, help="how many similar pages (1-20)")
    chg = cmd("changes", "recent Wikipedia edits in our index (needs a key)", "TITLE", nargs="*")
    chg.add_argument("--page", dest="pages", action="append", help="watch specific page title (repeatable, up to 50)")
    chg.add_argument("--prefix", help="match titles starting with PREFIX, e.g. \"2026 in \"")
    chg.add_argument("--pattern", help="match titles with * wildcards, e.g. \"* in film\"")
    chg.add_argument("--since", help="changes since an RFC3339 time or YYYY-MM-DD")
    chg.add_argument("--after", type=int, help="page on after a change_id (next_after)")
    chg.add_argument("-n", "--limit", type=int, help="how many changes (1-500, default 100)")
    tit = cmd("titles", "list Wikipedia page titles by prefix or * pattern (needs a key)", "PREFIX", nargs="*")
    tit.add_argument("--prefix", help="match titles starting with PREFIX (trailing space counts)")
    tit.add_argument("--pattern", help="match titles with * wildcards, e.g. \"* in film\"")
    tit.add_argument("--sort", choices=("popular", "newest", "title"), help="sort order (default: popular)")
    tit.add_argument("-n", "--limit", type=int, help="how many titles (1-100, default 10)")
    tit.add_argument("--offset", type=int, help="skip this many titles (for paging)")
    wt = cmd("watches", "list, add, or delete page change webhook watches (needs a key)", "SUBCOMMAND", nargs="*")
    wt.add_argument("--callback", help="public https:// webhook URL (for add)")
    wt.add_argument("--page", help="watch one Wikipedia page (for add)")
    wt.add_argument("--prefix", help="watch pages starting with PREFIX (for add)")
    wt.add_argument("--pattern", help="watch pages matching * pattern (for add)")
    gk = cmd("get-key", "request a free API key via email approval (no key needed)", "EMAIL", nargs="*")
    gk.add_argument("--app", default="WikiVectors CLI", help="app label shown in the approval email")
    gk.add_argument("--wait", type=int, default=900, help="max seconds to wait for approval (default: 900)")
    gk.add_argument("--no-wait", action="store_true", help="start request and print code + --poll command immediately")
    gk.add_argument("--poll", help="check an in-progress request once")
    sub.add_parser("init", help="configure WikiVectors MCP in your installed AI tools (17 tools supported)", add_help=False)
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
