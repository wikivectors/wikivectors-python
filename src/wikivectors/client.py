"""A small client for the WikiVectors API. Standard library only."""

import functools
import inspect
import json
import os
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_BASE_URL = "https://wikivectors.com"


# Errors where the API did not run the call, so trying again is safe and free.
# Calls that never ran: our busy replies, a restart gap at the front server, a refused connection.
RETRY_CODES = ("rate_limited", "search_unavailable", "unavailable", "cannot_connect")
# Seconds to wait before trying again after a restart gap or a refused connection.
RESTART_WAIT = 2
# Longest wait (seconds) a retry may take inside one call.
MAX_RETRY_WAIT = 10


class WikiVectorsError(Exception):
    """The API said no. status is the HTTP code; code, message and request_id come from the error body.

    retryable is True when the same call can work later, after retry_after seconds.
    When no reply came, status is 0 and code is cannot_connect, connection_error or timeout.
    """

    def __init__(self, status, code, message, request_id=None, retryable=False, retry_after=None):
        self.status, self.code, self.message, self.request_id = status, code, message, request_id
        self.retryable, self.retry_after = retryable, retry_after
        text = f"{status} {code}: {message}"
        if request_id:
            text += f" (request {request_id})"
        super().__init__(text)


class WikiVectors:
    """One client per key. Every method returns the API's JSON as plain dicts and lists.

    api_key defaults to the WIKIVECTORS_KEY (or WIKIVECTORS_API_KEY) environment variable.
    When we are busy (rate_limited, search_unavailable) a call waits the few seconds the
    API asks and tries again, up to max_retries times (0 turns it off). Those calls never
    ran, so a retry is never charged twice.
    """

    def __init__(self, api_key=None, base_url=DEFAULT_BASE_URL, timeout=30, max_retries=2, sleep=time.sleep):
        self.api_key = _clean_api_key(api_key) or _env_key()
        if not self.api_key:
            raise ValueError("Pass api_key or set WIKIVECTORS_KEY (or WIKIVECTORS_API_KEY). Get a free key at https://wikivectors.com/account")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep

    # --- endpoints -------------------------------------------------------

    def search(self, query, limit=None, max_age_days=None, min_match=None, rerank=None, one_per_page=None, deep=None, max_chars=None):
        """Best-matching paragraphs, best first (POST /v1/search). Returns the results list.

        max_age_days keeps only pages Wikipedia edited in the last N days (fast-changing
        facts); min_match (0 to 1) drops weak matches. rerank=False skips neural reranking
        for faster hybrid results (match=None); one_per_page=True keeps only the top
        passage per Wikipedia page; deep=False enables fast mode (skips deep full-page
        prose scan and caps global extras FTS); max_chars (200 to 50000) caps total
        passage text returned across results.
        """
        body = {
            "query": query,
            "limit": limit,
            "max_age_days": max_age_days,
            "min_match": min_match,
            "rerank": rerank,
            "one_per_page": one_per_page,
            "deep": deep,
            "max_chars": max_chars,
        }
        return self._request("POST", "/v1/search", _drop_none(body))["results"]

    def answer(self, query, options=None):
        """A short answer that cites its paragraphs, or answered=False (POST /v1/answer)."""
        return self._request("POST", "/v1/answer", _drop_none({"query": query, "options": options}))

    def checks(self, checks, type=None):
        """Several typed questions in one call, each a cited answer (POST /v1/answer with checks).

        checks is a list of dicts ({"name", "question", "type", "options"}) or plain
        question strings, or a dict of name -> question. type ("yes_no", "choice",
        "number" or "text") is the default for checks that don't give one. Up to 10;
        each costs 5 searches, and one that fails is not charged. Returns the reply:
        checks (same order, each with value, answer, detail and sources), answered,
        searches_charged.

            r = wv.checks({"alive": "Is Ada Lovelace alive?"}, type="yes_no")
            r["checks"][0]["value"]  # False
        """
        if isinstance(checks, dict):
            checks = [{"name": k, "question": q} for k, q in checks.items()]
        out = []
        for c in checks:
            c = {"question": c} if isinstance(c, str) else dict(c)
            if type and not c.get("type"):
                c["type"] = type
            out.append(_drop_none(c))
        url = self.base_url + "/v1/answer"
        return self._send("POST", url, {"checks": out}, self._timeout_for_checks(len(out)))[1]

    def _timeout_for_checks(self, n):
        # The server runs a few checks at a time; 10 checks can take ~20-30 s.
        return max(self.timeout, 60 + 6 * n)

    def pages(self, titles=None, full=False, as_of=None, wikidata_ids=None):
        """Pages by title, one string or a list (POST /v1/pages). Returns the pages list.

        wikidata_ids=["Q42"] (one string or a list, instead of titles) looks pages up by
        their Wikidata item id; each result's query is the id you sent.

        Each page has its opening paragraph as text. full=True (1-5 titles) also gives
        sections and passages: every paragraph in page order, with its section.
        as_of="2020-06-01" (or a time like "2020-06-01T12:00:00Z"; 1-5 titles) gives each
        page as Wikipedia had it then, with that old revision's id and permalink.
        """
        if (titles is None) == (wikidata_ids is None):
            raise ValueError("pages() needs titles or wikidata_ids, not both")
        if titles is not None:
            body = {"titles": [titles] if isinstance(titles, str) else list(titles)}
        else:
            body = {"wikidata_ids": [wikidata_ids] if isinstance(wikidata_ids, str) else list(wikidata_ids)}
        if full:
            body["full"] = True
        if as_of:
            body["as_of"] = as_of
        return self._request("POST", "/v1/pages", body)["pages"]

    def facts(self, title, as_of=None):
        """A page's infobox as structured facts (GET /v1/pages/{title}/facts).

        as_of="2020-06-01" (or a time like "2020-06-01T12:00:00Z") gives the infobox as
        Wikipedia had it then, with that revision's id and revised_at.
        """
        return self._request("GET", "/v1/pages/" + urllib.parse.quote(title, safe="") + "/facts",
                             params=_drop_none({"as_of": as_of}))

    def tables(self, title, table=None):
        """A page's tables as columns and rows (GET /v1/pages/{title}/tables).

        Each table has section, caption, columns and rows (lists of cell text, merged
        cells filled in); rows_total shows when a table was cut at 1,000 rows. A page
        read for the first time can come back with status "pending": retry shortly.
        table=2 gives only the second table (tables count from 1); tables_total says
        how many the page has.
        """
        return self._request("GET", "/v1/pages/" + urllib.parse.quote(title, safe="") + "/tables",
                             params=_drop_none({"table": table}))

    def table_csv(self, title, table=1):
        """One table as CSV text: the column names, then the rows (format=csv).

        Returns {"csv", "revision_id", "permalink", "attribution", "rows_total",
        "tables_total"}; keep the attribution with the data (CC BY-SA). For pandas:
        pd.read_csv(io.StringIO(out["csv"])). A page we are still reading raises
        WikiVectorsError with code "pending" (not counted): retry in a minute.
        """
        url = (self.base_url + "/v1/pages/" + urllib.parse.quote(title, safe="") + "/tables?"
               + urllib.parse.urlencode({"table": table, "format": "csv"}))
        _, text, h = self._send("GET", url, None, self.timeout, text=True)

        def num(name):
            v = h.get(name)
            return int(v) if v and v.isdigit() else None

        return {
            "csv": text,
            "revision_id": num("X-Wikipedia-Revision"),
            "permalink": h.get("X-Wikipedia-Permalink"),
            "attribution": h.get("X-Attribution"),
            "rows_total": num("X-Rows-Total"),
            "tables_total": num("X-Tables-Total"),
        }

    def identify(self, name, hint=None, kind=None):
        """Which page a name means, e.g. ("Michael Jordan", hint="professor") (POST /v1/identify)."""
        return self._request("POST", "/v1/identify", _drop_none({"name": name, "hint": hint, "kind": kind}))

    def similar(self, title=None, passage_id=None, limit=None):
        """Pages most like a page or a paragraph, by meaning (POST /v1/similar).

        Pass a title or a passage_id (from search). Returns {"source", "results", ...};
        results hold the closest paragraph of each similar page, best first.
        """
        if (title is None) == (passage_id is None):
            raise ValueError("Pass title or passage_id (one of them).")
        return self._request("POST", "/v1/similar", _drop_none({"title": title, "passage_id": passage_id, "limit": limit}))

    def titles(self, prefix=None, pattern=None, sort=None, limit=None, offset=None):
        """Page titles by their start or a pattern (GET /v1/titles)."""
        return self._request("GET", "/v1/titles", params=_drop_none(
            {"prefix": prefix, "pattern": pattern, "sort": sort, "limit": limit, "offset": offset}))

    def changes(self, pages=None, prefix=None, pattern=None, since=None, after=None, limit=None):
        """Recent edits we have loaded (GET /v1/changes). Pass next_after back as after to page on."""
        if pages is not None and not isinstance(pages, str):
            pages = "|".join(pages)
        return self._request("GET", "/v1/changes", params=_drop_none(
            {"pages": pages, "prefix": prefix, "pattern": pattern, "since": since, "after": after, "limit": limit}))

    def watch(self, callback_url, page=None, prefix=None, pattern=None):
        """Get a POST to callback_url when a page (or a family of pages) changes (POST /v1/watches)."""
        return self._request("POST", "/v1/watches", _drop_none(
            {"page": page, "prefix": prefix, "pattern": pattern, "callback_url": callback_url}))

    def watches(self):
        """Your watches (GET /v1/watches)."""
        return self._request("GET", "/v1/watches")

    def unwatch(self, watch_id):
        """Stop a watch (DELETE /v1/watches/{id})."""
        return self._request("DELETE", f"/v1/watches/{int(watch_id)}")

    # --- plumbing --------------------------------------------------------

    def _request(self, method, path, body=None, params=None):
        url = self.base_url + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        return self._send(method, url, body, self.timeout)[1]

    def _send(self, method, url, body, timeout, text=False):
        """_call with this key, retrying busy moments (RETRY_CODES) up to max_retries times."""
        for attempt in range(self.max_retries + 1):
            try:
                return _call(method, url, body, timeout, api_key=self.api_key, text=text)
            except WikiVectorsError as e:
                wait = e.retry_after or 1
                if attempt >= self.max_retries or e.code not in RETRY_CODES or wait > MAX_RETRY_WAIT:
                    raise
                self._sleep(wait)



# Names people guess, from other search APIs and from our JS SDK (camelCase).
LIMIT_GUESSES = ("k", "n", "top_k", "topk", "top_n", "topn", "count", "max", "max_results",
                 "maxresults", "num_results", "numresults", "size", "results")
KEY_GUESSES = ("key", "apikey", "token", "wikivectors_key", "wikivectorskey")
GUESSES = {"limit": LIMIT_GUESSES, "api_key": KEY_GUESSES, "query": ("q", "question", "text", "prompt", "input"),
           "base_url": ("url", "base", "endpoint", "host", "baseurl")}


# What other retrievers call the result count: LangChain's WikipediaRetriever
# (top_k_results), LlamaIndex (similarity_top_k), vector stores (search_kwargs).
RETRIEVER_K_GUESSES = tuple(g for g in LIMIT_GUESSES if g != "k") + (
    "limit", "top_k_results", "similarity_top_k", "search_kwargs")


def _check_retriever_kwargs(kwargs):
    """Raise TypeError naming k for another retriever's result-count name (LangChain would drop it)."""
    for name, value in kwargs.items():
        if name.lower() in RETRIEVER_K_GUESSES:
            n = value.get("k") if isinstance(value, dict) else value
            n = n if isinstance(n, int) and not isinstance(n, bool) else 5
            raise TypeError(f'WikiVectorsRetriever has no option "{name}". Use k={n} for how many paragraphs '
                            f"to return (default 5, up to 20). Docs: https://pypi.org/project/wikivectors/")


def _option_hint(name, allowed):
    """The right keyword for a wrong one, or None."""
    plain = name.lower().replace("_", "")
    for a in allowed:
        if a.replace("_", "") == plain:
            return a
    for right, guesses in GUESSES.items():
        if right in allowed and (name.lower() in guesses or plain in guesses):
            return right
    return None


def _check_options(fn, label):
    """Wrap fn so a wrong keyword raises TypeError naming the right one, on every Python version."""
    allowed = [n for n in inspect.signature(fn).parameters if n != "self"]

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for name in kwargs:
            if name not in allowed:
                right = _option_hint(name, allowed)
                tip = f"Did you mean {right}=?" if right else f"Its options: {', '.join(allowed)}."
                raise TypeError(f'{label}() has no option "{name}". {tip} Docs: https://pypi.org/project/wikivectors/')
        return fn(*args, **kwargs)
    return wrapper


for _name, _fn in list(vars(WikiVectors).items()):
    if callable(_fn) and (not _name.startswith("_") or _name == "__init__"):
        setattr(WikiVectors, _name, _check_options(_fn, "WikiVectors" if _name == "__init__" else _name))

# Method names people guess: our CLI and MCP tool names, other Wikipedia and search APIs.
# Keys are lowercase with no underscores. Same list as METHOD_GUESSES in the JS SDK.
METHOD_GUESSES = {
    "pages": ("page", "getpage", "getpages", "article", "getarticle", "articles", "lookup", "fetch",
              "read", "get", "summary", "content", "pagetext", "wiki"),
    "search": ("searchwikipedia", "query", "find", "retrieve", "searchpassages", "vectorsearch"),
    "answer": ("ask", "answerquestion", "qa", "question", "chat", "complete"),
    "facts": ("fact", "getfacts", "infobox", "getinfobox", "pagefacts", "getpagefacts"),
    "tables": ("table", "gettables", "getpagetables", "pagetables", "gettable"),
    "table_csv": ("csv", "tablecsv", "tabletocsv", "getcsv"),
    "similar": ("findsimilar", "related", "morelikethis", "getsimilar"),
    "changes": ("changessince", "recentchanges", "getchanges", "feed", "edits"),
    "identify": ("resolve", "entity", "getentity", "disambiguate", "identifyentity", "link"),
    "titles": ("autocomplete", "suggest", "listtitles", "prefix", "gettitles", "completetitle"),
    "checks": ("check", "factcheck", "verify", "verifyclaims", "runchecks"),
    "watch": ("subscribe", "webhook", "addwatch"),
    "watches": ("listwatches", "getwatches", "subscriptions"),
    "unwatch": ("unsubscribe", "removewatch", "deletewatch"),
}
_EXAMPLES = {"pages": 'wv.pages("Tokyo")', "search": 'wv.search("Tokyo", limit=3)', "answer": 'wv.answer("How tall is Mount Fuji?")',
             "facts": 'wv.facts("Tokyo")', "tables": 'wv.tables("Tokyo")', "table_csv": 'wv.table_csv("Tokyo", table=1)',
             "similar": 'wv.similar("Tokyo")', "identify": 'wv.identify("Paris")', "titles": 'wv.titles(prefix="Tok")'}


def _method_hint(name):
    """The right method for a guessed one, or None."""
    plain = name.lower().replace("_", "")
    methods = [n for n, f in vars(WikiVectors).items() if callable(f) and not n.startswith("_")]
    for m in methods:
        if m.replace("_", "") == plain:
            return m
    for right, guesses in METHOD_GUESSES.items():
        if plain in guesses:
            return right
    return None


def _no_such_method(self, name):
    """Called only for a name the client does not have: say which method to use."""
    if name.startswith("_"):
        raise AttributeError(name)
    right = _method_hint(name)
    if right:
        tip = f"Did you mean {right}()?"
        if right in _EXAMPLES:
            tip += f" {_EXAMPLES[right]}"
    else:
        methods = sorted(n for n, f in vars(WikiVectors).items() if callable(f) and not n.startswith("_"))
        tip = f"Its methods: {', '.join(methods)}."
    err = AttributeError(f'WikiVectors has no method "{name}". {tip} Docs: https://pypi.org/project/wikivectors/')
    err.name = None  # Python 3.10+ would add its own "Did you mean" after ours
    raise err


WikiVectors.__getattr__ = _no_such_method


def request_key(email, app, on_code=None, base_url=DEFAULT_BASE_URL, wait=900, timeout=30, sleep=time.sleep):
    """Get a key for a person without them copying one: we email them a code and an Approve button.

    Shows the code (on_code(code, message), default: print the message), waits
    until they approve, and returns the new key. Raises WikiVectorsError with
    code "denied", "expired" or "timeout" if no key comes. No key is needed to ask.

        key = request_key("ada@example.com", "My Notebook")
        wv = WikiVectors(api_key=key)
    """
    base_url = base_url.rstrip("/")
    start = _call("POST", base_url + "/v1/keys/agent", {"email": email, "app": app}, timeout)[1]
    if on_code is None:
        print(start.get("message") or f"Check your email and approve code {start['code']}.")
    else:
        on_code(start["code"], start.get("message", ""))
    interval = start.get("interval") or 5
    poll = base_url + "/v1/keys/agent/" + urllib.parse.quote(start["request"], safe="")
    waited = 0
    while True:
        sleep(interval)
        waited += interval
        status, res = _call("GET", poll, None, timeout, raw=True)
        state = (res or {}).get("status")
        if state == "approved" and res.get("key"):
            return res["key"]
        if state != "pending":
            raise WikiVectorsError(status, state or "http_error", (res or {}).get("message") or "No key was made.")
        if waited >= wait:
            raise WikiVectorsError(408, "timeout", f"No approval after {waited} seconds. Ask again with request_key.")


def _call(method, url, body, timeout, api_key=None, raw=False, headers=None, text=False):
    """One HTTP call. Returns (status, json). Errors raise WikiVectorsError, unless raw: then (status, body) comes back.

    text=True returns (status, body text, response headers) instead, for CSV.
    """
    from . import __version__

    accept = "text/csv, application/json" if text else "application/json"
    headers = {"Accept": accept, "User-Agent": f"wikivectors-python/{__version__}", **(headers or {})}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    host = urllib.parse.urlsplit(url).netloc
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if text:
                return r.status, r.read().decode("utf-8"), r.headers
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        text = e.read()
        e.close()
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if raw and isinstance(parsed, dict):
            return e.code, parsed
        err = (parsed.get("error") if isinstance(parsed, dict) else None) or {}
        retry_after = err.get("retry_after")
        if not isinstance(retry_after, int) and (e.headers.get("Retry-After") or "").isdigit():
            retry_after = int(e.headers["Retry-After"])
        code, retryable = err.get("code", "http_error"), bool(err.get("retryable"))
        message = err.get("message") or text.decode("utf-8", "replace")[:200] or e.reason
        if not err and e.code in (502, 503):
            # The front server answered for us (we are restarting): the call never ran.
            code, retryable, message = "unavailable", True, f"WikiVectors is restarting ({e.code}). Try again in a few seconds."
            retry_after = retry_after if isinstance(retry_after, int) else RESTART_WAIT
        elif not err and e.code == 504:
            code, retryable, message = "timeout", True, "No reply in time (504). The call may have run; try again if you need it."
        raise WikiVectorsError(
            e.code, code, message, err.get("request_id"), retryable,
            retry_after if isinstance(retry_after, int) else None,
        ) from None
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        # urllib wraps failures while connecting or sending in URLError; a timeout
        # waiting for the reply comes bare. Only that one may have run.
        connecting = isinstance(e, urllib.error.URLError)
        if isinstance(reason, (TimeoutError, socket.timeout)) and not connecting:
            raise WikiVectorsError(0, "timeout", f"No reply from {host} in {timeout} s. The call may have run; "
                                   "try again, or pass a bigger timeout.", retryable=True) from None
        if isinstance(reason, ConnectionRefusedError):
            raise WikiVectorsError(0, "cannot_connect", f"Could not connect to {host} (refused). Try again in a few seconds.",
                                   retryable=True, retry_after=RESTART_WAIT) from None
        raise WikiVectorsError(0, "connection_error", f"Could not reach {host}: {_net_why(reason)}. Check this computer's "
                               "internet connection, proxy or firewall, then try again. Status: "
                               "https://wikivectors.com/health") from None


def _net_why(reason):
    """Plain words for a network failure (the raw text is often "[Errno 11001] getaddrinfo failed")."""
    if isinstance(reason, socket.gaierror):
        return "the name could not be looked up (DNS)"
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "the connection timed out"
    if isinstance(reason, ssl.SSLCertVerificationError):
        return "the TLS certificate check failed (a proxy may be in the way)"
    if isinstance(reason, ssl.SSLError):
        return "the TLS connection failed"
    if isinstance(reason, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
        return "the connection was cut"
    return str(reason).rstrip(".") or type(reason).__name__


def _clean_api_key(raw):
    """Trim whitespace, matching surrounding quotes, and an optional Bearer prefix."""
    s = (raw or "").strip()
    if len(s) >= 2 and s[0] in ('"', "'") and s[-1] == s[0]:
        s = s[1:-1].strip()
    if s[:7].lower() == "bearer ":
        s = s[7:].strip()
    if len(s) >= 2 and s[0] in ('"', "'") and s[-1] == s[0]:
        s = s[1:-1].strip()
    return s


def _env_key(env=None):
    """Read WIKIVECTORS_KEY first, then WIKIVECTORS_API_KEY as an alias."""
    source = os.environ if env is None else env
    return _clean_api_key(source.get("WIKIVECTORS_KEY")) or _clean_api_key(source.get("WIKIVECTORS_API_KEY"))


def _drop_none(d):
    return {k: v for k, v in d.items() if v is not None}
