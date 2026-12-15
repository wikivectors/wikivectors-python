"""Shared tool runners for LangChain, LlamaIndex, CrewAI, OpenAI Agents SDK, smolagents, Pydantic AI, Google ADK, AWS Strands Agents, Agno, Microsoft Agent Framework, AutoGen, Haystack, DSPy, LiveKit Agents, Pipecat, Claude Agent SDK, CAMEL-AI, and direct agent integrations."""

LICENSE = "Wikipedia text, CC BY-SA 4.0: cite the url."
MAX_LIMIT = 10


def _pick(obj, keys):
    return {k: obj[k] for k in keys if k in obj and obj[k] is not None and obj[k] != ""}


def _make_client(api_key=None, base_url=None, timeout=None, client=None):
    from .client import DEFAULT_BASE_URL, WikiVectors

    if client is not None:
        return client
    kwargs = {"api_key": api_key, "base_url": base_url or DEFAULT_BASE_URL}
    if timeout is not None:
        kwargs["timeout"] = timeout
    return WikiVectors(**kwargs)


def run_search(wv, query, limit=None, default_limit=5):
    k = min(max(1, int(default_limit if limit is None else limit)), MAX_LIMIT)
    results = wv.search(query, limit=k)
    return {
        "results": [
            _pick(p, ("title", "section", "text", "url", "permalink", "revision_id"))
            for p in results
        ],
        "license": LICENSE,
    }


def run_pages(wv, titles):
    if isinstance(titles, str):
        titles = [titles]
    pages = wv.pages(list(titles)[:20])
    return {
        "pages": [
            _pick(p, ("query", "found", "title", "redirected_from", "description", "text",
                      "url", "permalink", "revision_id", "revised_at", "reason"))
            for p in pages
        ],
        "license": LICENSE,
    }


def run_answer(wv, question):
    r = wv.answer(question)
    out = {
        "answered": r.get("answered"),
        "answer": r.get("answer"),
        "sources": [
            _pick(s, ("title", "section", "url", "permalink", "revision_id", "text"))
            for s in (r.get("sources") or [])
        ],
        "license": LICENSE,
    }
    if r.get("detail"):
        out["detail"] = r["detail"]
    return out


def run_checks(wv, checks, type=None):
    if isinstance(checks, list):
        items = [c.model_dump(exclude_none=True) if hasattr(c, "model_dump") else c for c in checks[:10]]
    else:
        items = checks
    r = wv.checks(items, type=type)
    return {
        "answered": r.get("answered"),
        "checks": [
            {
                **_pick(c, ("name", "question", "type", "answered", "answer", "detail", "no_answer_reason")),
                "value": c.get("value"),
                "sources": [
                    _pick(s, ("ref", "title", "section", "url", "permalink", "revision_id", "text"))
                    for s in (c.get("sources") or [])
                ],
            }
            for c in (r.get("checks") or [])
        ],
        "license": LICENSE,
    }


def run_facts(wv, title, as_of=None):
    r = wv.facts(title, as_of=as_of)
    out = {
        **_pick(r, ("found", "title", "redirected_from", "description", "status",
                    "url", "permalink", "revision_id", "revised_at", "reason")),
        "license": LICENSE,
    }
    ib = r.get("infobox")
    if isinstance(ib, dict):
        if "facts" in ib and isinstance(ib["facts"], list):
            out["infobox"] = {
                **_pick(ib, ("type", "name")),
                "facts": [_pick(f, ("section", "label", "value", "date")) for f in ib["facts"]],
            }
        else:
            out["infobox"] = ib
    return out
