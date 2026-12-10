"""WikiVectors: fresh English Wikipedia for AI apps.

    from wikivectors import WikiVectors
    wv = WikiVectors()  # reads WIKIVECTORS_KEY
    for p in wv.search("who won the 2026 FIFA World Cup", limit=3):
        print(p["title"], p["permalink"])

Docs: https://wikivectors.com/docs
"""

from .client import DEFAULT_BASE_URL, WikiVectors, WikiVectorsError, request_key

__version__ = "0.14.12"
__all__ = ["WikiVectors", "WikiVectorsError", "request_key", "DEFAULT_BASE_URL", "__version__"]
