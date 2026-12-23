"""A wrong keyword says which one to use, on every Python (3.12+ only guesses near spellings)."""

import inspect
import unittest

from wikivectors import WikiVectors


class OptionHintTest(unittest.TestCase):
    def setUp(self):
        self.wv = WikiVectors(api_key="wv_test", base_url="http://127.0.0.1:9")

    def says(self, call, *parts):
        with self.assertRaises(TypeError) as ctx:
            call()
        msg = str(ctx.exception)
        for p in parts:
            self.assertIn(p, msg)
        return msg

    def test_limit_synonyms(self):
        for name in ("top_k", "k", "n", "max_results", "num_results", "topK", "count"):
            self.says(lambda: self.wv.search("x", **{name: 5}), f'search() has no option "{name}"', "Did you mean limit=")
        self.says(lambda: self.wv.similar("Tokyo", top_k=3), "Did you mean limit=")
        self.says(lambda: self.wv.titles(prefix="Tok", max_results=3), "Did you mean limit=")

    def test_camel_case_on_every_python(self):
        self.says(lambda: self.wv.search("x", maxAgeDays=3), "Did you mean max_age_days=")
        self.says(lambda: self.wv.search("x", onePerPage=True), "Did you mean one_per_page=")
        self.says(lambda: self.wv.search("x", maxChars=1200), "Did you mean max_chars=")
        self.says(lambda: self.wv.facts("Tokyo", asOf="2020-01-01"), "Did you mean as_of=")
        self.says(lambda: self.wv.pages(wikidataIds=["Q42"]), "Did you mean wikidata_ids=")
        self.says(lambda: self.wv.similar(passageId=1), "Did you mean passage_id=")

    def test_query_synonyms(self):
        self.says(lambda: self.wv.search(q="Tokyo"), "Did you mean query=")
        self.says(lambda: self.wv.answer(question="Who?"), "Did you mean query=")

    def test_constructor(self):
        for name in ("key", "apiKey", "token", "apikey"):
            self.says(lambda: WikiVectors(**{name: "wv_x"}), f'WikiVectors() has no option "{name}"', "Did you mean api_key=")
        self.says(lambda: WikiVectors(api_key="wv_x", url="http://x"), "Did you mean base_url=")
        self.says(lambda: WikiVectors(api_key="wv_x", baseUrl="http://x"), "Did you mean base_url=")

    def test_no_guess_lists_the_options(self):
        msg = self.says(lambda: self.wv.facts("Tokyo", bogus=1), 'facts() has no option "bogus"', "Its options: title, as_of")
        self.assertIn("https://pypi.org/project/wikivectors", msg)

    def test_right_names_still_work_and_signatures_stay(self):
        self.assertEqual(list(inspect.signature(WikiVectors.search).parameters),
                         ["self", "query", "limit", "max_age_days", "min_match", "rerank", "one_per_page", "deep", "max_chars"])
        self.assertEqual(list(inspect.signature(WikiVectors).parameters)[0], "api_key")
        self.assertEqual(WikiVectors.search.__doc__, WikiVectors.search.__wrapped__.__doc__)
        # Real Python errors other than a wrong name pass through as they were.
        with self.assertRaises(TypeError) as ctx:
            self.wv.facts()
        self.assertNotIn("has no option", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
