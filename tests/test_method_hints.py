"""A guessed method name (wv.page, wv.ask, wv.get_facts) says which one to use."""

import copy
import pickle
import traceback
import unittest

from wikivectors import WikiVectors


class MethodHintTest(unittest.TestCase):
    def setUp(self):
        self.wv = WikiVectors(api_key="wv_test", base_url="http://127.0.0.1:9")

    def says(self, name, *parts):
        with self.assertRaises(AttributeError) as ctx:
            getattr(self.wv, name)
        msg = str(ctx.exception)
        for p in parts:
            self.assertIn(p, msg)
        return msg

    def test_page_guesses_point_to_pages(self):
        for name in ("page", "get_page", "getPage", "article", "get_article", "lookup", "fetch", "read"):
            self.says(name, f'WikiVectors has no method "{name}"', "Did you mean pages()?", 'wv.pages("Tokyo")')

    def test_mcp_and_other_api_names(self):
        self.says("search_wikipedia", "Did you mean search()?")
        self.says("answer_question", "Did you mean answer()?")
        self.says("ask", "Did you mean answer()?")
        self.says("query", "Did you mean search()?")
        self.says("get_facts", "Did you mean facts()?")
        self.says("infobox", "Did you mean facts()?")
        self.says("get_page_tables", "Did you mean tables()?")
        self.says("find_similar", "Did you mean similar()?")
        self.says("changes_since", "Did you mean changes()?")
        self.says("fact_check", "Did you mean checks()?")
        self.says("resolve", "Did you mean identify()?")
        self.says("autocomplete", "Did you mean titles()?")

    def test_js_names_on_python(self):
        self.says("tableCsv", "Did you mean table_csv()?")
        self.says("tablecsv", "Did you mean table_csv()?")
        self.says("Search", "Did you mean search()?")

    def test_unknown_name_lists_methods(self):
        msg = self.says("frobnicate", 'WikiVectors has no method "frobnicate"', "Its methods:", "search", "pages", "table_csv")
        self.assertNotIn("_send", msg)

    def test_private_and_dunder_stay_plain(self):
        self.assertFalse(hasattr(self.wv, "_nope"))
        self.assertFalse(hasattr(self.wv, "__nope__"))
        # copy and pickle look up dunders on a fresh object; they must still work.
        self.assertEqual(copy.copy(self.wv).api_key, "wv_test")
        self.assertEqual(pickle.loads(pickle.dumps(self.wv)).base_url, "http://127.0.0.1:9")

    def test_traceback_says_it_once(self):
        try:
            self.wv.page("Tokyo")
        except AttributeError as e:
            shown = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        self.assertEqual(shown.count("Did you mean"), 1, shown)

    def test_real_attributes_untouched(self):
        self.assertEqual(self.wv.api_key, "wv_test")
        self.assertTrue(callable(self.wv.pages))
        self.assertFalse(hasattr(self.wv, "page"))


if __name__ == "__main__":
    unittest.main()
