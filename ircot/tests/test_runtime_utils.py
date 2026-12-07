import unittest
from unittest import mock

from commaqa.inference import utils


class RuntimeUtilsTests(unittest.TestCase):
    def setUp(self):
        self._original_stop_words = utils._stop_words_set
        utils._stop_words_set = None

    def tearDown(self):
        utils._stop_words_set = self._original_stop_words

    def test_filter_stop_tokens_uses_loaded_words(self):
        utils._stop_words_set = {"the"}
        self.assertEqual(utils.filter_stop_tokens(["the", "answer"]), ["answer"])

    def test_missing_stopwords_are_reported_only_when_filtering_is_used(self):
        with mock.patch.object(utils, "_load_nltk_stop_words", side_effect=LookupError("missing")):
            with self.assertRaisesRegex(RuntimeError, "nltk.downloader stopwords"):
                utils.filter_stop_tokens(["answer"])


if __name__ == "__main__":
    unittest.main()
