import sys
import unittest
from io import StringIO
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "Sentiment_app"))

from csv_import import CsvReviewImportError, detect_review_column, normalize_reviews, read_reviews_csv


class CsvImportTest(unittest.TestCase):
    def test_detects_xquik_full_text_column(self):
        dataframe = pd.DataFrame({"full_text": ["Loved the launch"]})

        self.assertEqual(detect_review_column(dataframe), "full_text")

    def test_normalizes_non_empty_reviews(self):
        dataframe = pd.DataFrame({"comment": ["Great", " ", None, "Slow"]})

        normalized, column = normalize_reviews(dataframe)

        self.assertEqual(column, "comment")
        self.assertEqual(normalized["review_text"].to_list(), ["Great", "Slow"])

    def test_rejects_missing_text_columns(self):
        dataframe = pd.DataFrame({"rating": [5]})

        with self.assertRaises(CsvReviewImportError):
            normalize_reviews(dataframe)

    def test_reads_csv_uploads(self):
        normalized, column = read_reviews_csv(StringIO("tweet_text\nFast export\n"))

        self.assertEqual(column, "tweet_text")
        self.assertEqual(normalized["review_text"].to_list(), ["Fast export"])


if __name__ == "__main__":
    unittest.main()
