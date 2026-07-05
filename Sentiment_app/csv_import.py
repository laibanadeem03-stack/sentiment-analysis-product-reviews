from __future__ import annotations

from typing import BinaryIO, TextIO

import pandas as pd


REVIEW_COLUMN_CANDIDATES = (
    "review_text",
    "review",
    "full_text",
    "tweet_text",
    "text",
    "comment",
    "message",
    "feedback",
    "content",
    "body",
)


class CsvReviewImportError(ValueError):
    """Raised when an uploaded CSV cannot provide review text."""


def detect_review_column(dataframe: pd.DataFrame) -> str:
    lower_to_original = {column.lower(): column for column in dataframe.columns}

    for candidate in REVIEW_COLUMN_CANDIDATES:
        if candidate in lower_to_original:
            return lower_to_original[candidate]

    for column in dataframe.columns:
        normalized = column.lower()
        if any(fragment in normalized for fragment in ("review", "text", "comment", "feedback")):
            return column

    raise CsvReviewImportError(
        "No review text column found. Use one of: "
        + ", ".join(REVIEW_COLUMN_CANDIDATES)
    )


def normalize_reviews(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    column = detect_review_column(dataframe)
    reviews = dataframe[column].fillna("").astype(str).str.strip()
    reviews = reviews[reviews != ""]

    if reviews.empty:
        raise CsvReviewImportError(f"Column '{column}' does not contain review text.")

    normalized = pd.DataFrame({"review_text": reviews.to_list()})
    return normalized, column


def read_reviews_csv(file_like: BinaryIO | TextIO) -> tuple[pd.DataFrame, str]:
    dataframe = pd.read_csv(file_like)
    return normalize_reviews(dataframe)
