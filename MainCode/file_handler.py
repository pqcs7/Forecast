"""Locate, download, load and split the weather dataset."""

import logging
from pathlib import Path

import gdown
import pandas as pd

logger = logging.getLogger(__name__)

DATA_PATH = Path(__file__).with_name("athens.csv")
GDRIVE_FILE_ID = "1jGSfgPkq_D144PdLDtfLVz7W6VXONWwu"
MISSING_MARKER = "---"

# Chronological split boundaries (start inclusive, end exclusive).
TRAIN_START = "2010-01-01"
VAL_START = "2020-01-01"
TEST_START = "2022-01-01"


def download_file(output_path=DATA_PATH):
    """Download the dataset from Google Drive and return its local path."""
    downloaded = gdown.download(
        id=GDRIVE_FILE_ID, output=str(output_path), quiet=True
    )
    if downloaded is None:
        raise RuntimeError(
            "Could not download athens.csv. Check that the Google Drive "
            "file is shared with anyone who has the link."
        )
    return downloaded


def resolve_data_file(file_path=None):
    """Return the CSV path to use.

    Uses ``file_path`` when given, otherwise the local ``athens.csv`` if it
    exists, and only then downloads it from Google Drive.
    """
    if file_path:
        return file_path
    if DATA_PATH.exists():
        return str(DATA_PATH)
    return download_file()


def load_data(file_path, date_col="Date"):
    """Read the CSV, mark placeholder values as missing and drop them.

    The placeholder is parsed as NaN while reading, so numeric columns are
    parsed straight to floats instead of strings that need converting.
    """
    df = pd.read_csv(
        file_path, parse_dates=[date_col], na_values=[MISSING_MARKER]
    )
    rows_before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = rows_before - len(df)
    if dropped:
        logger.warning(
            "Dropped %d of %d rows with missing values", dropped, rows_before
        )
    return df


def split_by_date_masks(df, date_col="Date"):
    """Return boolean (train, validation, test) masks based on the date.

    Half-open intervals are used so that no row is lost when the data has
    a time component (e.g. 2019-12-31 13:00).
    """
    dates = pd.to_datetime(df[date_col])
    train_mask = (dates >= TRAIN_START) & (dates < VAL_START)
    val_mask = (dates >= VAL_START) & (dates < TEST_START)
    test_mask = dates >= TEST_START
    return train_mask, val_mask, test_mask
