import gdown
import numpy as np
import pandas as pd
from pathlib import Path


def dowload_file():
    file_path = Path(__file__).with_name("athens.csv")
    downloaded_path = gdown.download(
        id="1jGSfgPkq_D144PdLDtfLVz7W6VXONWwu",
        output=str(file_path),
        quiet=False,
    )
    if downloaded_path is None:
        raise RuntimeError(
            "Could not download athens.csv. Check that the Google Drive file "
            "is shared with anyone who has the link."
        )
    try:
        return main(downloaded_path)
    except NameError:
        return downloaded_path


def download_file():
    return dowload_file()


def load_data(file_path, date_col="Date"):
    df = pd.read_csv(file_path, parse_dates=[date_col])
    # Replace placeholder missing values and drop fully empty rows
    df = df.replace("---", np.nan)
    df = df.dropna().reset_index(drop=True)
    return df


def split_by_date_masks(df, date_col="Date"):
    dates = pd.to_datetime(df[date_col])
    train_mask = (dates >= "2010-01-01") & (dates <= "2019-12-31")
    val_mask = (dates >= "2020-01-01") & (dates <= "2021-12-31")
    test_mask = (dates >= "2022-01-01")
    return train_mask, test_mask, val_mask




