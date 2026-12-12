import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REVIEWS_PATH = DATA_DIR / "Health_and_Personal_Care.jsonl"
META_PATH = DATA_DIR / "meta_Health_and_Personal_Care.jsonl"

MIN_VALID_PRICE = 1.00
MAX_VALID_PRICE = 1000.00

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_COLS = ["review_text", "price"]


def load_reviews(path=REVIEWS_PATH):
    df = pd.read_json(path, lines=True)
    return df[["rating", "title", "text", "parent_asin"]]


def load_meta(path=META_PATH):
    meta = pd.read_json(path, lines=True)
    meta = meta[["parent_asin", "price"]].drop_duplicates("parent_asin")
    meta["price"] = pd.to_numeric(meta["price"], errors="coerce")
    return meta


def clean_price(price):
    """Set prices outside [MIN_VALID_PRICE, MAX_VALID_PRICE] to NaN."""
    price = price.astype(float)
    invalid = (price < MIN_VALID_PRICE) | (price > MAX_VALID_PRICE)
    return price.mask(invalid, np.nan)


def load_dataset(reviews_path=REVIEWS_PATH, meta_path=META_PATH):
    """Return one row per non-3-star review with review_text, price, parent_asin, raw_price, rating, label."""
    reviews = load_reviews(reviews_path)
    reviews = reviews[reviews["rating"] != 3].copy()
    reviews["label"] = (reviews["rating"] >= 4).astype(int)

    meta = load_meta(meta_path)
    df = reviews.merge(meta, on="parent_asin", how="left", validate="many_to_one")
    df = df.rename(columns={"price": "raw_price"})
    df["price"] = clean_price(df["raw_price"])

    df["review_text"] = (
        df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str)
    ).str.strip()

    cols = ["review_text", "price", "parent_asin", "raw_price", "rating", "label"]
    return df[cols].reset_index(drop=True)


def split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Single stratified 80/20 split. Returns (train_df, test_df); both keep parent_asin for grouping."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=random_state
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def stratified_subsample(df, n, random_state=RANDOM_STATE):
    """Stratified subsample of n rows."""
    if n is None or n >= len(df):
        return df
    sub, _ = train_test_split(
        df, train_size=n, stratify=df["label"], random_state=random_state
    )
    return sub.reset_index(drop=True)
