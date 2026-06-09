"""
Pré-processamento dos dados de vendas (Black Friday).

Remove atributos não generalizáveis (IDs, gênero, data bruta, produto)
e deriva período do dia a partir da hora da compra.
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dados" / "retail_black_friday_sales_100k.csv"

COLS_DROP = [
    "transaction_id",
    "customer_id",
    "product_id",
    "gender",
    "purchase_date",
]

CATEGORICAL_BASE = ["city", "customer_segment", "purchase_period"]
NUMERIC_BASE = [
    "original_price",
    "discount_pct",
    "final_price",
    "quantity",
    "purchase_amount",
    "is_weekend",
    "is_black_friday",
]

TARGET_CATEGORY = "product_category"
TARGET_PAYMENT = "payment_method"
TARGET_AGE = "age_group"


def hour_to_period(hour: int) -> str:
    if hour <= 5:
        return "madrugada"
    if hour <= 11:
        return "manha"
    if hour <= 17:
        return "tarde"
    return "noite"


def load_and_prepare(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["purchase_period"] = df["purchase_hour"].apply(hour_to_period)
    df = df.drop(columns=COLS_DROP + ["purchase_hour"])
    return df


def features_for_category(df: pd.DataFrame) -> pd.DataFrame:
    return df[CATEGORICAL_BASE + NUMERIC_BASE]


def features_for_payment(df: pd.DataFrame) -> pd.DataFrame:
    return df[CATEGORICAL_BASE + NUMERIC_BASE + [TARGET_CATEGORY]]


def features_for_age(df: pd.DataFrame) -> pd.DataFrame:
    return df[CATEGORICAL_BASE + NUMERIC_BASE + [TARGET_CATEGORY, TARGET_PAYMENT]]
