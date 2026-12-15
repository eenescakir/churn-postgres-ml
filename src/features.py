"""Adım 2-3: Veriyi SQL ile çekme ve ön işleme."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .db import read_df

NUMERIC = ["tenure_months", "monthly_charges", "total_charges"]
CATEGORICAL = ["gender", "internet_service", "contract_type", "payment_method"]
BINARY = ["senior_citizen", "has_partner", "has_dependents", "paperless_billing",
          "phone_service", "multiple_lines", "online_security", "online_backup",
          "device_protection", "tech_support", "streaming_tv", "streaming_movies"]
FEATURES = NUMERIC + CATEGORICAL + BINARY


def clean(df):
    """Faturası henüz kesilmemiş (tenure = 0) müşterilerin boş toplamı 0'dır."""
    df = df.copy()
    df["total_charges"] = df["total_charges"].astype(float)
    new_customer = df["total_charges"].isna() & df["tenure_months"].eq(0)
    df.loc[new_customer, "total_charges"] = 0.0
    if df[FEATURES].isna().any().any():
        raise ValueError("Beklenmeyen eksik değer var")
    return df


def fetch_training_data(conn, view="v_features"):
    if view not in ("v_features", "v_features_json"):
        raise ValueError(view)
    return clean(read_df(
        conn, f"SELECT * FROM {view} WHERE churned IS NOT NULL ORDER BY customer_id"))


def fetch_customer(conn, customer_id):
    return clean(read_df(
        conn, "SELECT * FROM v_features WHERE customer_id = %s", (customer_id,)))


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])
