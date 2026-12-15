"""Veritabanı bağlantısı. Ayarlar ortam değişkenlerinden okunur."""
import os

import pandas as pd
import psycopg


def connect(**kwargs):
    return psycopg.connect(
        host=os.getenv("PGHOST", "localhost"),
        port=os.getenv("PGPORT", "5432"),
        dbname=os.getenv("PGDATABASE", "churn_db"),
        user=os.getenv("PGUSER", "churn_user"),
        password=os.getenv("PGPASSWORD", "churn_pass"),
        options="-c search_path=churn",
        **kwargs,
    )


def read_df(conn, sql, params=None):
    """SQL sonucunu DataFrame olarak döndürür."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
