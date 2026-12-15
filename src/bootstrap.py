"""Docker açılışı: veri veya model yoksa hazırlar, sonra paneli başlatır."""
import os
from pathlib import Path

from . import benchmark, load_data, train
from .app import app
from .db import connect

ROOT = Path(__file__).resolve().parent.parent


def main():
    with connect() as conn:
        loaded = conn.execute("SELECT to_regclass('churn.customer_docs') IS NOT NULL").fetchone()[0]
    if not loaded:
        load_data.main()
    with connect() as conn:
        row = conn.execute("SELECT model_path FROM model_runs WHERE is_active").fetchone()
    if not row or not row[0] or not (ROOT / row[0]).exists():
        train.main()
        benchmark.main()
    app.run(host=os.getenv("APP_HOST", "127.0.0.1"), port=int(os.getenv("APP_PORT", "5000")))


if __name__ == "__main__":
    main()
