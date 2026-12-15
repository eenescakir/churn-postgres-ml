"""Adım 1: Ham veri setini ilişkisel tablolara ve JSONB dokümanlarına aktarır.

CSV dosyası yalnızca burada, ilk aktarımda okunur. Model eğitimi ve panel
veriyi her zaman PostgreSQL'den çeker.
"""
from pathlib import Path

import pandas as pd

from .db import connect

ROOT = Path(__file__).resolve().parent.parent
SERVICES = {
    "MultipleLines": ("multiple_lines", "Çoklu hat"),
    "OnlineSecurity": ("online_security", "Çevrimiçi güvenlik"),
    "OnlineBackup": ("online_backup", "Çevrimiçi yedekleme"),
    "DeviceProtection": ("device_protection", "Cihaz koruma"),
    "TechSupport": ("tech_support", "Teknik destek"),
    "StreamingTV": ("streaming_tv", "TV yayını"),
    "StreamingMovies": ("streaming_movies", "Film yayını"),
}


def copy_rows(cur, table, columns, rows):
    with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as cp:
        for row in rows:
            cp.write_row(row)


# Dokümanlar ilişkisel tablolardan üretilir; böylece iki yapı aynı veriyi taşır.
BUILD_DOCS = """
INSERT INTO customer_docs (customer_id, doc)
SELECT c.customer_id,
       jsonb_build_object(
         'gender', c.gender, 'senior_citizen', c.senior_citizen,
         'has_partner', c.has_partner, 'has_dependents', c.has_dependents,
         'subscription', jsonb_build_object(
            'tenure_months', s.tenure_months, 'contract_type', ct.name,
            'payment_method', pm.name, 'paperless_billing', s.paperless_billing,
            'phone_service', s.phone_service, 'internet_service', s.internet_service),
         'billing', jsonb_build_object(
            'monthly_charges', b.monthly_charges, 'total_charges', b.total_charges),
         'services', COALESCE((SELECT jsonb_agg(service_code ORDER BY service_code)
                               FROM customer_services cs
                               WHERE cs.customer_id = c.customer_id), '[]'::jsonb),
         'churned', l.churned)
FROM customers c
JOIN subscriptions s USING (customer_id)
JOIN contract_types ct USING (contract_type_id)
JOIN payment_methods pm USING (payment_method_id)
JOIN billing b USING (customer_id)
LEFT JOIN churn_labels l USING (customer_id)
"""


def main():
    df = pd.read_csv(ROOT / "data" / "telco_customer_churn.csv")
    yes = {c: df[c].eq("Yes").tolist() for c in df.columns}
    ids = df["customerID"].tolist()

    with connect() as conn, conn.cursor() as cur:
        cur.execute((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))

        for name in sorted(df["Contract"].unique()):
            cur.execute("INSERT INTO contract_types (name) VALUES (%s)", (name,))
        for name in sorted(df["PaymentMethod"].unique()):
            cur.execute("INSERT INTO payment_methods (name) VALUES (%s)", (name,))
        cur.executemany("INSERT INTO services VALUES (%s, %s)", list(SERVICES.values()))
        contracts = dict(cur.execute("SELECT name, contract_type_id FROM contract_types").fetchall())
        payments = dict(cur.execute("SELECT name, payment_method_id FROM payment_methods").fetchall())

        copy_rows(cur, "customers",
                  ["customer_id", "gender", "senior_citizen", "has_partner", "has_dependents"],
                  zip(ids, df["gender"], df["SeniorCitizen"].eq(1).tolist(),
                      yes["Partner"], yes["Dependents"]))
        copy_rows(cur, "subscriptions",
                  ["customer_id", "contract_type_id", "payment_method_id", "tenure_months",
                   "paperless_billing", "phone_service", "internet_service"],
                  zip(ids, df["Contract"].map(contracts).tolist(),
                      df["PaymentMethod"].map(payments).tolist(), df["tenure"].tolist(),
                      yes["PaperlessBilling"], yes["PhoneService"], df["InternetService"]))
        copy_rows(cur, "customer_services", ["customer_id", "service_code"],
                  ((cid, code) for col, (code, _) in SERVICES.items()
                   for cid, has in zip(ids, yes[col]) if has))
        # Boşluk karakteri içeren TotalCharges değerleri NULL olarak saklanır
        totals = [t.strip() or None for t in df["TotalCharges"].astype(str)]
        copy_rows(cur, "billing", ["customer_id", "monthly_charges", "total_charges"],
                  zip(ids, df["MonthlyCharges"].tolist(), totals))
        copy_rows(cur, "churn_labels", ["customer_id", "churned"], zip(ids, yes["Churn"]))
        cur.execute(BUILD_DOCS)

        print("Aktarılan kayıtlar:")
        for t in ("customers", "subscriptions", "customer_services", "billing",
                  "churn_labels", "customer_docs"):
            n = cur.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            print(f"  {t:<18} {n:>6}")

    with connect(autocommit=True) as conn:
        # İstatistikler ve GIN indeksinin bekleyen listesi güncellenir; ölçümler tutarlı olur
        conn.execute("VACUUM ANALYZE")


if __name__ == "__main__":
    main()
