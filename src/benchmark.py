"""İlişkisel tablo ile JSONB doküman yapısını aynı sorgularla karşılaştırır."""
import time

import numpy as np

from .db import connect
from .features import FEATURES, fetch_training_data

REPEATS = 50
SCENARIOS = {
    "Tüm özelliklerin çekilmesi": {
        "ilişkisel": "SELECT * FROM v_features",
        "jsonb": "SELECT * FROM v_features_json",
    },
    "Tek müşterinin çekilmesi": {
        "ilişkisel": "SELECT * FROM v_features WHERE customer_id = '7590-VHVEG'",
        "jsonb": "SELECT * FROM v_features_json WHERE customer_id = '7590-VHVEG'",
    },
    "Sözleşmeye göre churn oranı": {
        "ilişkisel": """SELECT ct.name, avg(l.churned::int) FROM subscriptions s
                        JOIN contract_types ct USING (contract_type_id)
                        JOIN churn_labels l USING (customer_id) GROUP BY 1""",
        "jsonb": """SELECT doc->'subscription'->>'contract_type',
                           avg((doc->>'churned')::boolean::int)
                    FROM customer_docs GROUP BY 1""",
    },
    "İki yıllık sözleşme filtresi": {
        "ilişkisel": """SELECT s.customer_id FROM subscriptions s
                        JOIN contract_types ct USING (contract_type_id)
                        WHERE ct.name = 'Two year'""",
        "jsonb": """SELECT customer_id FROM customer_docs
                    WHERE doc @> '{"subscription": {"contract_type": "Two year"}}'""",
    },
}


def main():
    with connect() as conn:
        a = fetch_training_data(conn, "v_features")
        b = fetch_training_data(conn, "v_features_json")
        same = a[["customer_id", "churned"] + FEATURES].equals(b[["customer_id", "churned"] + FEATURES])
        print("İki yapıdan gelen özellik tablosu birebir aynı mı?", "Evet" if same else "HAYIR")

        for scenario, queries in SCENARIOS.items():
            times = {k: [] for k in queries}
            for i in range(REPEATS + 5):          # ilk 5 tur ısınma
                for structure, sql in queries.items():
                    t0 = time.perf_counter()
                    conn.execute(sql).fetchall()
                    if i >= 5:
                        times[structure].append((time.perf_counter() - t0) * 1000)
            for structure, t in times.items():
                med, p95 = float(np.median(t)), float(np.percentile(t, 95))
                conn.execute(
                    """INSERT INTO query_benchmarks (scenario, structure, repeats, median_ms, p95_ms)
                       VALUES (%s,%s,%s,%s,%s)""", (scenario, structure, REPEATS, med, p95))
                print(f"{scenario:<32}{structure:<11}medyan {med:8.3f} ms   p95 {p95:8.3f} ms")

        for label, tables in {
            "ilişkisel": ["customers", "subscriptions", "customer_services", "billing", "churn_labels"],
            "jsonb": ["customer_docs"],
        }.items():
            size = sum(conn.execute("SELECT pg_total_relation_size(%s::regclass)", (t,)).fetchone()[0]
                       for t in tables)
            print(f"Disk alanı (indeksler dahil) {label:<11}{size / 1024:8.0f} kB")


if __name__ == "__main__":
    main()
