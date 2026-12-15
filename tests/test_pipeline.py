"""Çalışan ve eğitilmiş bir veritabanı gerektirir (load_data + train sonrası)."""
import pytest

from src.app import app
from src.db import connect
from src.features import FEATURES, fetch_training_data


@pytest.fixture
def conn():
    with connect() as c:
        yield c


@pytest.fixture
def client():
    return app.test_client()


NEW = {"contract_type": "Month-to-month", "payment_method": "Electronic check",
       "internet_service": "Fiber optic", "tenure_months": 1, "monthly_charges": 90,
       "services": ["streaming_tv"], "paperless_billing": True}


def test_both_structures_give_same_features(conn):
    cols = ["customer_id", "churned"] + FEATURES
    a, b = fetch_training_data(conn), fetch_training_data(conn, "v_features_json")
    assert len(a) == 7043 and a[cols].equals(b[cols])


def test_missing_totals_stay_null_in_db_and_are_cleaned(conn):
    assert conn.execute("""SELECT count(*) FROM billing b JOIN churn_labels USING (customer_id)
                           WHERE total_charges IS NULL""").fetchone()[0] == 11
    assert not fetch_training_data(conn)[FEATURES].isna().any().any()


def test_stored_metrics_match_stored_predictions(conn):
    """model_runs metrikleri, predictions tablosundan SQL ile yeniden hesaplanır.
    Aktif model hariç: panelden yeniden skorlanan satırların kaynağı değişir."""
    rows = conn.execute("""
        SELECT m.accuracy, m.recall, m.tp + m.fp + m.fn + m.tn, m.n_test,
               avg((p.predicted_churn = l.churned)::int)::float8,
               (count(*) FILTER (WHERE p.predicted_churn AND l.churned))::float8
                 / count(*) FILTER (WHERE l.churned)
        FROM model_runs m JOIN predictions p USING (run_id) JOIN churn_labels l USING (customer_id)
        WHERE p.source = 'test' AND NOT m.is_active GROUP BY m.run_id""").fetchall()
    assert rows
    for acc, rec, total, n_test, acc_sql, rec_sql in rows:
        assert total == n_test
        assert acc == pytest.approx(acc_sql) and rec == pytest.approx(rec_sql)


def test_new_customer_is_scored_and_persisted(conn, client):
    res = client.post("/api/customers", json=NEW)
    assert res.status_code == 201
    body = res.get_json()
    try:
        p, src = conn.execute("""SELECT churn_probability, source FROM predictions
                                 WHERE run_id = %s AND customer_id = %s""",
                              (body["run_id"], body["customer_id"])).fetchone()
        assert p == pytest.approx(body["churn_probability"]) and src == "canlı"
    finally:
        conn.execute("DELETE FROM customers WHERE customer_id = %s", (body["customer_id"],))


@pytest.mark.parametrize("bad", [{"tenure_months": -1}, {"contract_type": "x"},
                                 {"monthly_charges": "abc"}, {"internet_service": "x"}])
def test_invalid_input_is_rejected_without_writing(conn, client, bad):
    before = conn.execute("SELECT count(*) FROM customers").fetchone()[0]
    assert client.post("/api/customers", json=NEW | bad).status_code == 400
    assert conn.execute("SELECT count(*) FROM customers").fetchone()[0] == before


def test_unknown_customer_returns_404(client):
    assert client.post("/api/customers/YOK/score").status_code == 404
