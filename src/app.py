"""Web paneli ve REST API. Tüm veriler PostgreSQL'den okunur, oraya yazılır."""
import os
import uuid
from functools import lru_cache
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from .db import connect, read_df
from .features import FEATURES, fetch_customer
from .train import risk_level

ROOT = Path(__file__).resolve().parent.parent
app = Flask(__name__, template_folder=str(ROOT / "templates"))
app.json.ensure_ascii = False


@lru_cache(maxsize=2)
def load_model(path):
    return joblib.load(ROOT / path)


def score_customer(conn, customer_id):
    """Müşteriyi SQL ile okur, skorlar ve sonucu predictions tablosuna yazar."""
    run = conn.execute(
        "SELECT run_id, model_path, threshold FROM model_runs WHERE is_active").fetchone()
    if run is None:
        raise LookupError("Aktif model yok. Önce eğitimi çalıştırın.")
    run_id, path, threshold = run
    df = fetch_customer(conn, customer_id)
    if df.empty:
        raise LookupError("Müşteri bulunamadı.")
    p = float(load_model(path).predict_proba(df[FEATURES])[0, 1])
    level = risk_level(p, threshold)
    conn.execute(
        """INSERT INTO predictions
               (run_id, customer_id, churn_probability, predicted_churn, risk_level, source)
           VALUES (%s, %s, %s, %s, %s, 'canlı')
           ON CONFLICT (run_id, customer_id) DO UPDATE
           SET churn_probability = EXCLUDED.churn_probability,
               predicted_churn = EXCLUDED.predicted_churn,
               risk_level = EXCLUDED.risk_level, source = 'canlı', predicted_at = now()""",
        (run_id, customer_id, p, p >= threshold, level))
    return {"customer_id": customer_id, "run_id": run_id, "churn_probability": p,
            "risk_level": level, "threshold": threshold}


@app.errorhandler(LookupError)
def not_found(e):
    return jsonify(error=str(e)), 404


@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify(error=str(e)), 400


@app.get("/")
def index():
    with connect() as conn:
        services = conn.execute("SELECT service_code, name_tr FROM services ORDER BY name_tr").fetchall()
    return render_template("index.html", services=services)


@app.get("/api/summary")
def summary():
    with connect() as conn:
        q = lambda sql: read_df(conn, sql).to_dict("records")
        return jsonify(
            models=q("""SELECT DISTINCT ON (algorithm) run_id, algorithm, threshold, accuracy,
                               precision_ AS precision, recall, f1, roc_auc, is_active, n_train, n_test
                        FROM model_runs ORDER BY algorithm, run_id DESC"""),
            risk=q("SELECT risk_level, count(*) AS n FROM v_current_risk GROUP BY 1"),
            contracts=q("""SELECT contract_type, count(*) AS n,
                                  count(*) FILTER (WHERE risk_level = 'yüksek') AS high
                           FROM v_current_risk GROUP BY 1 ORDER BY 1"""),
            importances=q("""SELECT feature, importance FROM feature_importances
                             JOIN model_runs USING (run_id) WHERE is_active
                             ORDER BY importance DESC LIMIT 6"""),
            monthly_at_risk=float(conn.execute(
                """SELECT COALESCE(sum(monthly_charges), 0) FROM v_current_risk
                   WHERE risk_level = 'yüksek' AND churned IS NOT TRUE""").fetchone()[0]))


@app.get("/api/customers")
def customers():
    risk, contract = request.args.get("risk"), request.args.get("contract")
    search = request.args.get("q", "").strip()
    with connect() as conn:
        df = read_df(conn, """
            SELECT customer_id, churn_probability, risk_level, source, contract_type, tenure_months,
                   monthly_charges::float8 AS monthly_charges, churned
            FROM v_current_risk
            WHERE (%(r)s::text IS NULL OR risk_level = %(r)s)
              AND (%(c)s::text IS NULL OR contract_type = %(c)s)
              AND customer_id ILIKE %(q)s
            ORDER BY (source = 'canlı') DESC, churn_probability DESC LIMIT 12""",
                     {"r": risk or None, "c": contract or None, "q": f"%{search}%"})
    return jsonify(df.astype(object).where(df.notna(), None).to_dict("records"))


@app.post("/api/customers")
def add_customer():
    """Yeni müşteriyi ilişkisel tablolara ekler ve aynı işlemde skorlar."""
    d = request.get_json(force=True)
    try:
        tenure, monthly = int(d["tenure_months"]), float(d["monthly_charges"])
        contract, payment, internet = d["contract_type"], d["payment_method"], d["internet_service"]
    except (KeyError, TypeError, ValueError):
        raise ValueError("Eksik veya hatalı alan var.") from None
    if not (0 <= tenure <= 600 and 0 <= monthly <= 10000):
        raise ValueError("Süre veya ücret geçerli aralıkta değil.")
    if internet not in ("DSL", "Fiber optic", "No"):
        raise ValueError("Geçersiz internet türü.")
    cid = "YENI-" + uuid.uuid4().hex[:6].upper()
    phone = bool(d.get("phone_service", True))
    codes = set(d.get("services", []))
    if internet == "No":
        codes &= {"multiple_lines"}
    if not phone:
        codes -= {"multiple_lines"}

    with connect() as conn:
        ct = conn.execute("SELECT contract_type_id FROM contract_types WHERE name = %s", (contract,)).fetchone()
        pm = conn.execute("SELECT payment_method_id FROM payment_methods WHERE name = %s", (payment,)).fetchone()
        if not ct or not pm:
            raise ValueError("Geçersiz sözleşme veya ödeme yöntemi.")
        conn.execute("INSERT INTO customers VALUES (%s, %s, %s, %s, %s)",
                     (cid, "Male" if d.get("gender") == "Male" else "Female",
                      bool(d.get("senior_citizen")), bool(d.get("has_partner")), bool(d.get("has_dependents"))))
        conn.execute("INSERT INTO subscriptions VALUES (%s, %s, %s, %s, %s, %s, %s)",
                     (cid, ct[0], pm[0], tenure, bool(d.get("paperless_billing")), phone, internet))
        conn.execute("INSERT INTO billing VALUES (%s, %s, %s)", (cid, monthly, round(monthly * tenure, 2)))
        conn.execute("""INSERT INTO customer_services
                        SELECT %s, service_code FROM services WHERE service_code = ANY(%s)""",
                     (cid, list(codes)))
        result = score_customer(conn, cid)
    return jsonify(result), 201


@app.post("/api/customers/<customer_id>/score")
def rescore(customer_id):
    with connect() as conn:
        return jsonify(score_customer(conn, customer_id))


if __name__ == "__main__":
    app.run(host=os.getenv("APP_HOST", "127.0.0.1"), port=int(os.getenv("APP_PORT", "5000")))
