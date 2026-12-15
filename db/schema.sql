-- Müşteri kaybı (churn) tahmin sistemi: PostgreSQL şeması
DROP SCHEMA IF EXISTS churn CASCADE;
CREATE SCHEMA churn;
SET search_path TO churn;

-- 1) Kaynak veri: 3NF ilişkisel model ------------------------------------
CREATE TABLE contract_types (
    contract_type_id SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name             TEXT NOT NULL UNIQUE
);
CREATE TABLE payment_methods (
    payment_method_id SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name              TEXT NOT NULL UNIQUE
);
CREATE TABLE services (
    service_code TEXT PRIMARY KEY,
    name_tr      TEXT NOT NULL
);

CREATE TABLE customers (
    customer_id    TEXT PRIMARY KEY,
    gender         TEXT    NOT NULL CHECK (gender IN ('Female', 'Male')),
    senior_citizen BOOLEAN NOT NULL,
    has_partner    BOOLEAN NOT NULL,
    has_dependents BOOLEAN NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE subscriptions (
    customer_id       TEXT PRIMARY KEY REFERENCES customers ON DELETE CASCADE,
    contract_type_id  SMALLINT NOT NULL REFERENCES contract_types,
    payment_method_id SMALLINT NOT NULL REFERENCES payment_methods,
    tenure_months     INTEGER  NOT NULL CHECK (tenure_months >= 0),
    paperless_billing BOOLEAN  NOT NULL,
    phone_service     BOOLEAN  NOT NULL,
    internet_service  TEXT     NOT NULL CHECK (internet_service IN ('DSL', 'Fiber optic', 'No'))
);

-- Çoka-çok ilişki: müşteri <-> ek hizmet
CREATE TABLE customer_services (
    customer_id  TEXT NOT NULL REFERENCES customers ON DELETE CASCADE,
    service_code TEXT NOT NULL REFERENCES services,
    PRIMARY KEY (customer_id, service_code)
);

CREATE TABLE billing (
    customer_id     TEXT PRIMARY KEY REFERENCES customers ON DELETE CASCADE,
    monthly_charges NUMERIC(8,2)  NOT NULL CHECK (monthly_charges >= 0),
    total_charges   NUMERIC(10,2)            -- kaynakta boş olan 11 kayıt NULL kalır
);

-- Gerçekleşen sonuç. Yeni müşterinin etiketi olmadığı için ayrı tablodadır.
CREATE TABLE churn_labels (
    customer_id TEXT PRIMARY KEY REFERENCES customers ON DELETE CASCADE,
    churned     BOOLEAN NOT NULL
);

-- 2) Aynı verinin doküman (JSONB) karşılığı: yapı karşılaştırması için ----
CREATE TABLE customer_docs (
    customer_id TEXT PRIMARY KEY REFERENCES customers ON DELETE CASCADE,
    doc         JSONB NOT NULL
);

-- 3) Model çıktıları -------------------------------------------------------
CREATE TABLE model_runs (
    run_id       INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    algorithm    TEXT NOT NULL,
    params       JSONB NOT NULL,
    threshold    DOUBLE PRECISION NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    n_train      INTEGER NOT NULL,
    n_test       INTEGER NOT NULL,
    cv_f1        DOUBLE PRECISION NOT NULL,
    accuracy     DOUBLE PRECISION NOT NULL,
    precision_   DOUBLE PRECISION NOT NULL,
    recall       DOUBLE PRECISION NOT NULL,
    f1           DOUBLE PRECISION NOT NULL,
    roc_auc      DOUBLE PRECISION NOT NULL,
    tn INTEGER NOT NULL, fp INTEGER NOT NULL, fn INTEGER NOT NULL, tp INTEGER NOT NULL,
    fit_seconds  DOUBLE PRECISION NOT NULL,
    model_path   TEXT,
    is_active    BOOLEAN NOT NULL DEFAULT FALSE,
    trained_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Aynı anda en fazla bir aktif model olabilir
CREATE UNIQUE INDEX uq_one_active_model ON model_runs (is_active) WHERE is_active;

CREATE TABLE predictions (
    run_id            INTEGER NOT NULL REFERENCES model_runs ON DELETE CASCADE,
    customer_id       TEXT    NOT NULL REFERENCES customers ON DELETE CASCADE,
    churn_probability DOUBLE PRECISION NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    predicted_churn   BOOLEAN NOT NULL,
    risk_level        TEXT NOT NULL CHECK (risk_level IN ('düşük', 'orta', 'yüksek')),
    source            TEXT NOT NULL CHECK (source IN ('cv', 'test', 'canlı')),
    predicted_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, customer_id)
);

CREATE TABLE feature_importances (
    run_id     INTEGER NOT NULL REFERENCES model_runs ON DELETE CASCADE,
    feature    TEXT NOT NULL,
    importance DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (run_id, feature)
);

CREATE TABLE query_benchmarks (
    benchmark_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    scenario     TEXT NOT NULL,
    structure    TEXT NOT NULL CHECK (structure IN ('ilişkisel', 'jsonb')),
    repeats      INTEGER NOT NULL,
    median_ms    DOUBLE PRECISION NOT NULL,
    p95_ms       DOUBLE PRECISION NOT NULL,
    measured_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 4) İndeksler -------------------------------------------------------------
CREATE INDEX ix_subscriptions_contract ON subscriptions (contract_type_id);
CREATE INDEX ix_billing_monthly        ON billing (monthly_charges);
CREATE INDEX ix_predictions_risk       ON predictions (run_id, churn_probability DESC);
CREATE INDEX ix_docs_gin               ON customer_docs USING GIN (doc jsonb_path_ops);

-- 5) Görünümler ------------------------------------------------------------
-- Modelin okuduğu tek kaynak. Satır = müşteri, sütun = özellik.
CREATE VIEW v_features AS
SELECT c.customer_id,
       c.gender,
       c.senior_citizen::int    AS senior_citizen,
       c.has_partner::int       AS has_partner,
       c.has_dependents::int    AS has_dependents,
       s.tenure_months,
       s.paperless_billing::int AS paperless_billing,
       s.phone_service::int     AS phone_service,
       s.internet_service,
       ct.name                  AS contract_type,
       pm.name                  AS payment_method,
       b.monthly_charges::float8 AS monthly_charges,
       b.total_charges::float8   AS total_charges,
       COALESCE(cs.multiple_lines, 0)    AS multiple_lines,
       COALESCE(cs.online_security, 0)   AS online_security,
       COALESCE(cs.online_backup, 0)     AS online_backup,
       COALESCE(cs.device_protection, 0) AS device_protection,
       COALESCE(cs.tech_support, 0)      AS tech_support,
       COALESCE(cs.streaming_tv, 0)      AS streaming_tv,
       COALESCE(cs.streaming_movies, 0)  AS streaming_movies,
       l.churned::int           AS churned
FROM customers c
JOIN subscriptions   s  USING (customer_id)
JOIN contract_types  ct USING (contract_type_id)
JOIN payment_methods pm USING (payment_method_id)
JOIN billing         b  USING (customer_id)
LEFT JOIN (
    SELECT customer_id,
           max((service_code = 'multiple_lines')::int)    AS multiple_lines,
           max((service_code = 'online_security')::int)   AS online_security,
           max((service_code = 'online_backup')::int)     AS online_backup,
           max((service_code = 'device_protection')::int) AS device_protection,
           max((service_code = 'tech_support')::int)      AS tech_support,
           max((service_code = 'streaming_tv')::int)      AS streaming_tv,
           max((service_code = 'streaming_movies')::int)  AS streaming_movies
    FROM customer_services
    GROUP BY customer_id
) cs USING (customer_id)
LEFT JOIN churn_labels l USING (customer_id);

-- Aynı sütunlar, bu kez JSONB dokümanından
CREATE VIEW v_features_json AS
SELECT d.customer_id,
       d.doc->>'gender'                                    AS gender,
       (d.doc->>'senior_citizen')::boolean::int            AS senior_citizen,
       (d.doc->>'has_partner')::boolean::int               AS has_partner,
       (d.doc->>'has_dependents')::boolean::int            AS has_dependents,
       (d.doc->'subscription'->>'tenure_months')::int      AS tenure_months,
       (d.doc->'subscription'->>'paperless_billing')::boolean::int AS paperless_billing,
       (d.doc->'subscription'->>'phone_service')::boolean::int     AS phone_service,
       d.doc->'subscription'->>'internet_service'          AS internet_service,
       d.doc->'subscription'->>'contract_type'             AS contract_type,
       d.doc->'subscription'->>'payment_method'            AS payment_method,
       (d.doc->'billing'->>'monthly_charges')::float8      AS monthly_charges,
       (d.doc->'billing'->>'total_charges')::float8        AS total_charges,
       (d.doc->'services' ? 'multiple_lines')::int         AS multiple_lines,
       (d.doc->'services' ? 'online_security')::int        AS online_security,
       (d.doc->'services' ? 'online_backup')::int          AS online_backup,
       (d.doc->'services' ? 'device_protection')::int      AS device_protection,
       (d.doc->'services' ? 'tech_support')::int           AS tech_support,
       (d.doc->'services' ? 'streaming_tv')::int           AS streaming_tv,
       (d.doc->'services' ? 'streaming_movies')::int       AS streaming_movies,
       (d.doc->>'churned')::boolean::int                   AS churned
FROM customer_docs d;

-- Panelin okuduğu güncel risk listesi (yalnızca aktif model)
CREATE VIEW v_current_risk AS
SELECT p.customer_id, p.churn_probability, p.predicted_churn, p.risk_level,
       p.source, p.predicted_at, ct.name AS contract_type,
       s.tenure_months, s.internet_service, b.monthly_charges, l.churned
FROM predictions p
JOIN model_runs m ON m.run_id = p.run_id AND m.is_active
JOIN subscriptions s USING (customer_id)
JOIN contract_types ct USING (contract_type_id)
JOIN billing b USING (customer_id)
LEFT JOIN churn_labels l USING (customer_id);
