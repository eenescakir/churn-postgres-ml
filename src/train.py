"""Adım 4-6: Modelleri eğitir, test eder ve sonuçları PostgreSQL'e yazar."""
import time
from pathlib import Path

import joblib
import numpy as np
from psycopg.types.json import Jsonb
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .db import connect
from .features import FEATURES, fetch_training_data, make_preprocessor

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
MODELS = {
    "Logistic Regression": (LogisticRegression, {"C": 1.0, "max_iter": 2000}),
    "Random Forest": (RandomForestClassifier,
                      {"n_estimators": 400, "min_samples_leaf": 5, "random_state": SEED}),
    "kNN": (KNeighborsClassifier, {"n_neighbors": 35}),
}


def risk_level(p, threshold):
    """yüksek: model 'ayrılır' diyor; orta: eşiğin en az yarısı; düşük: kalanlar."""
    return "yüksek" if p >= threshold else "orta" if p >= threshold / 2 else "düşük"


def best_threshold(y, proba):
    """F1 değerini en büyüten karar eşiği."""
    prec, rec, thr = precision_recall_curve(y, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def main():
    with connect() as conn:
        t0 = time.perf_counter()
        df = fetch_training_data(conn)
        print(f"PostgreSQL'den {len(df)} satır çekildi ({time.perf_counter() - t0:.3f} sn)")

        X, y = df[FEATURES], df["churned"].astype(int).to_numpy()
        tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y,
                                  random_state=SEED)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        results = []

        for name, (cls, params) in MODELS.items():
            pipe = Pipeline([("prep", make_preprocessor()), ("clf", cls(**params))])
            # Eşik ve model seçimi yalnızca eğitim kümesindeki çapraz doğrulamayla yapılır
            oof = cross_val_predict(pipe, X.iloc[tr], y[tr], cv=cv, method="predict_proba")[:, 1]
            thr, cv_f1 = best_threshold(y[tr], oof)
            t0 = time.perf_counter()
            pipe.fit(X.iloc[tr], y[tr])
            fit_s = time.perf_counter() - t0
            p_te = pipe.predict_proba(X.iloc[te])[:, 1]
            pred = p_te >= thr
            tn, fp, fn, tp = (int(v) for v in confusion_matrix(y[te], pred).ravel())
            results.append(dict(
                algorithm=name, params=params, threshold=thr, cv_f1=cv_f1,
                accuracy=accuracy_score(y[te], pred), precision_=precision_score(y[te], pred),
                recall=recall_score(y[te], pred), f1=f1_score(y[te], pred),
                roc_auc=roc_auc_score(y[te], p_te), tn=tn, fp=fp, fn=fn, tp=tp,
                fit_seconds=fit_s, pipe=pipe, oof=oof, p_te=p_te))

        best = max(results, key=lambda r: r["cv_f1"])
        conn.execute("UPDATE model_runs SET is_active = FALSE WHERE is_active")
        for r in results:
            run_id = conn.execute(
                """INSERT INTO model_runs (algorithm, params, threshold, n_train, n_test, cv_f1,
                       accuracy, precision_, recall, f1, roc_auc, tn, fp, fn, tp, fit_seconds,
                       is_active)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   RETURNING run_id""",
                (r["algorithm"], Jsonb(r["params"]), r["threshold"], len(tr), len(te),
                 r["cv_f1"], float(r["accuracy"]), float(r["precision_"]), float(r["recall"]),
                 float(r["f1"]), float(r["roc_auc"]), r["tn"], r["fp"], r["fn"], r["tp"],
                 r["fit_seconds"], r is best)).fetchone()[0]

            # Eğitim müşterilerine, onları görmemiş kat modelinin tahmini yazılır ('cv')
            with conn.cursor().copy(
                    """COPY predictions (run_id, customer_id, churn_probability,
                       predicted_churn, risk_level, source) FROM STDIN""") as cp:
                for idx, proba, src in ((tr, r["oof"], "cv"), (te, r["p_te"], "test")):
                    for cid, p in zip(df["customer_id"].iloc[idx], proba):
                        p = min(max(float(p), 0.0), 1.0)
                        cp.write_row((run_id, cid, p, p >= r["threshold"],
                                      risk_level(p, r["threshold"]), src))

            if r is best:
                path = f"models/run_{run_id}.joblib"
                (ROOT / "models").mkdir(exist_ok=True)
                joblib.dump(r["pipe"], ROOT / path)
                conn.execute("UPDATE model_runs SET model_path = %s WHERE run_id = %s",
                             (path, run_id))
                imp = permutation_importance(r["pipe"], X.iloc[te], y[te], scoring="roc_auc",
                                             n_repeats=10, random_state=SEED)
                conn.cursor().executemany(
                    "INSERT INTO feature_importances VALUES (%s,%s,%s)",
                    [(run_id, f, float(v)) for f, v in zip(FEATURES, imp.importances_mean)])

        print(f"\n{'Model':<21}{'Eşik':>6}{'CV F1':>8}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}{'AUC':>8}")
        for r in results:
            print(f"{r['algorithm']:<21}{r['threshold']:>6.3f}{r['cv_f1']:>8.4f}{r['accuracy']:>8.4f}"
                  f"{r['precision_']:>8.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}{r['roc_auc']:>8.4f}"
                  f"{'  <- aktif' if r is best else ''}")
        print(f"\nTahminler 'predictions' tablosuna yazıldı: {len(results)} x {len(df)} satır")


if __name__ == "__main__":
    main()
