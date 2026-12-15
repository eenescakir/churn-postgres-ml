# PostgreSQL ve Makine Öğrenmesi ile Müşteri Kaybı Tahmini

Telekom müşterilerinin ayrılma (churn) riskini tahmin eden, PostgreSQL ile iki yönlü çalışan bir uygulama.
Model veriyi SQL ile çeker; metrikleri ve her müşterinin risk skorunu yeniden veritabanına yazar. Web paneli sonuçları veritabanından okur.

![Mimari](docs/mimari.png)

## Docker ile çalıştırma

```bash
docker compose up --build
```

İlk açılışta veri aktarılır ve modeller eğitilir. Günlükte `Running on` satırını görünce <http://localhost:5000> adresini açın.
5000 portu doluysa `.env` dosyasına `PANEL_PORT=5050` yazıp 5050 portunu kullanın. Docker'daki veritabanına bilgisayardan 5433 portuyla bağlanılır.
Her şeyi sıfırlamak için: `docker compose down -v`

## Yerel kurulum

Gerekenler: Python 3.12 veya üzeri, PostgreSQL 16.

```bash
# 1. Veritabanı (postgres yöneticisiyle)
psql -U postgres -c "CREATE ROLE churn_user LOGIN PASSWORD 'churn_pass'"
psql -U postgres -c "CREATE DATABASE churn_db OWNER churn_user"

# 2. Python ortamı
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Sırasıyla
python -m src.load_data            # şema ve veri (churn şemasını silip yeniden kurar)
python -m src.train                # eğitim, test, sonuçların yazılması
python -m src.benchmark            # ilişkisel tablo / JSONB karşılaştırması
python -m pytest                   # testler
python -m src.app                  # panel: http://localhost:5000
```

Bağlantı ayarları `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD` ortam değişkenleriyle değiştirilebilir.
Depodaki parola yalnızca yerel geliştirme içindir.

## Sonuçlar (test kümesi, 1.409 müşteri)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0,758 | 0,530 | 0,775 | 0,630 | 0,843 |
| **Random Forest (aktif)** | 0,759 | 0,534 | 0,741 | 0,620 | 0,844 |
| kNN | 0,774 | 0,562 | 0,663 | 0,609 | 0,833 |

Aktif model, test kümesine bakılmadan, eğitim kümesindeki 5 katlı çapraz doğrulama F1 değerine göre seçilir.

## Dosyalar

| Yol | Görev |
|---|---|
| `db/schema.sql` | Tablolar, kısıtlar, indeksler, görünümler |
| `src/load_data.py` | Veri setinin ilk aktarımı |
| `src/features.py` | SQL ile veri çekme ve ön işleme |
| `src/train.py` | Eğitim, test, sonuçların yazılması |
| `src/benchmark.py` | İlişkisel ve JSONB ölçümleri |
| `src/app.py`, `templates/` | REST API ve web paneli |
| `docs/` | Mimari ve ER diyagramları |

## Veri seti

Telco Customer Churn, IBM Sample Data Sets. Kaynak: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn),
kopyanın alındığı depo: [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (Apache 2.0).
