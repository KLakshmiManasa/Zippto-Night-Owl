# Zippto Night Owl — Data Analyst Project (v1.1)

**Live Dashboard:** https://zippto-night-owl-d8wnpm6efve7wwbvcd45d8.streamlit.app/

End-to-end analytics pipeline, DuckDB SQL queries, statistical experiment evaluation, interactive Streamlit dashboard, and CFO recommendation memo for **Zippto Night Owl** (`00:00–03:59` IST delivery launch, 16 weeks starting `2026-08-03`, night delivery launched `2026-09-28`).

---

## Executive Findings

| Area | Key Metric / Result |
| --- | --- |
| **Recommendation** | **Keep Bengaluru & Mumbai (restore ₹25 fee; end `free_delivery` subsidy). Pause/restructure Hyderabad & Gurugram.** |
| **Cleaned Dataset** | `340,249` raw → **`316,981` delivered orders** (`3,702` duplicates removed, `900` remaining test orders removed, `102,224` UTC rows converted to naive IST, `10,005` `-R` refunds joined as `refund_gmv`, 13 city spellings → 4 canonical cities). |
| **Scale & Service** | Since launch (`2026-09-28` to `2026-11-22`): `173,726` orders (`29,343` night = **`16.89%`**), Net GMV **`₹95,121,024.41`**, night repeat rate **`85.72%`**, night on-time **`80.31%`** vs day **`66.58%`**, night refund rate **`2.72%`** vs day **`1.81%`**. |
| **Unit Economics** | Night CM/order: **`-₹21.52`** (`₹113.71` net rev − `₹58.00` rider − `₹7.00` pkg − `₹70.23` fixed store cost) vs Day **`+₹97.17`**. Break-even: **`47.22` ord/SN** blended vs **`37.11` ord/SN** at ₹25 fee (`control`). |
| **City Loss Concentration** | 8-week night loss: **`-₹631,513.43`**. **Hyderabad (`-₹52.14`/ord)** and **Gurugram (`-₹50.65`/ord)** drive **83.8%** (`-₹529,276.13`; ~`₹3.44M/yr`). At ₹25 fee, **Bengaluru (`+₹10.67`/ord)** and **Mumbai (`+₹4.52`/ord)** turn profitable. |
| **Experiment & Novelty** | SRM passed (`p = 0.3389`). Pooled lift **`+14.85%`** (`p = 1.66e-10`) cut pre-store CM by **`-₹12.48`/user (`-30.96%`)**. Lift decayed **`-4.26 pp/week`** (`R² = 0.814`, `p = 0.0022`): **`+36.57%`** (LW1) → **`-0.03%`** (LW8, `p = 0.9940`). |
| **Bonus: Halo & Forecast** | No significant daytime halo effect (`DiD = -0.0530` day orders/user, `p = 0.0889`; randomized `p = 0.1252`). 4-week linear trend forecast (LW9–LW12): **`13,433` night orders** (`-5.93%` vs LW5–LW8); Bengaluru (`39.7` ord/SN) & Mumbai (`37.9` ord/SN) stay above ₹25-fee break-even while Gurugram (`22.4`) & Hyderabad (`20.1`) stay below. |

---

## Repository Structure

```text
├── app.py                        # Interactive Streamlit dashboard
├── requirements.txt              # Python & Streamlit Community Cloud dependencies
├── .gitignore                    # Ignores __pycache__, .venv, *.zip, secrets
├── CFO_MEMO.md                   # 1-page executive decision memo
├── AI_JUDGMENT.md                # Verification log & real bugs caught/fixed
├── REPORT_TABLES.md              # All 12 business questions with answers & SQL
├── questions.md                  # Official 12 business questions & definitions
├── src/
│   ├── clean_data.py             # Raw CSV/JSON cleaning -> data/clean_orders.parquet
│   ├── unit_economics.py         # Margin model -> data/orders_with_margin.parquet
│   ├── answer_questions.py       # Answers Q1–Q12 -> REPORT_TABLES.md (+ SQLite cross-check)
│   ├── experiment_analysis.py    # SRM, Welch t-tests, novelty decay -> assets/novelty_trend.png
│   └── bonus_analysis.py         # Halo effect (DiD) & 4-week city demand forecast
├── sql/
│   ├── 02_unit_econ.sql          # DuckDB SQL unit economics & break-even queries
│   └── 03_questions.sql          # DuckDB SQL queries for Q1–Q12
├── data/
│   ├── clean_orders.parquet      # Cleaned delivered orders (316,981 rows)
│   └── orders_with_margin.parquet# Enriched orders with unit economics (316,981 rows)
└── assets/
    └── novelty_trend.png         # 2-panel LW1–LW8 novelty decay chart
```

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Analytics Pipeline
```bash
python src/clean_data.py
python src/unit_economics.py
python src/answer_questions.py
python src/experiment_analysis.py
python src/bonus_analysis.py
```

*(Optional — run DuckDB SQL scripts directly if DuckDB CLI is installed:)*
```bash
duckdb -c ".read sql/02_unit_econ.sql"
duckdb -c ".read sql/03_questions.sql"
```

### 3. Launch the Interactive Dashboard
```bash
streamlit run app.py
```

### Streamlit Community Cloud Deployment
- **Live URL:** https://zippto-night-owl-d8wnpm6efve7wwbvcd45d8.streamlit.app/
- Connected to `KLakshmiManasa/Zippto-Night-Owl`, branch `main`, main file `app.py`, with `requirements.txt` in the repo root.
- `data/orders_with_margin.parquet`, `stores.csv`, and `experiment_assignment.csv` remain committed (not excluded by `.gitignore`).

---

## Dataset Reference
- **Zippto Night Owl dataset (v1.1)** — India AI Open, Round 2, Data Analyst (Build): `orders.csv`, `customers.csv`, `stores.csv`, `riders.csv`, `experiment_assignment.csv`, `cost_rider_by_hour.csv`, `cost_sheet.json`, `questions.md`.
