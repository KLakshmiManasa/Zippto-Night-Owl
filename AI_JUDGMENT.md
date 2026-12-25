# AI Judgment & Verification Log

This document records where AI assistance (Antigravity) accelerated the **Zippto Night Owl** analysis, how I independently verified every output against the raw data and business definitions, and real bugs caught and fixed during execution.

---

## 1. Where AI Helped

- **Pipeline scaffolding & boilerplate:** Generated clean, modular Python scripts (`src/clean_data.py`, `src/unit_economics.py`, `src/answer_questions.py`, `src/experiment_analysis.py`) and matching DuckDB SQL files (`sql/02_unit_econ.sql`, `sql/03_questions.sql`).
- **Statistical tooling & visualization:** Implemented Welch–Satterthwaite t-tests with 95% CIs, delta-method CIs for relative weekly lift, SRM chi-square checks, a publication-ready novelty trend chart (`assets/novelty_trend.png`), and the interactive Streamlit dashboard (`app.py` with `@st.cache_data` and Altair waterfall bridges).
- **Commercial framing:** Surfaced the break-even contrast between blended (`47.22` ord/SN) and unsubsidized control pricing (`37.11` ord/SN), showing that Bengaluru and Mumbai turn profitable at the ₹25 delivery fee while Hyderabad and Gurugram stay structurally unprofitable.

---

## 2. How I Verified Every Output

Because blindly trusting generated code risks silent metric drift, I required explicit profiling, reconciliation assertions, and independent cross-checks at every step:

1. **Trailing whitespace & inconsistent city spellings:** Profiled raw `orders.csv` values and found **13 distinct city strings** across 4 canonical cities, including **20,665 rows with trailing whitespace** (`'bengaluru '`: 11,624; `'hyderabad '`: 9,041) plus aliases (`Bangalore`, `BLR`, `Bombay`, `mumbai`, `Gurgaon`, `gurugram`, `Hyd`). Enforced explicit `.str.strip().str.lower().map(...)` with a hard assertion requiring zero unmapped values (**102,359 rows** standardized).
2. **UTC → IST midnight-shift audit:** Cross-tabulated `source_system` against trailing `'Z'` timestamps (`102,224` `legacy_pos` rows all ending in `'Z'`; `238,025` `app` rows already IST). Confirmed that **10,423 of 102,224 `legacy_pos` rows crossed midnight** when shifted `+05:30` from UTC to `Asia/Kolkata`, and raw `00:00–03:59` row counts shifted from **7,504** (misclassified in UTC) to **10,206** (correct IST). Spot-checked duplicate order `O0000129`: `2026-08-03 07:09:24` (`app`) matched `2026-08-03T01:39:24Z` (`legacy_pos`) to the exact second.
3. **Deduplication, test filtering & refund linkage:** Checked exact arithmetic (`340,249 - 3,702 dups - 900 remaining test - 8,661 cancelled - 10,005 refunded = 316,981` delivered orders) and verified that the **10,005** `-R` refund rows joined cleanly onto `DELIVERED` orders with **0 orphan refunds** and exact INR reconciliation (`₹3,374,553.45`).
4. **Full store-night grid & zero-order check:** Built the explicit `16 night-enabled stores × 56 nights = 896` store-night grid (`0` zero-order store-nights in this dataset; `₹2,060,800.00` total fixed store cost reconciled to order-level allocation to `< ₹0.0001`).
5. **SQL vs pandas cross-check:** Since `duckdb` was not installed in this environment, I executed an independent **in-memory SQLite SQL cross-check** mirroring `sql/03_questions.sql` inside `src/answer_questions.py` with hard assertions comparing pandas and SQL results for all 12 questions (0 discrepancies). I also explicitly documented that `duckdb` itself was not executed locally rather than assuming the `.sql` files ran.
6. **Dashboard & visual inspection:** Ran Streamlit `AppTest` smoke tests across default and edge-case filter combinations (`Since Launch`, `All 16 Weeks`, fixed cost toggle off, `Hyderabad + Night + free_delivery`) with `0` exceptions, and visually inspected `assets/novelty_trend.png` via image preview.

---

## 3. Real Mistakes AI Made — Caught and Fixed

### Primary Catch: False `p = 1.0000` on Zero-Variance Delivery Fee Test (`src/experiment_analysis.py`)
In the first run of `src/experiment_analysis.py`, the order-level table reported:
- `Delivery Fee / Order (INR): free_delivery = 0.00 | control = 25.00 | Diff = -25.00 | 95% CI [-25.00, -25.00] | p-value = 1.0000`

**Root cause:** Every `free_delivery` order had `delivery_fee = 0.0` and every `control` order had `delivery_fee = 25.0`, making `se_diff == 0.0`. The initial `else:` guard in `welch_summary()` blindly returned `p_val = 1.0` whenever `se_diff == 0` without checking whether `diff != 0`.  
**Fix:** Updated the branch to distinguish `diff == 0` (`t = 0.0, p = 1.0`) from deterministic non-zero differences (`t = sign(diff) * inf, p = 0.0`), re-ran the script, and verified `p = 0.00e+00`.

### Additional Catches Fixed Before Finalizing
- **DuckDB multi-statement CTE scoping (`sql/02_unit_econ.sql`):** Initial draft defined `WITH ...` CTEs once at the top and referenced them across four separate `SELECT` statements (which fails in DuckDB after statement 1) and wrapped `GENERATE_SERIES(...)` in `UNNEST(...)`. Refactored to `CREATE OR REPLACE TEMP VIEW` and table-function `FROM generate_series(...) AS t(dt)`.
- **Mismatched before/after refund baseline (`src/clean_data.py`):** The initial quality table compared post-dedup refunds (`total_refund_source`) in the "Before (Raw)" column instead of raw `orders.csv` refunds (`₹3,414,789.14` vs `₹3,374,553.45` after dedup). Corrected to compute `raw_refund_gmv` directly from raw `orders.csv`.
- **Chart label & spacing bugs (`assets/novelty_trend.png`):** Visual inspection caught `-0.0%` rendered at Launch Week 8 (`-0.03%` formatted with `+.1f`) and tight spacing between the main title and subtitle. Adjusted annotation formatting (`abs(lift) < 0.05 -> "0.0%"`) and figure margins, then re-inspected the regenerated PNG.
