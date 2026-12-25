# Executive Memo — Zippto Night Owl (`00:00–03:59` IST)

**To:** Chief Financial Officer  
**From:** Data Analytics Team  
**Date:** 25 December 2026  
**Live Dashboard:** https://zippto-night-owl-d8wnpm6efve7wwbvcd45d8.streamlit.app/  
**Subject:** Night Owl Go/No-Go Decision — Keep Bengaluru & Mumbai (Restore ₹25 Fee); Pause & Restructure Hyderabad & Gurugram  

---

## Decision

1. **Keep Bengaluru & Mumbai live, and end the `free_delivery` subsidy** (restore the standard ₹25 delivery fee). Both cities already exceed their unsubsidized break-even density and turn contribution-margin positive immediately at ₹25 delivery fee.
2. **Pause or restructure night operations in Hyderabad & Gurugram** (e.g., consolidate from 4 stores/city to 1–2 central dark stores or trim hours to `00:00–02:00` IST). Both cities lose over ₹50/night order today and remain deeply unprofitable even after removing free delivery.

Over the first 8 post-launch weeks (`2026-09-28` to `2026-11-22`), Night Owl lost **₹631,513.43** in contribution margin across **29,343** delivered night orders (`-₹21.52`/order vs `+₹97.17`/order during the day). **Hyderabad and Gurugram account for 83.8% (₹529,276.13) of that loss** — an annualized run-rate drag of **~₹3.44M/year**.

---

## Evidence (3 Key Pillars)

### 1. Structural Fixed-Cost Deficit Drives Hyderabad & Gurugram Losses
Every night-enabled store incurs **₹2,300/night** regardless of volume (`16` stores × `56` nights = `896` store-nights, **₹2,060,800.00** total fixed cost, `0` zero-order store-nights). Blended pre-store night CM is **₹48.71/order** (`₹475.08` AOV, `₹113.71` net revenue, `₹58.00` rider, `₹7.00` packaging), requiring **47.22 orders/store-night** (48 whole orders) to break even versus **32.75** actual.

| City | Night Orders | Actual Ord/SN | Blended CM/Ord | 8-Wk Total Loss | Control Pre-Store CM/Ord (₹25 fee) | BE Ord/SN (₹25 fee) | Implied CM/Ord (₹25 fee) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bengaluru** | 10,070 | 44.96 | **-₹1.77** | -₹17,815.72 | ₹61.83 | 37.20 | **+₹10.67** |
| **Mumbai** | 8,973 | 40.06 | **-₹9.41** | -₹84,421.58 | ₹61.93 | 37.14 | **+₹4.52** |
| **Gurugram** | 5,239 | 23.39 | **-₹50.65** | -₹265,379.95 | ₹61.08 | 37.66 | **-₹37.26** |
| **Hyderabad** | 5,061 | 22.59 | **-₹52.14** | -₹263,896.17 | ₹63.28 | 36.35 | **-₹38.52** |

*Note: Even with ₹0 subsidy (control pricing), Hyderabad and Gurugram fall ~14 orders/store-night short of break-even, whereas Bengaluru and Mumbai clear break-even comfortably.*

### 2. Free-Delivery Subsidy Destroys Margin & Faded to Zero Lift by Week 8
The 42,000-user randomized experiment (`21,098` `free_delivery` vs `20,902` `control`; SRM `χ² = 0.9147`, `p = 0.3389` — **PASS**) shows a textbook novelty curve:
- **Pooled 8-week result:** `+14.85%` night orders/user (`0.7467` vs `0.6501`, `p = 1.66e-10`), but **non-significant conversion lift** (`21.53%` vs `21.18%`, `+0.35 pp`, `p = 0.3773`) and flat AOV (`₹475.54` vs `₹474.54`, `p = 0.7072`).
- **Margin impact:** Waiving the ₹25 delivery fee cut night CM (pre-store) per assigned user by **-₹12.48/user (-30.96%)** — from **₹40.30** (`control`) to **₹27.82** (`free_delivery`, `p = 5.50e-48`).
- **Novelty decay:** Weekly lift fell from **+31.88%** avg in LW1–2 (`+36.57%` LW1, `+27.19%` LW2) to **+12.22%** in LW3–5 and **+6.65%** in LW6–8 (**-4.26 pp/week**, `R² = 0.814`, `p = 0.0022`). By **LW7**, lift was non-significant (`+7.47%`, `p = 0.0620`); by **LW8**, it hit **-0.03%** (`p = 0.9940`).

### 3. Strong Core Demand & Service Quality Support Keeping Core Markets
Night orders already represent **16.89%** of post-launch volume (`29,343 / 173,726`), with **85.72%** repeat rate (`7,687 / 8,968` night customers placing ≥2 orders) and **80.31% on-time delivery** (vs `66.58%` day). No day-order cannibalization was detected (`3.4539` vs `3.4213` day orders/user, `p = 0.2752`). The core habit works — **Hyderabad/Gurugram store density and the blanket subsidy do not.**

---

## Key Risks & Mitigations

| Risk | Why It Matters | Mitigation |
| --- | --- | --- |
| **1. Volume drop after restoring ₹25 fee** | Removing free delivery could temporarily push Mumbai (`40.06` ord/SN vs `37.14` BE) close to break-even if non-habitual orders churn. | Roll out ₹25 fee via a 2-week phased test (or minimum-order waiver, e.g., free delivery above ₹599–₹699) and track LW9–10 order density vs the `37.1–37.2` BE floor. |
| **2. Elevated night refund rate (`2.72%` vs `1.81%` day)** | Night refunds (`₹378,998.28` on `₹13,940,154.26` GMV) are **1.5× higher** than daytime and are not deducted from gross-margin net revenue in `cost_sheet.json` — meaning true net economics are tighter. | Audit top night refund reasons (cold items, stockouts, missing items) and add an automated post-refund net-CM monitor before expanding store count. |
| **3. Customer & rider churn in paused cities** | Pausing all 4 stores in Hyderabad (`5,061` orders) and Gurugram (`5,239` orders) risks ceding loyal late-night users and losing night riders to competitors. | Pilot a **hub-and-spoke restructuring** first: keep 1–2 highest-density stores per city open (targeting `40+` ord/SN) with slightly longer promised SLAs (`15–20 min`) rather than a full exit, and reallocate surplus riders to peak evening (`17:00–21:59`) shifts. |
