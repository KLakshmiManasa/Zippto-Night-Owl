"""Interactive Streamlit dashboard for Zippto Night Owl."""

from __future__ import annotations

import math
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent
ORDERS_PATH = PROJECT_ROOT / "data" / "orders_with_margin.parquet"
STORES_PATH = PROJECT_ROOT / "stores.csv"
EXP_PATH = PROJECT_ROOT / "experiment_assignment.csv"

NIGHT_STORE_FIXED_COST_INR = 2300.0
LAUNCH_DATE = pd.Timestamp("2026-09-28")
NIGHT_HOUR_BAND = "00:00-03:59 (Night)"
HOUR_BAND_ORDER = [
    "00:00-03:59 (Night)",
    "04:00-05:59 (Early)",
    "06:00-11:59 (Morning)",
    "12:00-16:59 (Afternoon)",
    "17:00-21:59 (Evening)",
    "22:00-23:59 (Late Evening)",
]

st.set_page_config(
    page_title="Zippto Night Owl — Unit Economics & Experiment Dashboard",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean typography & KPI card polish
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        min-width: 280px;
        max-width: 300px;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem;
        color: #475569;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load orders_with_margin, stores, experiment_assignment, and build launch date spine."""
    orders = pd.read_parquet(ORDERS_PATH)
    stores = pd.read_csv(STORES_PATH)
    ea = pd.read_csv(EXP_PATH)

    orders["order_date"] = pd.to_datetime(orders["order_date"]).dt.date
    orders["net_gmv"] = orders["gmv"] - orders["refund_gmv"]

    # Join experiment group onto orders
    orders = orders.merge(
        ea[["customer_id", "experiment_group"]],
        on="customer_id",
        how="left",
    )
    orders["experiment_group"] = orders["experiment_group"].fillna("unassigned")

    # Map customer city for city-filtered experiment views
    cust_city = (
        orders[["customer_id", "city"]]
        .drop_duplicates(subset=["customer_id"], keep="first")
    )
    ea = ea.merge(cust_city, on="customer_id", how="left")

    # Full post-launch date calendar with week_num (includes zero-order dates)
    max_date = pd.Timestamp(orders["order_date"].max())
    all_launch_dates = pd.date_range(LAUNCH_DATE, max_date, freq="D")
    launch_cal = pd.DataFrame({
        "order_date": all_launch_dates.date,
        "week_num": (((all_launch_dates - pd.Timestamp("2026-08-03")).days // 7) + 1).astype(int),
    })

    return orders, stores, ea, launch_cal


@st.cache_data(show_spinner=False)
def filter_orders(
    orders: pd.DataFrame,
    period: str,
    cities: tuple[str, ...],
    hour_bands: tuple[str, ...],
    week_range: tuple[int, int],
    exp_groups: tuple[str, ...],
) -> pd.DataFrame:
    """Fast cached filtering of orders."""
    mask = (
        orders["city"].isin(cities)
        & orders["hour_band"].isin(hour_bands)
        & orders["week_num"].between(week_range[0], week_range[1])
        & orders["experiment_group"].isin(exp_groups)
    )
    if period == "Since Launch":
        mask = mask & orders["since_launch"]
    return orders.loc[mask].copy()


def compute_night_store_cost(
    df: pd.DataFrame,
    stores: pd.DataFrame,
    launch_cal: pd.DataFrame,
    cities: tuple[str, ...],
    week_range: tuple[int, int],
    hour_bands: tuple[str, ...],
    exp_groups: tuple[str, ...],
    include_fixed_cost: bool,
    all_exp_groups: tuple[str, ...],
) -> tuple[float, int, str]:
    """Return total fixed night store cost, store-night count, and allocation note.

    When all experiment groups are selected, uses the full night-enabled store x night grid
    (including zero-order store-nights). When subsetting to a single experiment arm, uses
    order-level allocated night_store_cost so fixed store cost isn't double-charged.
    """
    if not include_fixed_cost or NIGHT_HOUR_BAND not in hour_bands:
        return 0.0, 0, "Fixed night store cost excluded."

    launch_weeks = launch_cal.loc[launch_cal["week_num"].between(week_range[0], week_range[1])]
    n_nights = len(launch_weeks)
    n_stores = int(
        stores.loc[stores["night_enabled"] & stores["city"].isin(cities), "store_id"].nunique()
    )
    store_nights = n_stores * n_nights

    if set(exp_groups) == set(all_exp_groups):
        return float(store_nights * NIGHT_STORE_FIXED_COST_INR), store_nights, (
            f"Full grid: {n_stores} night-enabled stores × {n_nights} nights = {store_nights:,} store-nights (incl. zero-order)."
        )

    alloc_cost = float(df["night_store_cost"].sum())
    return alloc_cost, store_nights, (
        "Subset by experiment group: showing order-level allocated share of ₹2,300/store-night."
    )


def format_inr(val: float, show_sign: bool = False) -> str:
    if abs(val) < 0.005:
        return "₹0.00"
    if val < 0:
        return f"-₹{abs(val):,.2f}"
    prefix = "+₹" if show_sign else "₹"
    return f"{prefix}{val:,.2f}"


def welch_stats(treat: np.ndarray, ctrl: np.ndarray) -> dict[str, float]:
    n_t, n_c = len(treat), len(ctrl)
    m_t, m_c = float(treat.mean()), float(ctrl.mean())
    v_t, v_c = float(treat.var(ddof=1)), float(ctrl.var(ddof=1))
    se = float(np.sqrt(v_t / n_t + v_c / n_c)) if (n_t > 1 and n_c > 1) else 0.0
    diff = m_t - m_c
    if se > 0:
        t_stat = diff / se
        df_w = ((v_t / n_t + v_c / n_c) ** 2) / (
            ((v_t / n_t) ** 2) / (n_t - 1) + ((v_c / n_c) ** 2) / (n_c - 1)
        )
        t_crit = float(stats.t.ppf(0.975, df_w))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df_w))
    else:
        t_stat, t_crit, p_val = 0.0, 0.0, (1.0 if diff == 0 else 0.0)
    rel_lift = (diff / m_c * 100.0) if m_c != 0 else np.nan
    se_rel = (
        float(np.sqrt((v_t / n_t) / (m_c ** 2) + ((m_t ** 2) * (v_c / n_c)) / (m_c ** 4))) * 100.0
        if (m_c != 0 and se > 0)
        else 0.0
    )
    return {
        "mean_t": m_t,
        "mean_c": m_c,
        "diff": diff,
        "ci_lo": diff - t_crit * se,
        "ci_hi": diff + t_crit * se,
        "rel_lift": rel_lift,
        "rel_ci_lo": rel_lift - t_crit * se_rel if np.isfinite(rel_lift) else np.nan,
        "rel_ci_hi": rel_lift + t_crit * se_rel if np.isfinite(rel_lift) else np.nan,
        "t_stat": t_stat,
        "p_val": p_val,
    }


def build_waterfall_chart(subset: pd.DataFrame, store_cost_per_order: float, title: str) -> alt.Chart:
    """Build an interactive Altair per-order CM waterfall bridge."""
    gm_rev = float(subset["gross_margin_rev"].mean())
    del_fee = float(subset["delivery_fee"].mean())
    rider = -float(subset["rider_cost"].mean())
    pkg = -float(subset["packaging_cost"].mean())
    store = -float(store_cost_per_order)
    cm = gm_rev + del_fee + rider + pkg + store

    steps = [
        ("22% GM\n(GMV-Disc)", gm_rev, "positive"),
        ("Delivery\nFee", del_fee, "positive"),
        ("Rider\nCost", rider, "negative"),
        ("Packaging\nCost", pkg, "negative"),
        ("Night Store\nCost", store, "negative"),
        ("CM / Order", cm, "total"),
    ]

    records = []
    running = 0.0
    for idx, (label, val, kind) in enumerate(steps):
        if kind == "total":
            y0, y1 = 0.0, val
        else:
            y0, y1 = running, running + val
            running += val
        records.append({
            "step": label.replace("\n", " "),
            "order": idx,
            "start": min(y0, y1),
            "end": max(y0, y1),
            "value": val,
            "label_val": format_inr(val, show_sign=(kind != "total")),
            "type": "Total (+)" if (kind == "total" and val >= 0) else (
                "Total (−)" if kind == "total" else ("Addition" if val >= 0 else "Cost")
            ),
            "y_pos": max(y0, y1),
        })

    wf_df = pd.DataFrame(records)
    step_order = wf_df["step"].tolist()
    color_scale = alt.Scale(
        domain=["Addition", "Cost", "Total (+)", "Total (−)"],
        range=["#0F766E", "#DC2626", "#1D4ED8", "#991B1B"],
    )

    bars = (
        alt.Chart(wf_df)
        .mark_bar(cornerRadius=3, size=42)
        .encode(
            x=alt.X("step:N", sort=step_order, title=None, axis=alt.Axis(labelAngle=-20, labelLimit=140)),
            y=alt.Y("start:Q", title="INR per Order"),
            y2="end:Q",
            color=alt.Color("type:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("step:N", title="Component"),
                alt.Tooltip("label_val:N", title="Per Order"),
                alt.Tooltip("type:N", title="Type"),
            ],
        )
    )
    labels = (
        alt.Chart(wf_df)
        .mark_text(dy=-8, fontSize=11, fontWeight="bold", color="#0F172A")
        .encode(
            x=alt.X("step:N", sort=step_order),
            y="y_pos:Q",
            text="label_val:N",
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#64748B", strokeDash=[3, 3]).encode(y="y:Q")

    return (zero_rule + bars + labels).properties(title=title, height=340)


def main() -> None:
    orders, stores, ea, launch_cal = load_data()

    all_cities = sorted(orders["city"].unique().tolist())
    present_bands = [b for b in HOUR_BAND_ORDER if b in set(orders["hour_band"].unique())]
    all_exp_groups = tuple(sorted(orders["experiment_group"].unique().tolist()))

    # --- Sidebar Filters ---
    st.sidebar.header("Filters")
    period = st.sidebar.radio(
        "Period",
        options=["Since Launch", "All 16 Weeks"],
        index=0,
        help="Night delivery launched on 2026-09-28 (Week 9).",
    )

    min_wk, max_wk = (9, 16) if period == "Since Launch" else (1, 16)
    week_range = st.sidebar.slider(
        "Week Number (1 = Aug 03, 9 = Sep 28 Launch)",
        min_value=min_wk,
        max_value=max_wk,
        value=(min_wk, max_wk),
        step=1,
    )

    sel_cities = tuple(
        st.sidebar.multiselect("City", options=all_cities, default=all_cities)
    )
    sel_bands = tuple(
        st.sidebar.multiselect("Hour Band", options=present_bands, default=present_bands)
    )
    sel_exp = tuple(
        st.sidebar.multiselect(
            "Experiment Group",
            options=list(all_exp_groups),
            default=list(all_exp_groups),
        )
    )
    st.sidebar.divider()
    include_fixed_cost = st.sidebar.checkbox(
        "Include fixed night store cost (₹2,300/store/night)",
        value=True,
        help="Includes all night-enabled store-nights since launch, including zero-order store-nights.",
    )

    # Header
    st.title("Zippto Night Owl — Unit Economics & Experiment Dashboard")
    st.caption(
        f"Period: **{period}** (Weeks {week_range[0]}–{week_range[1]})  ·  "
        f"Night = `00:00–03:59` IST  ·  "
        f"Fixed night store cost: **{'Included' if include_fixed_cost else 'Excluded'}**"
    )

    if not sel_cities or not sel_bands or not sel_exp:
        st.warning("Please select at least one City, Hour Band, and Experiment Group.")
        st.stop()

    df = filter_orders(orders, period, sel_cities, sel_bands, week_range, sel_exp)
    if df.empty:
        st.warning("No orders match the current filter selection.")
        st.stop()

    # Compute fixed night store cost cleanly for filtered selection
    total_store_cost, total_store_nights, cost_note = compute_night_store_cost(
        df, stores, launch_cal, sel_cities, week_range, sel_bands, sel_exp,
        include_fixed_cost, all_exp_groups,
    )

    # --- 6 KPI Cards ---
    n_orders = len(df)
    net_gmv = float(df["net_gmv"].sum())
    aov = float(df["gmv"].mean())
    cm_total = float(df["cm_before_night_store"].sum()) - total_store_cost
    cm_per_order = cm_total / n_orders
    night_df_kpi = df.loc[df["is_night"]]
    day_df_kpi = df.loc[~df["is_night"]]
    night_cm_label = (
        format_inr(
            (float(night_df_kpi["cm_before_night_store"].sum()) - total_store_cost) / len(night_df_kpi),
            show_sign=True,
        )
        if not night_df_kpi.empty
        else "N/A"
    )
    day_cm_label = (
        format_inr(float(day_df_kpi["cm_before_night_store"].mean()), show_sign=True)
        if not day_df_kpi.empty
        else "N/A"
    )
    cust_counts = df.groupby("customer_id").size()
    repeat_rate = 100.0 * float((cust_counts >= 2).sum()) / len(cust_counts) if len(cust_counts) > 0 else 0.0
    on_time_pct = 100.0 * float(df["on_time"].mean())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Delivered Orders", f"{n_orders:,}")
    k2.metric("Net GMV", f"₹{net_gmv / 1e6:,.2f}M", help=f"Exact: ₹{net_gmv:,.2f}")
    k3.metric("AOV (GMV)", format_inr(aov))
    k4.metric("CM / Order", format_inr(cm_per_order))
    k4.markdown(
        f'<div style="font-size:0.78rem; color:#475569; margin-top:-8px; text-align:left;">'
        f"Night: <b>{night_cm_label}</b> | Day: <b>{day_cm_label}</b></div>",
        unsafe_allow_html=True,
    )
    k5.metric("Repeat Rate (≥2)", f"{repeat_rate:.2f}%", help="Share of active customers in selection with ≥2 orders.")
    k6.metric("On-Time %", f"{on_time_pct:.2f}%")
    st.caption(cost_note)

    # --- 4 Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "Unit Economics",
        "City & Hour Drill-Down",
        "Experiment & Novelty",
        "Filtered Data Table",
    ])

    # =========================================================================
    # Tab 1: Unit Economics
    # =========================================================================
    with tab1:
        st.subheader("Night vs Day CM / Order by City")
        city_rows = []
        launch_nights_in_range = len(
            launch_cal.loc[launch_cal["week_num"].between(week_range[0], week_range[1])]
        )
        for city in sel_cities:
            c_df = df.loc[df["city"] == city]
            if c_df.empty:
                continue
            c_night = c_df.loc[c_df["is_night"]]
            c_day = c_df.loc[~c_df["is_night"]]
            c_ne_stores = int(
                stores.loc[stores["night_enabled"] & (stores["city"] == city), "store_id"].nunique()
            )
            if not c_night.empty:
                if not include_fixed_cost:
                    c_n_sc = 0.0
                elif set(sel_exp) == set(all_exp_groups):
                    c_n_sc = float(c_ne_stores * launch_nights_in_range * NIGHT_STORE_FIXED_COST_INR)
                else:
                    c_n_sc = float(c_night["night_store_cost"].sum())
                c_n_cm = (float(c_night["cm_before_night_store"].sum()) - c_n_sc) / len(c_night)
                city_rows.append({"City": city, "Daypart": "Night (00:00-03:59)", "CM/Order": c_n_cm, "Orders": len(c_night)})
            if not c_day.empty:
                city_rows.append({"City": city, "Daypart": "Day (Other Hours)", "CM/Order": float(c_day["cm_before_night_store"].mean()), "Orders": len(c_day)})

        if city_rows:
            city_cm_df = pd.DataFrame(city_rows)
            city_cm_df["Label"] = city_cm_df["CM/Order"].map(lambda v: f"{v:.1f}")
            y_min = float(city_cm_df["CM/Order"].min())
            y_max = float(city_cm_df["CM/Order"].max())
            y_pad = max(12.0, (y_max - y_min) * 0.14)
            y_domain = [min(0.0, y_min) - y_pad, max(0.0, y_max) + y_pad]
            dp_colors = alt.Scale(
                domain=["Night (00:00-03:59)", "Day (Other Hours)"],
                range=["#DC2626", "#0F766E"],
            )
            city_chart = (
                alt.Chart(city_cm_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("City:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Daypart:N",
                    y=alt.Y(
                        "CM/Order:Q",
                        title="Contribution Margin / Order (₹)",
                        scale=alt.Scale(domain=y_domain),
                    ),
                    color=alt.Color("Daypart:N", scale=dp_colors, title="Daypart"),
                    tooltip=[
                        alt.Tooltip("City:N"),
                        alt.Tooltip("Daypart:N"),
                        alt.Tooltip("Orders:Q", format=","),
                        alt.Tooltip("CM/Order:Q", format=",.2f", title="CM/Order (₹)"),
                    ],
                )
                .properties(height=360)
            )
            pos_labels = (
                alt.Chart(city_cm_df.loc[city_cm_df["CM/Order"] >= 0])
                .mark_text(dy=-7, fontSize=11, fontWeight="bold", color="#0F172A")
                .encode(
                    x=alt.X("City:N"),
                    xOffset="Daypart:N",
                    y=alt.Y("CM/Order:Q", scale=alt.Scale(domain=y_domain)),
                    text="Label:N",
                )
            )
            neg_labels = (
                alt.Chart(city_cm_df.loc[city_cm_df["CM/Order"] < 0])
                .mark_text(dy=12, fontSize=11, fontWeight="bold", color="#0F172A")
                .encode(
                    x=alt.X("City:N"),
                    xOffset="Daypart:N",
                    y=alt.Y("CM/Order:Q", scale=alt.Scale(domain=y_domain)),
                    text="Label:N",
                )
            )
            rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#475569", strokeDash=[4, 3]).encode(y="y:Q")
            st.altair_chart(rule + city_chart + pos_labels + neg_labels, width="stretch")

        st.subheader("Per-Order Unit Economics Waterfall Bridge")
        night_df = df.loc[df["is_night"]]
        day_df = df.loc[~df["is_night"]]
        w_col1, w_col2 = st.columns(2)

        with w_col1:
            if not night_df.empty:
                n_sc_per_ord = total_store_cost / len(night_df) if include_fixed_cost else 0.0
                st.altair_chart(
                    build_waterfall_chart(night_df, n_sc_per_ord, f"Night Orders Bridge (n = {len(night_df):,})"),
                    width="stretch",
                )
            else:
                st.info("No Night orders in the current filter.")

        with w_col2:
            if not day_df.empty:
                st.altair_chart(
                    build_waterfall_chart(day_df, 0.0, f"Day Orders Bridge (n = {len(day_df):,})"),
                    width="stretch",
                )
            else:
                st.info("No Day orders in the current filter.")

        # Full-width break-even callout aligned beneath both waterfall charts
        if not night_df.empty:
            pre_store = float(night_df["cm_before_night_store"].mean())
            if include_fixed_cost and pre_store > 0 and total_store_nights > 0:
                be = NIGHT_STORE_FIXED_COST_INR / pre_store
                actual = len(night_df) / total_store_nights
                st.info(
                    f"**Break-even:** **{be:.2f}** orders/store-night ({math.ceil(be)} whole orders) "
                    f"to cover ₹2,300  |  **Actual:** **{actual:.2f}** orders/store-night "
                    f"({actual - be:+.2f} gap)"
                )

    # =========================================================================
    # Tab 2: City & Hour Drill-Down
    # =========================================================================
    with tab2:
        st.subheader("CM / Order by Hour Band")
        band_records = []
        for band in present_bands:
            b_df = df.loc[df["hour_band"] == band]
            if b_df.empty:
                continue
            b_sc = total_store_cost if (band == NIGHT_HOUR_BAND and include_fixed_cost) else 0.0
            b_cm = (float(b_df["cm_before_night_store"].sum()) - b_sc) / len(b_df)
            band_records.append({
                "Hour Band": band,
                "Orders": len(b_df),
                "Net GMV (₹)": float(b_df["net_gmv"].sum()),
                "AOV (₹)": float(b_df["gmv"].mean()),
                "Net Rev/Ord (₹)": float(b_df["net_revenue"].mean()),
                "Rider/Ord (₹)": float(b_df["rider_cost"].mean()),
                "Pkg/Ord (₹)": float(b_df["packaging_cost"].mean()),
                "Store Cost/Ord (₹)": b_sc / len(b_df),
                "CM/Order (₹)": b_cm,
                "On-Time %": 100.0 * float(b_df["on_time"].mean()),
                "Refund Rate %": 100.0 * float(b_df["refund_gmv"].sum()) / float(b_df["gmv"].sum()),
                "Sign": "Positive" if b_cm >= 0 else "Negative",
            })

        band_df = pd.DataFrame(band_records)
        if not band_df.empty:
            hb_chart = (
                alt.Chart(band_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=48)
                .encode(
                    x=alt.X("Hour Band:N", sort=present_bands, title=None, axis=alt.Axis(labelAngle=-12)),
                    y=alt.Y("CM/Order (₹):Q", title="Contribution Margin / Order (₹)"),
                    color=alt.Color(
                        "Sign:N",
                        scale=alt.Scale(domain=["Positive", "Negative"], range=["#0F766E", "#DC2626"]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Hour Band:N"),
                        alt.Tooltip("Orders:Q", format=","),
                        alt.Tooltip("AOV (₹):Q", format=",.2f"),
                        alt.Tooltip("Rider/Ord (₹):Q", format=",.2f"),
                        alt.Tooltip("Store Cost/Ord (₹):Q", format=",.2f"),
                        alt.Tooltip("CM/Order (₹):Q", format=",.2f"),
                        alt.Tooltip("On-Time %:Q", format=".2f"),
                    ],
                )
                .properties(height=340)
            )
            hb_labels = (
                alt.Chart(band_df)
                .mark_text(dy=-8, fontSize=11, fontWeight="bold")
                .encode(
                    x=alt.X("Hour Band:N", sort=present_bands),
                    y=alt.Y("CM/Order (₹):Q"),
                    text=alt.Text("CM/Order (₹):Q", format=",.2f"),
                )
            )
            z_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#475569", strokeDash=[4, 3]).encode(y="y:Q")
            st.altair_chart(z_rule + hb_chart + hb_labels, width="stretch")

            st.subheader("Hour Band Summary Table")
            st.dataframe(
                band_df.drop(columns=["Sign"]).style.format({
                    "Orders": "{:,}",
                    "Net GMV (₹)": "₹{:,.2f}",
                    "AOV (₹)": "₹{:,.2f}",
                    "Net Rev/Ord (₹)": "₹{:,.2f}",
                    "Rider/Ord (₹)": "₹{:,.2f}",
                    "Pkg/Ord (₹)": "₹{:,.2f}",
                    "Store Cost/Ord (₹)": "₹{:,.2f}",
                    "CM/Order (₹)": "₹{:,.2f}",
                    "On-Time %": "{:.2f}%",
                    "Refund Rate %": "{:.2f}%",
                }),
                hide_index=True,
                width="stretch",
            )

        st.subheader("City × Daypart Summary Table")
        cd_rows = []
        launch_nights_in_range = len(
            launch_cal.loc[launch_cal["week_num"].between(week_range[0], week_range[1])]
        )
        for city in sel_cities:
            c_ne_stores = int(
                stores.loc[stores["night_enabled"] & (stores["city"] == city), "store_id"].nunique()
            )
            for dp_label, is_n in [("Night", True), ("Day", False)]:
                sub = df.loc[(df["city"] == city) & (df["is_night"] == is_n)]
                if sub.empty:
                    continue
                if is_n and include_fixed_cost:
                    sc = (
                        float(c_ne_stores * launch_nights_in_range * NIGHT_STORE_FIXED_COST_INR)
                        if set(sel_exp) == set(all_exp_groups)
                        else float(sub["night_store_cost"].sum())
                    )
                else:
                    sc = 0.0
                cd_rows.append({
                    "City": city,
                    "Daypart": dp_label,
                    "Orders": len(sub),
                    "Net GMV (₹)": float(sub["net_gmv"].sum()),
                    "AOV (₹)": float(sub["gmv"].mean()),
                    "Store Cost/Ord (₹)": sc / len(sub),
                    "CM/Order (₹)": (float(sub["cm_before_night_store"].sum()) - sc) / len(sub),
                    "On-Time %": 100.0 * float(sub["on_time"].mean()),
                    "Refund Rate %": 100.0 * float(sub["refund_gmv"].sum()) / float(sub["gmv"].sum()),
                })
        if cd_rows:
            cd_df = pd.DataFrame(cd_rows)
            st.dataframe(
                cd_df.style.format({
                    "Orders": "{:,}",
                    "Net GMV (₹)": "₹{:,.2f}",
                    "AOV (₹)": "₹{:,.2f}",
                    "Store Cost/Ord (₹)": "₹{:,.2f}",
                    "CM/Order (₹)": "₹{:,.2f}",
                    "On-Time %": "{:.2f}%",
                    "Refund Rate %": "{:.2f}%",
                }),
                hide_index=True,
                width="stretch",
            )

    # =========================================================================
    # Tab 3: Experiment & Novelty (Night Orders Since Launch, Selected Cities)
    # =========================================================================
    with tab3:
        st.caption(
            "Experiment evaluation always compares **`free_delivery` vs `control`** on **night orders (`00:00–03:59` IST) since launch** "
            "for customers in the selected **Cities**."
        )
        ea_city = ea.loc[ea["city"].isin(sel_cities)].copy()
        grp_counts = ea_city["experiment_group"].value_counts()
        n_fd = int(grp_counts.get("free_delivery", 0))
        n_ct = int(grp_counts.get("control", 0))

        exp_night = orders.loc[
            orders["since_launch"]
            & orders["is_night"]
            & orders["city"].isin(sel_cities)
            & orders["week_num"].between(max(9, week_range[0]), max(9, week_range[1]))
        ].copy()

        if n_fd == 0 or n_ct == 0:
            st.warning("Both experiment groups are required to compute experiment lift.")
        else:
            srm = stats.chisquare([n_fd, n_ct], f_exp=[(n_fd + n_ct) / 2.0, (n_fd + n_ct) / 2.0])
            srm_badge = "PASS" if srm.pvalue >= 0.01 else "FAIL"
            if srm_badge == "PASS":
                st.success(
                    f"**SRM Check ({srm_badge}):** `free_delivery` = {n_fd:,} ({100*n_fd/(n_fd+n_ct):.2f}%) vs "
                    f"`control` = {n_ct:,} ({100*n_ct/(n_fd+n_ct):.2f}%) · χ² = {srm.statistic:.4f}, p = {srm.pvalue:.4f}"
                )
            else:
                st.error(
                    f"**SRM Check ({srm_badge}):** χ² = {srm.statistic:.4f}, p = {srm.pvalue:.4f}"
                )

            # Launch Weeks 1–8 line chart
            wk_records = []
            for wn in range(9, 17):
                lw = wn - 8
                w_ord = orders.loc[
                    orders["since_launch"]
                    & orders["is_night"]
                    & orders["city"].isin(sel_cities)
                    & (orders["week_num"] == wn)
                ]
                w_agg = w_ord.groupby("customer_id", as_index=False).size().rename(columns={"size": "n"})
                w_u = ea_city[["customer_id", "experiment_group"]].merge(w_agg, on="customer_id", how="left")
                w_u["n"] = w_u["n"].fillna(0.0)
                fd_arr = w_u.loc[w_u["experiment_group"] == "free_delivery", "n"].to_numpy()
                ct_arr = w_u.loc[w_u["experiment_group"] == "control", "n"].to_numpy()
                res = welch_stats(fd_arr, ct_arr)
                wk_records.append({
                    "Launch Week": f"LW{lw}",
                    "lw": lw,
                    "free_delivery": res["mean_t"],
                    "control": res["mean_c"],
                    "Lift %": res["rel_lift"],
                    "CI Low %": res["rel_ci_lo"],
                    "CI High %": res["rel_ci_hi"],
                })
            wk_df = pd.DataFrame(wk_records)
            wk_long = wk_df.melt(
                id_vars=["Launch Week", "lw"],
                value_vars=["free_delivery", "control"],
                var_name="Group",
                value_name="Night Orders / User",
            )

            col_l, col_r = st.columns(2)
            with col_l:
                line_chart = (
                    alt.Chart(wk_long)
                    .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5)
                    .encode(
                        x=alt.X("Launch Week:N", sort=[f"LW{i}" for i in range(1, 9)], title="Launch Week"),
                        y=alt.Y("Night Orders / User:Q", scale=alt.Scale(zero=False), title="Night Orders / Assigned User"),
                        color=alt.Color(
                            "Group:N",
                            scale=alt.Scale(domain=["free_delivery", "control"], range=["#0F766E", "#475569"]),
                        ),
                        tooltip=["Launch Week", "Group", alt.Tooltip("Night Orders / User:Q", format=".4f")],
                    )
                    .properties(title="Weekly Night Orders per Assigned User (LW1–LW8)", height=330)
                )
                st.altair_chart(line_chart, width="stretch")

            with col_r:
                lift_line = (
                    alt.Chart(wk_df)
                    .mark_line(point=alt.OverlayMarkDef(size=70, color="#D97706"), color="#D97706", strokeWidth=2.4)
                    .encode(
                        x=alt.X("Launch Week:N", sort=[f"LW{i}" for i in range(1, 9)], title="Launch Week"),
                        y=alt.Y("Lift %:Q", title="Relative Lift vs Control (%)"),
                        tooltip=[
                            "Launch Week",
                            alt.Tooltip("Lift %:Q", format="+.2f"),
                            alt.Tooltip("CI Low %:Q", format="+.2f"),
                            alt.Tooltip("CI High %:Q", format="+.2f"),
                        ],
                    )
                )
                lift_ci = (
                    alt.Chart(wk_df)
                    .mark_errorbar(color="#D97706", thickness=1.5)
                    .encode(
                        x=alt.X("Launch Week:N", sort=[f"LW{i}" for i in range(1, 9)]),
                        y=alt.Y("CI Low %:Q", title="Relative Lift vs Control (%)"),
                        y2="CI High %:Q",
                    )
                )
                lift_zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#475569", strokeDash=[4, 3]).encode(y="y:Q")
                st.altair_chart(
                    (lift_zero + lift_ci + lift_line).properties(
                        title="Week-over-Week % Lift (±95% CI) — Novelty Decay", height=330
                    ),
                    width="stretch",
                )

            # User-level summary table
            st.subheader("User-Level Experiment Summary (Selected Weeks & Cities)")
            u_agg = exp_night.groupby("customer_id", as_index=False).agg(
                night_orders=("order_id", "count"),
                night_gmv=("gmv", "sum"),
                night_cm_pre=("cm_before_night_store", "sum"),
            )
            users = ea_city[["customer_id", "experiment_group"]].merge(u_agg, on="customer_id", how="left")
            for c in ("night_orders", "night_gmv", "night_cm_pre"):
                users[c] = users[c].fillna(0.0)
            users["converted"] = (users["night_orders"] >= 1).astype(float)

            fd_u = users.loc[users["experiment_group"] == "free_delivery"]
            ct_u = users.loc[users["experiment_group"] == "control"]

            summary_rows = []
            for label, col, fmt_kind in [
                ("Conversion (≥1 night order)", "converted", "pct"),
                ("Night Orders / User", "night_orders", "ord"),
                ("Night GMV / User (₹)", "night_gmv", "inr"),
                ("Night CM pre-Store / User (₹)", "night_cm_pre", "inr"),
            ]:
                r = welch_stats(fd_u[col].to_numpy(), ct_u[col].to_numpy())
                if fmt_kind == "pct":
                    fd_s, ct_s = f"{r['mean_t']*100:.2f}%", f"{r['mean_c']*100:.2f}%"
                    diff_s = f"{r['diff']*100:+.2f} pp"
                    ci_s = f"[{r['ci_lo']*100:+.2f}, {r['ci_hi']*100:+.2f}] pp"
                elif fmt_kind == "ord":
                    fd_s, ct_s = f"{r['mean_t']:.4f}", f"{r['mean_c']:.4f}"
                    diff_s = f"{r['diff']:+.4f}"
                    ci_s = f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
                else:
                    fd_s, ct_s = format_inr(r["mean_t"]), format_inr(r["mean_c"])
                    diff_s = format_inr(r["diff"], show_sign=True)
                    ci_s = f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
                summary_rows.append({
                    "Metric": label,
                    "free_delivery": fd_s,
                    "control": ct_s,
                    "Abs Diff": diff_s,
                    "Rel Lift": f"{r['rel_lift']:+.2f}%",
                    "95% CI (Diff)": ci_s,
                    "t-stat": f"{r['t_stat']:.2f}",
                    "p-value": f"{r['p_val']:.2e}" if r["p_val"] < 1e-4 else f"{r['p_val']:.4f}",
                })

            st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    # =========================================================================
    # Tab 4: Filtered Data Table (First 500 matching rows)
    # =========================================================================
    with tab4:
        st.subheader("Filtered Orders Sample")
        st.caption(f"Showing first **{min(500, len(df)):,}** of **{len(df):,}** matching rows.")
        display_cols = [
            "order_id", "order_date", "created_at", "week_num", "city", "store_id",
            "hour", "hour_band", "is_night", "experiment_group",
            "gmv", "discount", "delivery_fee", "refund_gmv", "net_revenue",
            "rider_cost", "packaging_cost", "night_store_cost", "contribution_margin",
            "promised_minutes", "delivered_minutes", "on_time",
        ]
        sample_df = df[display_cols].head(500)
        st.dataframe(sample_df, hide_index=True, width="stretch")
        st.download_button(
            label="Download first 500 rows as CSV",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="zippto_night_owl_sample_500.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
