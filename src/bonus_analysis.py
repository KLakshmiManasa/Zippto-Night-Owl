"""Bonus analysis for Zippto Night Owl: Halo Effect (DiD) & 4-Week City Demand Forecast."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = PROJECT_ROOT / "data" / "orders_with_margin.parquet"
CUSTOMERS_PATH = PROJECT_ROOT / "customers.csv"
STORES_PATH = PROJECT_ROOT / "stores.csv"
EXP_PATH = PROJECT_ROOT / "experiment_assignment.csv"

NIGHT_STORE_FIXED_COST_INR = 2300.0


def print_table(title: str, headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> None:
    if aligns is None:
        aligns = ["<"] + [">"] * (len(headers) - 1)
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    def fmt(vals: list[str], a: list[str]) -> str:
        return "| " + " | ".join(
            vals[i].ljust(widths[i]) if a[i] == "<" else vals[i].rjust(widths[i])
            for i in range(len(vals))
        ) + " |"

    print(f"=== {title} ===")
    print(sep)
    print(fmt(headers, ["<"] * len(headers)))
    print(sep)
    for r in rows:
        print(fmt(r, aligns))
    print(sep)
    print()


def main() -> None:
    orders = pd.read_parquet(ORDERS_PATH)
    customers = pd.read_csv(CUSTOMERS_PATH)
    stores = pd.read_csv(STORES_PATH)
    ea = pd.read_csv(EXP_PATH)

    # =========================================================================
    # 1. Halo Effect: Daytime Orders (Post-Launch vs Pre-Launch) — DiD Check
    # =========================================================================
    night_users = set(
        orders.loc[orders["since_launch"] & orders["is_night"], "customer_id"].unique()
    )

    day_orders = orders.loc[~orders["is_night"]].copy()
    pre_day = (
        day_orders.loc[~day_orders["since_launch"]]
        .groupby("customer_id")
        .size()
        .rename("pre_day_orders")
    )
    post_day = (
        day_orders.loc[day_orders["since_launch"]]
        .groupby("customer_id")
        .size()
        .rename("post_day_orders")
    )

    u = customers[["customer_id", "city"]].copy()
    u["is_night_user"] = u["customer_id"].isin(night_users)
    u = u.merge(pre_day, on="customer_id", how="left").merge(post_day, on="customer_id", how="left")
    u["pre_day_orders"] = u["pre_day_orders"].fillna(0).astype(float)
    u["post_day_orders"] = u["post_day_orders"].fillna(0).astype(float)
    u["delta_day_orders"] = u["post_day_orders"] - u["pre_day_orders"]
    u["pct_change_check"] = np.where(
        u["pre_day_orders"] > 0, (u["delta_day_orders"] / u["pre_day_orders"]) * 100.0, np.nan
    )

    nu = u.loc[u["is_night_user"]]
    nnu = u.loc[~u["is_night_user"]]

    pre_diff = float(nu["pre_day_orders"].mean() - nnu["pre_day_orders"].mean())
    post_diff = float(nu["post_day_orders"].mean() - nnu["post_day_orders"].mean())
    did = float(nu["delta_day_orders"].mean() - nnu["delta_day_orders"].mean())
    t_did, p_did = stats.ttest_ind(nu["delta_day_orders"], nnu["delta_day_orders"], equal_var=False)
    t_pre, p_pre = stats.ttest_ind(nu["pre_day_orders"], nnu["pre_day_orders"], equal_var=False)
    t_post, p_post = stats.ttest_ind(nu["post_day_orders"], nnu["post_day_orders"], equal_var=False)

    print_table(
        "1. Halo Effect: Daytime Orders/User (Pre-Launch LW-8..0 vs Post-Launch LW1..8)",
        ["Segment", "Users", "Pre-Launch Day/User", "Post-Launch Day/User", "Change (Post-Pre)", "Change %"],
        [
            [
                "Night Users (>=1 night ord)",
                f"{len(nu):,}",
                f"{nu['pre_day_orders'].mean():.4f}",
                f"{nu['post_day_orders'].mean():.4f}",
                f"{nu['delta_day_orders'].mean():+.4f}",
                f"{100 * nu['delta_day_orders'].mean() / nu['pre_day_orders'].mean():+.2f}%",
            ],
            [
                "Non-Night Users",
                f"{len(nnu):,}",
                f"{nnu['pre_day_orders'].mean():.4f}",
                f"{nnu['post_day_orders'].mean():.4f}",
                f"{nnu['delta_day_orders'].mean():+.4f}",
                f"{100 * nnu['delta_day_orders'].mean() / nnu['pre_day_orders'].mean():+.2f}%",
            ],
            [
                "Diff (Night - Non-Night)",
                f"{len(u):,}",
                f"{pre_diff:+.4f}",
                f"{post_diff:+.4f}",
                f"{did:+.4f} (DiD)",
                "N/A",
            ],
        ],
    )
    print(f"Pre-launch gap Welch t={t_pre:.2f}, p={p_pre:.2e}")
    print(f"Post-launch gap Welch t={t_post:.2f}, p={p_post:.2e}")
    print(f"Difference-in-Differences (DiD) = {did:+.4f} day orders/user (Welch t={t_did:.2f}, p={p_did:.4f})")

    # Also check true randomized causal halo: free_delivery vs control daytime orders (post - pre)
    u_exp = u.merge(ea[["customer_id", "experiment_group"]], on="customer_id", how="left")
    fd_d = u_exp.loc[u_exp["experiment_group"] == "free_delivery", "delta_day_orders"]
    ct_d = u_exp.loc[u_exp["experiment_group"] == "control", "delta_day_orders"]
    t_exp_d, p_exp_d = stats.ttest_ind(fd_d, ct_d, equal_var=False)
    print(
        f"Randomized halo check (free_delivery vs control delta day orders/user): "
        f"FD={fd_d.mean():+.4f} vs Ctrl={ct_d.mean():+.4f} "
        f"(diff={fd_d.mean() - ct_d.mean():+.4f}, Welch t={t_exp_d:.2f}, p={p_exp_d:.4f})\n"
    )

    # =========================================================================
    # 2. Simple 4-Week Night Order Demand Forecast by City (LW9–LW12)
    # =========================================================================
    night = orders.loc[orders["since_launch"] & orders["is_night"]].copy()
    night["launch_week"] = night["week_num"] - 8

    # Control-only pre-store CM/order to compare forecast ord/SN vs unsubsidized break-even
    night_ea = night.merge(ea[["customer_id", "experiment_group"]], on="customer_id", how="left")

    weekly_city = (
        night.groupby(["city", "launch_week"], as_index=False)
        .size()
        .rename(columns={"size": "night_orders"})
    )

    forecast_rows = []
    lw_future = np.array([9, 10, 11, 12], dtype=float)
    total_actual_last4 = 0.0
    total_fc_trend = 0.0
    total_fc_ma4 = 0.0

    for city in sorted(stores["city"].unique()):
        c_ne = int(stores.loc[(stores["city"] == city) & stores["night_enabled"], "store_id"].nunique())
        c_df = weekly_city.loc[weekly_city["city"] == city].sort_values("launch_week")
        x = c_df["launch_week"].to_numpy(dtype=float)
        y = c_df["night_orders"].to_numpy(dtype=float)

        reg = stats.linregress(x, y)
        fc_trend = np.maximum(0.0, reg.intercept + reg.slope * lw_future)
        ma4_wk = float(y[-4:].mean())
        fc_trend_wk_avg = float(fc_trend.mean())
        fc_trend_4wk = float(fc_trend.sum())
        fc_ma4_4wk = ma4_wk * 4.0

        # Forecasted orders per store-night (4 stores * 7 nights = 28 store-nights/week)
        sn_per_week = c_ne * 7.0
        fc_ord_per_sn = fc_trend_wk_avg / sn_per_week

        c_ctrl_pre = float(
            night_ea.loc[
                (night_ea["city"] == city) & (night_ea["experiment_group"] == "control"),
                "cm_before_night_store",
            ].mean()
        )
        be_ord_sn = NIGHT_STORE_FIXED_COST_INR / c_ctrl_pre

        total_actual_last4 += float(y[-4:].sum())
        total_fc_trend += fc_trend_4wk
        total_fc_ma4 += fc_ma4_4wk

        forecast_rows.append([
            city,
            f"{y[0]:,.0f}",
            f"{y[-1]:,.0f}",
            f"{reg.slope:+,.1f}/wk",
            f"{reg.rvalue ** 2:.2f}",
            f"{fc_trend[0]:,.0f}",
            f"{fc_trend[1]:,.0f}",
            f"{fc_trend[2]:,.0f}",
            f"{fc_trend[3]:,.0f}",
            f"{fc_trend_4wk:,.0f}",
            f"{fc_ma4_4wk:,.0f}",
            f"{fc_ord_per_sn:.1f} vs {be_ord_sn:.1f}",
        ])

    forecast_rows.append([
        "ALL CITIES",
        f"{weekly_city.loc[weekly_city['launch_week'] == 1, 'night_orders'].sum():,.0f}",
        f"{weekly_city.loc[weekly_city['launch_week'] == 8, 'night_orders'].sum():,.0f}",
        "sum",
        "—",
        "—",
        "—",
        "—",
        "—",
        f"{total_fc_trend:,.0f}",
        f"{total_fc_ma4:,.0f}",
        f"{(total_fc_trend / (4 * 16 * 7)):.1f} vs 37.1",
    ])

    print_table(
        "2. Simple 4-Week Night Order Forecast by City (Linear Trend, LW9–LW12: Nov 23–Dec 20)",
        ["City", "LW1", "LW8", "Slope", "R^2", "LW9", "LW10", "LW11", "LW12", "4-Wk Trend", "4-Wk MA4", "Ord/SN vs ₹25 BE"],
        forecast_rows,
    )
    print(f"Recent 4-week actual total (LW5–LW8): {total_actual_last4:,.0f} orders")
    print(f"Next 4-week trend forecast (LW9–LW12): {total_fc_trend:,.0f} orders ({100 * (total_fc_trend - total_actual_last4) / total_actual_last4:+.2f}% vs LW5–LW8)")
    print("Note: Linear trend reflects post-launch normalization (incl. fading free_delivery novelty in the treatment arm).")


if __name__ == "__main__":
    main()
