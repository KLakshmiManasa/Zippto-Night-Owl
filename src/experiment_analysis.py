"""Experiment analysis for Zippto Night Owl: free_delivery vs control."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = PROJECT_ROOT / "data" / "orders_with_margin.parquet"
EXP_PATH = PROJECT_ROOT / "experiment_assignment.csv"
ASSETS_DIR = PROJECT_ROOT / "assets"
CHART_PATH = ASSETS_DIR / "novelty_trend.png"


def welch_summary(treat: pd.Series | np.ndarray, ctrl: pd.Series | np.ndarray) -> dict[str, float]:
    """Compute Welch's t-test, 95% CI for diff (treat - ctrl), and relative lift."""
    t_arr = np.asarray(treat, dtype=float)
    c_arr = np.asarray(ctrl, dtype=float)
    n_t, n_c = len(t_arr), len(c_arr)
    m_t, m_c = float(t_arr.mean()), float(c_arr.mean())
    v_t, v_c = float(t_arr.var(ddof=1)), float(c_arr.var(ddof=1))

    se_diff = float(np.sqrt(v_t / n_t + v_c / n_c))
    diff = m_t - m_c
    if se_diff > 0:
        t_stat = diff / se_diff
        df_num = (v_t / n_t + v_c / n_c) ** 2
        df_den = ((v_t / n_t) ** 2) / (n_t - 1) + ((v_c / n_c) ** 2) / (n_c - 1)
        df_w = df_num / df_den
        t_crit = float(stats.t.ppf(0.975, df_w))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df_w))
    else:
        if diff == 0:
            t_stat, df_w, t_crit, p_val = 0.0, float(n_t + n_c - 2), 0.0, 1.0
        else:
            t_stat, df_w, t_crit, p_val = float(np.sign(diff) * np.inf), float(n_t + n_c - 2), 0.0, 0.0

    ci_lo = diff - t_crit * se_diff
    ci_hi = diff + t_crit * se_diff
    rel_lift = (diff / m_c * 100.0) if m_c != 0 else np.nan

    # Delta-method SE for relative lift (%)
    if m_c != 0 and se_diff > 0:
        se_rel = float(
            np.sqrt((v_t / n_t) / (m_c ** 2) + ((m_t ** 2) * (v_c / n_c)) / (m_c ** 4))
        ) * 100.0
        rel_ci_lo = rel_lift - t_crit * se_rel
        rel_ci_hi = rel_lift + t_crit * se_rel
    else:
        rel_ci_lo, rel_ci_hi = np.nan, np.nan

    return {
        "mean_t": m_t,
        "mean_c": m_c,
        "diff": diff,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "rel_lift_pct": rel_lift,
        "rel_ci_lo": rel_ci_lo,
        "rel_ci_hi": rel_ci_hi,
        "t_stat": t_stat,
        "df": df_w,
        "p_val": p_val,
    }


def print_table(title: str, headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> None:
    """Print a clean ASCII table."""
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


def format_pval(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def plot_novelty_trend(weekly_df: pd.DataFrame, overall_lift_pct: float, total_users: int) -> None:
    """Save a clean 2-panel novelty trend chart to assets/novelty_trend.png."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 7.2), dpi=180, sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.18},
    )
    fig.patch.set_facecolor("white")

    x = weekly_df["launch_week"].to_numpy()
    week_labels = [f"LW{int(w)}\n({d})" for w, d in zip(weekly_df["launch_week"], weekly_df["week_start"])]

    # Top panel: weekly night orders per assigned user
    ax1.axvspan(0.6, 2.4, color="#FEF5E7", alpha=0.85, zorder=0, label="Early period (LW1–LW2)")
    ax1.plot(
        x, weekly_df["fd_orders_per_user"],
        marker="o", linewidth=2.4, markersize=7, color="#0F766E", label="free_delivery",
    )
    ax1.plot(
        x, weekly_df["ctrl_orders_per_user"],
        marker="s", linewidth=2.2, markersize=6.5, color="#475569", linestyle="--", label="control",
    )

    for xi, yf, yc in zip(x, weekly_df["fd_orders_per_user"], weekly_df["ctrl_orders_per_user"]):
        ax1.annotate(f"{yf:.3f}", (xi, yf), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8, fontweight="bold", color="#0F766E")
        ax1.annotate(f"{yc:.3f}", (xi, yc), textcoords="offset points", xytext=(0, -13),
                     ha="center", fontsize=7.5, color="#475569")

    y_max = max(weekly_df["fd_orders_per_user"].max(), weekly_df["ctrl_orders_per_user"].max())
    y_min = min(weekly_df["fd_orders_per_user"].min(), weekly_df["ctrl_orders_per_user"].min())
    ax1.set_ylim(max(0.0, y_min - 0.025), y_max + 0.028)
    ax1.set_ylabel("Night Orders / Assigned User", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.grid(axis="y", linestyle=":", alpha=0.55, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)

    # Bottom panel: % lift with 95% CI error bars
    ax2.axvspan(0.6, 2.4, color="#FEF5E7", alpha=0.85, zorder=0)
    yerr_lo = weekly_df["rel_lift_pct"] - weekly_df["rel_ci_lo"]
    yerr_hi = weekly_df["rel_ci_hi"] - weekly_df["rel_lift_pct"]

    ax2.axhline(0.0, color="#64748B", linewidth=1.0, zorder=1)
    ax2.axhline(
        overall_lift_pct, color="#D97706", linewidth=1.5, linestyle=":", zorder=1,
        label=f"8-week pooled lift (+{overall_lift_pct:.2f}%)",
    )
    ax2.errorbar(
        x, weekly_df["rel_lift_pct"],
        yerr=[yerr_lo, yerr_hi],
        fmt="o-", linewidth=2.2, markersize=7, color="#0F766E",
        ecolor="#0F766E", elinewidth=1.4, capsize=4, capthick=1.4,
        zorder=3, label="Weekly % lift (±95% CI)",
    )

    for xi, lift, hi in zip(x, weekly_df["rel_lift_pct"], weekly_df["rel_ci_hi"]):
        lbl = "0.0%" if abs(lift) < 0.05 else f"{lift:+.1f}%"
        ax2.annotate(
            lbl,
            (xi, hi),
            textcoords="offset points", xytext=(0, 6),
            ha="center", fontsize=8.2, fontweight="bold", color="#0F766E",
        )

    ci_span_lo = min(0.0, float(weekly_df["rel_ci_lo"].min()))
    ci_span_hi = float(weekly_df["rel_ci_hi"].max())
    ax2.set_ylim(ci_span_lo - 4.5, ci_span_hi + 8.0)
    ax2.set_ylabel("Relative Lift vs Control (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.set_xlabel("Launch Week (2026-09-28 to 2026-11-22)", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(week_labels, fontsize=8.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)

    fig.suptitle(
        "Night Free-Delivery Experiment: Novelty Check (Launch Weeks 1–8)",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.968,
    )
    fig.text(
        0.5, 0.918,
        f"Assigned users n = {total_users:,} (21,098 free_delivery vs 20,902 control)  |  00:00–03:59 IST orders only",
        ha="center", fontsize=9.2, color="#475569",
    )

    fig.subplots_adjust(left=0.09, right=0.96, top=0.875, bottom=0.11)
    fig.savefig(CHART_PATH, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    orders = pd.read_parquet(ORDERS_PATH)
    ea = pd.read_csv(EXP_PATH)

    assert ea["customer_id"].is_unique, "Duplicate customer_id in experiment_assignment.csv"
    assert set(ea["experiment_group"].unique()) == {"control", "free_delivery"}, (
        f"Unexpected experiment groups: {set(ea['experiment_group'].unique())}"
    )

    # Filter to night orders since launch
    since = orders.loc[orders["since_launch"]].copy()
    night = since.loc[since["is_night"]].copy()
    day = since.loc[~since["is_night"]].copy()

    assert night["customer_id"].isin(ea["customer_id"]).all(), (
        "Found night customers missing from experiment_assignment.csv"
    )

    # =========================================================================
    # 1. Sample Ratio Mismatch (SRM) Chi-Square Test (50/50 split)
    # =========================================================================
    grp_counts = ea["experiment_group"].value_counts()
    n_fd = int(grp_counts["free_delivery"])
    n_ctrl = int(grp_counts["control"])
    n_total = n_fd + n_ctrl
    expected = n_total / 2.0
    srm_res = stats.chisquare([n_fd, n_ctrl], f_exp=[expected, expected])
    srm_status = "PASS (no SRM detected at alpha=0.01)" if srm_res.pvalue >= 0.01 else "FAIL (SRM detected!)"

    print_table(
        "1. Sample Ratio Mismatch (SRM) Check — 50/50 Expected Split",
        ["Group", "Observed", "Expected", "Share %", "Diff vs Expected"],
        [
            ["free_delivery", f"{n_fd:,}", f"{expected:,.1f}", f"{100 * n_fd / n_total:.3f}%", f"{n_fd - expected:+.1f}"],
            ["control", f"{n_ctrl:,}", f"{expected:,.1f}", f"{100 * n_ctrl / n_total:.3f}%", f"{n_ctrl - expected:+.1f}"],
            ["Total", f"{n_total:,}", f"{n_total:,.1f}", "100.000%", "0.0"],
        ],
    )
    print(f"Chi-square statistic = {srm_res.statistic:.4f}, df = 1, p-value = {srm_res.pvalue:.4f} -> {srm_status}\n")

    # =========================================================================
    # 2. User-Level Metrics (Welch's t-test, 95% CI, p-value)
    # =========================================================================
    user_agg = (
        night.groupby("customer_id", as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            night_gmv=("gmv", "sum"),
            night_cm_pre=("cm_before_night_store", "sum"),
        )
    )
    users = ea.merge(user_agg, on="customer_id", how="left")
    for col in ("night_orders", "night_gmv", "night_cm_pre"):
        users[col] = users[col].fillna(0.0)
    users["converted"] = (users["night_orders"] >= 1).astype(float)

    # Also add day orders/user as a quick cannibalization check
    day_agg = day.groupby("customer_id", as_index=False).size().rename(columns={"size": "day_orders"})
    users = users.merge(day_agg, on="customer_id", how="left")
    users["day_orders"] = users["day_orders"].fillna(0.0)

    fd_u = users.loc[users["experiment_group"] == "free_delivery"]
    ct_u = users.loc[users["experiment_group"] == "control"]

    user_metrics = [
        ("Conversion (>=1 night ord)", "converted", True),
        ("Night Orders / User", "night_orders", False),
        ("Night GMV / User (INR)", "night_gmv", False),
        ("Night CM pre-Store / User (INR)", "night_cm_pre", False),
    ]
    user_rows = []
    overall_orders_lift = 0.0
    for label, col, is_pct in user_metrics:
        s = welch_summary(fd_u[col], ct_u[col])
        if col == "night_orders":
            overall_orders_lift = s["rel_lift_pct"]
        if is_pct:
            m_t_str = f"{s['mean_t'] * 100:.2f}%"
            m_c_str = f"{s['mean_c'] * 100:.2f}%"
            diff_str = f"{s['diff'] * 100:+.2f} pp"
            ci_str = f"[{s['ci_lo'] * 100:+.2f}, {s['ci_hi'] * 100:+.2f}] pp"
        else:
            m_t_str = f"{s['mean_t']:.4f}" if col == "night_orders" else f"{s['mean_t']:.2f}"
            m_c_str = f"{s['mean_c']:.4f}" if col == "night_orders" else f"{s['mean_c']:.2f}"
            diff_str = f"{s['diff']:+.4f}" if col == "night_orders" else f"{s['diff']:+.2f}"
            ci_str = (
                f"[{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]"
                if col == "night_orders"
                else f"[{s['ci_lo']:+.2f}, {s['ci_hi']:+.2f}]"
            )
        user_rows.append([
            label, m_t_str, m_c_str, diff_str, f"{s['rel_lift_pct']:+.2f}%",
            ci_str, f"{s['t_stat']:.2f}", format_pval(s["p_val"]),
        ])

    print_table(
        "2. User-Level Metrics Since Launch (Welch's t-test, 95% CI)",
        ["Metric", "free_delivery", "control", "Abs Diff", "Rel Lift", "95% CI (Diff)", "t-stat", "p-value"],
        user_rows,
    )

    day_check = welch_summary(fd_u["day_orders"], ct_u["day_orders"])
    print(
        f"Cannibalization check (Day orders/user): free_delivery={day_check['mean_t']:.4f} vs "
        f"control={day_check['mean_c']:.4f} ({day_check['rel_lift_pct']:+.2f}%, p={format_pval(day_check['p_val'])})\n"
    )

    # =========================================================================
    # 3. Order-Level Metrics Among Night Buyers
    # =========================================================================
    night_g = night.merge(ea[["customer_id", "experiment_group"]], on="customer_id", how="left")
    fd_o = night_g.loc[night_g["experiment_group"] == "free_delivery"]
    ct_o = night_g.loc[night_g["experiment_group"] == "control"]

    order_metrics = [
        ("AOV / GMV (INR)", "gmv"),
        ("Delivery Fee / Order (INR)", "delivery_fee"),
        ("Discount / Order (INR)", "discount"),
        ("Net Revenue / Order (INR)", "net_revenue"),
        ("CM pre-Store / Order (INR)", "cm_before_night_store"),
        ("CM post-Store Alloc / Order (INR)", "contribution_margin"),
    ]
    order_rows = []
    for label, col in order_metrics:
        s = welch_summary(fd_o[col], ct_o[col])
        if np.isfinite(s["rel_lift_pct"]) and s["mean_c"] > 0:
            rel_str = f"{s['rel_lift_pct']:+.2f}%"
        elif s["mean_c"] < 0:
            rel_str = "N/A (neg base)"
        else:
            rel_str = "N/A"
        order_rows.append([
            label, f"{s['mean_t']:.2f}", f"{s['mean_c']:.2f}", f"{s['diff']:+.2f}",
            rel_str, f"[{s['ci_lo']:+.2f}, {s['ci_hi']:+.2f}]", format_pval(s["p_val"]),
        ])
    print_table(
        f"3. Order-Level Metrics Among Night Buyers (n={len(fd_o):,} fd vs {len(ct_o):,} ctrl)",
        ["Metric", "free_delivery", "control", "Abs Diff", "Rel Lift", "95% CI (Diff)", "p-value"],
        order_rows,
    )

    # =========================================================================
    # 4. Novelty Check: Week-over-Week Lift for Launch Weeks 1–8
    # =========================================================================
    weekly_records = []
    for wnum in range(9, 17):
        lw = wnum - 8
        w_start = (pd.Timestamp("2026-08-03") + pd.Timedelta(days=(wnum - 1) * 7)).strftime("%b %d")
        w_night = night.loc[night["week_num"] == wnum]
        w_agg = w_night.groupby("customer_id", as_index=False).size().rename(columns={"size": "w_orders"})
        w_users = ea[["customer_id", "experiment_group"]].merge(w_agg, on="customer_id", how="left")
        w_users["w_orders"] = w_users["w_orders"].fillna(0.0)
        w_users["w_conv"] = (w_users["w_orders"] >= 1).astype(float)

        w_fd = w_users.loc[w_users["experiment_group"] == "free_delivery"]
        w_ct = w_users.loc[w_users["experiment_group"] == "control"]
        res = welch_summary(w_fd["w_orders"], w_ct["w_orders"])
        res_conv = welch_summary(w_fd["w_conv"], w_ct["w_conv"])

        weekly_records.append({
            "launch_week": lw,
            "week_num": wnum,
            "week_start": w_start,
            "fd_orders": int(w_fd["w_orders"].sum()),
            "ctrl_orders": int(w_ct["w_orders"].sum()),
            "fd_orders_per_user": res["mean_t"],
            "ctrl_orders_per_user": res["mean_c"],
            "abs_diff": res["diff"],
            "rel_lift_pct": res["rel_lift_pct"],
            "rel_ci_lo": res["rel_ci_lo"],
            "rel_ci_hi": res["rel_ci_hi"],
            "p_val": res["p_val"],
            "conv_lift_pct": res_conv["rel_lift_pct"],
        })

    weekly_df = pd.DataFrame(weekly_records)
    week_rows = [
        [
            f"LW{int(r['launch_week'])} ({r['week_start']})",
            f"{int(r['fd_orders']):,}",
            f"{int(r['ctrl_orders']):,}",
            f"{r['fd_orders_per_user']:.4f}",
            f"{r['ctrl_orders_per_user']:.4f}",
            f"{r['rel_lift_pct']:+.2f}%",
            f"[{r['rel_ci_lo']:+.1f}%, {r['rel_ci_hi']:+.1f}%]",
            format_pval(r["p_val"]),
            f"{r['conv_lift_pct']:+.2f}%",
        ]
        for _, r in weekly_df.iterrows()
    ]
    print_table(
        "4. Novelty Check: Week-over-Week Night Orders/User Lift (Launch Weeks 1–8)",
        ["Launch Week", "FD Ord", "Ctrl Ord", "FD Ord/User", "Ctrl Ord/User", "Lift %", "95% CI (Lift)", "p-value", "Conv Lift"],
        week_rows,
    )

    # Trend summary: Early (LW1-2) vs Mid (LW3-5) vs Late (LW6-8) + linear regression slope
    lw12 = float(weekly_df.loc[weekly_df["launch_week"].isin([1, 2]), "rel_lift_pct"].mean())
    lw35 = float(weekly_df.loc[weekly_df["launch_week"].isin([3, 4, 5]), "rel_lift_pct"].mean())
    lw68 = float(weekly_df.loc[weekly_df["launch_week"].isin([6, 7, 8]), "rel_lift_pct"].mean())
    reg = stats.linregress(weekly_df["launch_week"], weekly_df["rel_lift_pct"])

    print("=== Habit vs Novelty Diagnostics ===")
    print(f"  Avg % lift — LW1–2 (Early): {lw12:+.2f}%")
    print(f"  Avg % lift — LW3–5 (Mid)  : {lw35:+.2f}%")
    print(f"  Avg % lift — LW6–8 (Late) : {lw68:+.2f}%")
    print(
        f"  Linear trend (lift % per week): slope = {reg.slope:+.2f} pp/week, "
        f"R^2 = {reg.rvalue ** 2:.3f}, p-value = {reg.pvalue:.4f}"
    )

    # Save chart
    plot_novelty_trend(weekly_df, overall_orders_lift, n_total)
    print(f"\nSaved novelty trend chart to: {CHART_PATH}")


if __name__ == "__main__":
    main()
