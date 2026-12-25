"""Unit economics pipeline for the Zippto Night Owl Data Analyst project."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CLEAN_ORDERS_PATH = DATA_DIR / "clean_orders.parquet"
STORES_PATH = PROJECT_ROOT / "stores.csv"
RIDER_COST_PATH = PROJECT_ROOT / "cost_rider_by_hour.csv"
COST_SHEET_PATH = PROJECT_ROOT / "cost_sheet.json"
OUTPUT_PATH = DATA_DIR / "orders_with_margin.parquet"

LAUNCH_DATE = pd.Timestamp("2026-09-28")
HOUR_BAND_ORDER = [
    "00:00-03:59 (Night)",
    "04:00-05:59 (Early)",
    "06:00-11:59 (Morning)",
    "12:00-16:59 (Afternoon)",
    "17:00-21:59 (Evening)",
    "22:00-23:59 (Late Evening)",
]


def assign_hour_band(hour: pd.Series) -> pd.Series:
    """Bucket IST hours (0-23) into reporting hour bands."""
    bands = pd.Series("Unknown", index=hour.index, dtype="string")
    bands.loc[hour.between(0, 3)] = "00:00-03:59 (Night)"
    bands.loc[hour.between(4, 5)] = "04:00-05:59 (Early)"
    bands.loc[hour.between(6, 11)] = "06:00-11:59 (Morning)"
    bands.loc[hour.between(12, 16)] = "12:00-16:59 (Afternoon)"
    bands.loc[hour.between(17, 21)] = "17:00-21:59 (Evening)"
    bands.loc[hour.between(22, 23)] = "22:00-23:59 (Late Evening)"
    assert (bands != "Unknown").all(), "Unmapped hour found when assigning hour_band"
    return bands


def print_table(title: str, headers: list[str], rows: list[list[str]], alignments: list[str] | None = None) -> None:
    """Print a clean ASCII table."""
    if alignments is None:
        alignments = ["<"] + [">"] * (len(headers) - 1)
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    def fmt_row(vals: list[str], aligns: list[str]) -> str:
        cells = [
            vals[i].ljust(widths[i]) if aligns[i] == "<" else vals[i].rjust(widths[i])
            for i in range(len(vals))
        ]
        return "| " + " | ".join(cells) + " |"

    print(f"=== {title} ===")
    print(sep)
    print(fmt_row(headers, ["<"] * len(headers)))
    print(sep)
    for r in rows:
        print(fmt_row(r, alignments))
    print(sep)
    print()


def main() -> None:
    orders = pd.read_parquet(CLEAN_ORDERS_PATH)
    stores = pd.read_csv(STORES_PATH)
    rider_costs = pd.read_csv(RIDER_COST_PATH)
    with COST_SHEET_PATH.open("r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    gross_margin_rate = float(cost_sheet["gross_margin_on_goods"])
    packaging_cost_val = float(cost_sheet["packaging_cost_per_order"])
    night_store_fixed_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    # Normalize order_date type for reliable joins
    orders["order_date"] = pd.to_datetime(orders["order_date"]).dt.date

    # Join store night_enabled flag
    df = orders.merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
    assert df["night_enabled"].notna().all(), "Missing store_id match in stores.csv"

    # Validate night orders only occur at night-enabled stores
    non_ne_night = int((df["is_night"] & df["since_launch"] & (~df["night_enabled"])).sum())
    assert non_ne_night == 0, (
        f"Found {non_ne_night} night orders at non-night-enabled stores"
    )

    # Join rider cost on IST hour
    df = df.merge(
        rider_costs.rename(columns={"rider_cost_per_order": "rider_cost"}),
        on="hour",
        how="left",
    )
    assert df["rider_cost"].notna().all(), "Missing hour match in cost_rider_by_hour.csv"

    # Apply exact cost_sheet.json unit economics formulas
    df["gross_margin_rev"] = gross_margin_rate * (df["gmv"] - df["discount"])
    df["net_revenue"] = df["gross_margin_rev"] + df["delivery_fee"]
    df["packaging_cost"] = packaging_cost_val

    # Build full night-enabled store x night grid since launch (includes zero-order store-nights)
    launch_end = pd.Timestamp(df["order_date"].max())
    all_nights = pd.date_range(LAUNCH_DATE, launch_end, freq="D").date
    night_enabled_stores = stores.loc[stores["night_enabled"], ["store_id", "city"]].copy()

    store_night_grid = (
        night_enabled_stores.assign(_k=1)
        .merge(pd.DataFrame({"order_date": all_nights, "_k": 1}), on="_k")
        .drop(columns="_k")
    )

    night_order_counts = (
        df.loc[df["is_night"] & df["since_launch"] & df["night_enabled"]]
        .groupby(["store_id", "order_date"], as_index=False)
        .size()
        .rename(columns={"size": "store_night_orders"})
    )

    store_night_grid = store_night_grid.merge(
        night_order_counts, on=["store_id", "order_date"], how="left"
    )
    store_night_grid["store_night_orders"] = (
        store_night_grid["store_night_orders"].fillna(0).astype("int64")
    )
    store_night_grid["night_store_cost_total"] = night_store_fixed_cost

    total_store_nights = len(store_night_grid)
    zero_order_store_nights = int((store_night_grid["store_night_orders"] == 0).sum())
    total_night_store_cost_all = float(store_night_grid["night_store_cost_total"].sum())

    # Allocate ₹2,300 across orders within each active store-night
    active_sn = store_night_grid.loc[
        store_night_grid["store_night_orders"] > 0,
        ["store_id", "order_date", "store_night_orders"],
    ].copy()
    active_sn["allocated_night_store_cost"] = (
        night_store_fixed_cost / active_sn["store_night_orders"]
    )

    df = df.merge(active_sn, on=["store_id", "order_date"], how="left")
    is_charged_night = df["is_night"] & df["since_launch"] & df["night_enabled"]
    df["store_night_orders"] = df["store_night_orders"].where(is_charged_night, 0).fillna(0).astype("int64")
    df["night_store_cost"] = df["allocated_night_store_cost"].where(is_charged_night, 0.0).fillna(0.0)
    df = df.drop(columns=["allocated_night_store_cost"])

    df["cm_before_night_store"] = (
        df["net_revenue"] - df["rider_cost"] - df["packaging_cost"]
    )
    df["contribution_margin"] = df["cm_before_night_store"] - df["night_store_cost"]
    df["hour_band"] = assign_hour_band(df["hour"])

    # Verify reconciliation
    allocated_sum = float(df["night_store_cost"].sum())
    expected_active_sum = float((len(active_sn)) * night_store_fixed_cost)
    assert abs(allocated_sum - expected_active_sum) < 1e-4, (
        f"Allocated night store cost mismatch: {allocated_sum:.2f} vs {expected_active_sum:.2f}"
    )

    # Save enriched dataset
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved enriched orders to: {OUTPUT_PATH}")
    print(f"Shape: {len(df):,} rows x {df.shape[1]} cols")
    print(
        f"Night store-night grid: {len(night_enabled_stores)} stores x {len(all_nights)} nights "
        f"({LAUNCH_DATE:%Y-%m-%d} to {launch_end:%Y-%m-%d}) = {total_store_nights:,} store-nights "
        f"({zero_order_store_nights:,} zero-order store-nights)"
    )
    print(
        f"Total night store cost (incl. zero-order store-nights): "
        f"INR {total_night_store_cost_all:,.2f} "
        f"(allocated across orders: INR {allocated_sum:,.2f})"
    )
    print()

    # All reporting below is since launch (2026-09-28 onwards)
    since = df.loc[df["since_launch"]].copy()
    night_df = since.loc[since["is_night"]]
    day_df = since.loc[~since["is_night"]]

    # 1. Night vs Day CM/order bridge (including zero-order store-nights in total night store cost)
    n_night = len(night_df)
    n_day = len(day_df)
    night_store_cost_per_order = total_night_store_cost_all / n_night
    night_cm_per_order = float(night_df["cm_before_night_store"].sum() - total_night_store_cost_all) / n_night
    day_cm_per_order = float(day_df["contribution_margin"].mean())

    bridge_rows = [
        ["Order count", f"{n_night:,}", f"{n_day:,}"],
        ["Avg GMV (INR)", f"{night_df['gmv'].mean():,.2f}", f"{day_df['gmv'].mean():,.2f}"],
        ["Avg Discount (INR)", f"-{night_df['discount'].mean():,.2f}", f"-{day_df['discount'].mean():,.2f}"],
        ["Avg Net GMV after discount (INR)", f"{(night_df['gmv'] - night_df['discount']).mean():,.2f}", f"{(day_df['gmv'] - day_df['discount']).mean():,.2f}"],
        ["22% Gross Margin on Goods (INR)", f"{night_df['gross_margin_rev'].mean():,.2f}", f"{day_df['gross_margin_rev'].mean():,.2f}"],
        ["(+) Avg Delivery Fee (INR)", f"+{night_df['delivery_fee'].mean():,.2f}", f"+{day_df['delivery_fee'].mean():,.2f}"],
        ["= Net Revenue / Order (INR)", f"{night_df['net_revenue'].mean():,.2f}", f"{day_df['net_revenue'].mean():,.2f}"],
        ["(-) Rider Cost / Order (INR)", f"-{night_df['rider_cost'].mean():,.2f}", f"-{day_df['rider_cost'].mean():,.2f}"],
        ["(-) Packaging Cost / Order (INR)", f"-{night_df['packaging_cost'].mean():,.2f}", f"-{day_df['packaging_cost'].mean():,.2f}"],
        ["= CM before Night Store Cost (INR)", f"{night_df['cm_before_night_store'].mean():,.2f}", f"{day_df['cm_before_night_store'].mean():,.2f}"],
        ["(-) Night Store Cost / Order (INR)", f"-{night_store_cost_per_order:,.2f}", "0.00"],
        ["= Contribution Margin / Order (INR)", f"{night_cm_per_order:,.2f}", f"{day_cm_per_order:,.2f}"],
    ]
    print_table(
        "1. Night vs Day CM/Order Bridge (Since Launch, incl. zero-order store-nights)",
        ["Bridge Component", "Night (00:00-03:59 IST)", "Day (Other Hours)"],
        bridge_rows,
    )

    # 2a. CM/order by city (since launch) — Night vs Day & Overall, including zero-order store-nights
    city_sn_cost = (
        store_night_grid.groupby("city", as_index=False)["night_store_cost_total"]
        .sum()
        .rename(columns={"night_store_cost_total": "city_night_store_cost"})
    )
    city_rows = []
    for city in sorted(since["city"].unique()):
        c_night = night_df.loc[night_df["city"] == city]
        c_day = day_df.loc[day_df["city"] == city]
        c_all = since.loc[since["city"] == city]
        c_store_cost = float(city_sn_cost.loc[city_sn_cost["city"] == city, "city_night_store_cost"].iloc[0])
        c_night_cm = float(c_night["cm_before_night_store"].sum() - c_store_cost) / len(c_night)
        c_day_cm = float(c_day["contribution_margin"].mean())
        c_all_cm = float(c_all["cm_before_night_store"].sum() - c_store_cost) / len(c_all)
        c_zero_sn = int(
            ((store_night_grid["city"] == city) & (store_night_grid["store_night_orders"] == 0)).sum()
        )
        city_rows.append([
            city,
            f"{len(c_night):,}",
            f"{c_night['gmv'].mean():,.2f}",
            f"{c_night['cm_before_night_store'].mean():,.2f}",
            f"{c_store_cost / len(c_night):,.2f}",
            f"{c_night_cm:,.2f}",
            f"{c_day_cm:,.2f}",
            f"{c_all_cm:,.2f}",
            f"{c_zero_sn}",
        ])
    city_rows.sort(key=lambda r: float(r[5].replace(",", "")))
    print_table(
        "2a. CM/Order by City (Since Launch, sorted by Night CM/Order asc)",
        ["City", "Night Ord", "Night AOV", "Night CM pre-Store", "Store Cost/Ord", "Night CM/Ord", "Day CM/Ord", "All CM/Ord", "Zero-Ord SN"],
        city_rows,
    )

    # 2b. CM/order by hour band (since launch)
    band_rows = []
    for band in HOUR_BAND_ORDER:
        b = since.loc[since["hour_band"] == band]
        if b.empty:
            continue
        is_night_band = band == "00:00-03:59 (Night)"
        store_cost_tot = total_night_store_cost_all if is_night_band else 0.0
        b_store_per_ord = store_cost_tot / len(b)
        b_cm_per_ord = float(b["cm_before_night_store"].sum() - store_cost_tot) / len(b)
        band_rows.append([
            band,
            f"{len(b):,}",
            f"{b['gmv'].mean():,.2f}",
            f"{b['net_revenue'].mean():,.2f}",
            f"{b['rider_cost'].mean():,.2f}",
            f"{b['packaging_cost'].mean():,.2f}",
            f"{b_store_per_ord:,.2f}",
            f"{b_cm_per_ord:,.2f}",
        ])
    print_table(
        "2b. CM/Order by Hour Band (Since Launch)",
        ["Hour Band", "Orders", "Avg GMV", "Net Rev", "Rider", "Pkg", "Store Cost", "CM/Order"],
        band_rows,
    )

    # 3. Break-even orders per store-night required to cover INR 2,300
    be_rows = []
    overall_pre_store = float(night_df["cm_before_night_store"].mean())
    overall_avg_ord_sn = n_night / total_store_nights
    overall_be = night_store_fixed_cost / overall_pre_store if overall_pre_store > 0 else math.inf
    overall_gap = overall_avg_ord_sn - overall_be if math.isfinite(overall_be) else -math.inf
    be_rows.append([
        "ALL NIGHT STORES",
        f"{overall_pre_store:,.2f}",
        f"{overall_avg_ord_sn:,.2f}",
        f"{overall_be:,.2f}" if math.isfinite(overall_be) else "Never (<=0)",
        f"{math.ceil(overall_be):,}" if math.isfinite(overall_be) else "N/A",
        f"{overall_gap:+,.2f}" if math.isfinite(overall_gap) else "N/A",
    ])
    for city in sorted(since["city"].unique()):
        c_night = night_df.loc[night_df["city"] == city]
        c_sn = int((store_night_grid["city"] == city).sum())
        c_pre = float(c_night["cm_before_night_store"].mean())
        c_avg = len(c_night) / c_sn
        c_be = night_store_fixed_cost / c_pre if c_pre > 0 else math.inf
        c_gap = c_avg - c_be if math.isfinite(c_be) else -math.inf
        be_rows.append([
            city,
            f"{c_pre:,.2f}",
            f"{c_avg:,.2f}",
            f"{c_be:,.2f}" if math.isfinite(c_be) else "Never (<=0)",
            f"{math.ceil(c_be):,}" if math.isfinite(c_be) else "N/A",
            f"{c_gap:+,.2f}" if math.isfinite(c_gap) else "N/A",
        ])
    print_table(
        f"3. Break-Even Orders per Store-Night (to cover INR {night_store_fixed_cost:,.0f})",
        ["Scope", "CM pre-Store/Ord", "Actual Ord/SN", "Break-Even Ord/SN", "Ceil Orders", "Gap vs BE"],
        be_rows,
    )


if __name__ == "__main__":
    main()
