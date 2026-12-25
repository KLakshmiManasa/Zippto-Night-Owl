"""Data cleaning pipeline for the Zippto Night Owl Data Analyst project."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_PATH = DATA_DIR / "clean_orders.parquet"

CANONICAL_CITIES = {"Bengaluru", "Mumbai", "Gurugram", "Hyderabad"}
CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

DATASET_START_DATE = pd.Timestamp("2026-08-03")
LAUNCH_TIMESTAMP_IST = pd.Timestamp("2026-09-28 00:00:00")


def load_raw_inputs(root: Path) -> dict[str, object]:
    """Load all raw CSV datasets and cost_sheet.json."""
    datasets: dict[str, object] = {
        "orders": pd.read_csv(root / "orders.csv"),
        "customers": pd.read_csv(root / "customers.csv"),
        "stores": pd.read_csv(root / "stores.csv"),
        "riders": pd.read_csv(root / "riders.csv"),
        "experiment_assignment": pd.read_csv(root / "experiment_assignment.csv"),
        "cost_rider_by_hour": pd.read_csv(root / "cost_rider_by_hour.csv"),
    }
    with (root / "cost_sheet.json").open("r", encoding="utf-8") as f:
        datasets["cost_sheet"] = json.load(f)

    print("=== Loaded Raw Inputs ===")
    for name, obj in datasets.items():
        if isinstance(obj, pd.DataFrame):
            print(f"  {name}: {len(obj):,} rows x {obj.shape[1]} cols")
        else:
            print(f"  {name}: {len(obj)} keys ({', '.join(obj.keys())})")
    print()
    return datasets


def standardize_city(series: pd.Series) -> pd.Series:
    """Strip whitespace and map all city spellings to canonical names."""
    cleaned = series.astype("string").str.strip().str.lower()
    mapped = cleaned.map(CITY_MAP)
    unmapped_mask = mapped.isna()
    if unmapped_mask.any():
        unmapped_vals = sorted(series.loc[unmapped_mask].astype(str).unique().tolist())
        raise AssertionError(f"Unmapped city values found: {unmapped_vals}")
    assert set(mapped.unique()).issubset(CANONICAL_CITIES), (
        f"Unexpected canonical city values: {set(mapped.unique())}"
    )
    return mapped.astype("string")


def convert_to_naive_ist(df: pd.DataFrame) -> tuple[pd.Series, int]:
    """Convert created_at timestamps to naive IST (Asia/Kolkata).

    Rows with source_system == 'legacy_pos' are UTC (ending in 'Z').
    Rows with source_system == 'app' are already in IST.
    """
    unknown_sources = set(df["source_system"].dropna().unique()) - {"legacy_pos", "app"}
    assert not unknown_sources, f"Unexpected source_system values: {unknown_sources}"
    assert df["source_system"].notna().all(), "Null source_system values found"

    is_utc = df["source_system"] == "legacy_pos"
    assert df.loc[is_utc, "created_at"].str.endswith("Z").all(), (
        "Found legacy_pos rows without trailing 'Z' in created_at"
    )
    assert not df.loc[~is_utc, "created_at"].str.endswith("Z").any(), (
        "Found app rows unexpectedly ending in 'Z'"
    )

    utc_count = int(is_utc.sum())
    ist_ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    ist_ts.loc[is_utc] = (
        pd.to_datetime(df.loc[is_utc, "created_at"], utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
        .astype("datetime64[ns]")
    )
    ist_ts.loc[~is_utc] = pd.to_datetime(df.loc[~is_utc, "created_at"]).astype(
        "datetime64[ns]"
    )

    assert ist_ts.notna().all(), "Failed to parse one or more created_at timestamps"
    return ist_ts, utc_count


def print_quality_table(rows: list[tuple[str, str, str]]) -> None:
    """Print a clean ASCII before/after data quality comparison table."""
    metric_w = max(len("Metric"), *(len(r[0]) for r in rows))
    before_w = max(len("Before (Raw orders.csv)"), *(len(r[1]) for r in rows))
    after_w = max(len("After (clean_orders.parquet)"), *(len(r[2]) for r in rows))

    sep = f"+-{'-' * metric_w}-+-{'-' * before_w}-+-{'-' * after_w}-+"
    header = (
        f"| {'Metric'.ljust(metric_w)} "
        f"| {'Before (Raw orders.csv)'.ljust(before_w)} "
        f"| {'After (clean_orders.parquet)'.ljust(after_w)} |"
    )
    print("=== Before / After Data Quality Table ===")
    print(sep)
    print(header)
    print(sep)
    for metric, before_val, after_val in rows:
        print(
            f"| {metric.ljust(metric_w)} "
            f"| {before_val.rjust(before_w)} "
            f"| {after_val.rjust(after_w)} |"
        )
    print(sep)


def main() -> None:
    datasets = load_raw_inputs(PROJECT_ROOT)
    raw_orders: pd.DataFrame = datasets["orders"]

    # Validate dimension tables have canonical cities
    for dim_name in ("customers", "stores", "riders"):
        dim_cities = set(datasets[dim_name]["city"].unique())
        assert dim_cities.issubset(CANONICAL_CITIES), (
            f"Unexpected cities in {dim_name}: {dim_cities}"
        )

    # 2. Log raw row count
    raw_row_count = len(raw_orders)
    raw_unique_ids = raw_orders["order_id"].nunique()
    raw_unique_cities = raw_orders["city"].nunique(dropna=False)
    raw_dup_count = int(raw_orders.duplicated(subset=["order_id"], keep="first").sum())
    raw_test_count = int(raw_orders["is_test"].sum())
    raw_cancelled_count = int((raw_orders["status"] == "CANCELLED").sum())
    raw_refunded_count = int((raw_orders["status"] == "REFUNDED").sum())
    raw_neg_gmv_count = int((raw_orders["gmv"] < 0).sum())
    raw_null_delivered_mins = int(raw_orders["delivered_minutes"].isna().sum())
    raw_gross_gmv_delivered = float(
        raw_orders.loc[raw_orders["status"] == "DELIVERED", "gmv"].sum()
    )
    raw_refund_gmv = float(
        (-raw_orders.loc[raw_orders["status"] == "REFUNDED", "gmv"]).sum()
    )

    print("=== Cleaning Steps ===")
    print(f"Raw orders.csv row count: {raw_row_count:,}")

    df = raw_orders.copy()

    # 3. Standardize city names
    standardized_city = standardize_city(df["city"])
    city_changed = int((df["city"].astype("string") != standardized_city).sum())
    df["city"] = standardized_city
    print(
        f"City spellings standardized: {city_changed:,} rows updated -> "
        f"{sorted(df['city'].unique().tolist())} (0 unmapped)"
    )

    # 4. Convert timestamps to naive IST
    df["created_at"], utc_converted_count = convert_to_naive_ist(df)
    print(
        f"Timestamps converted from UTC (legacy_pos) to naive IST: "
        f"{utc_converted_count:,}"
    )

    # 5. Deduplicate on order_id (keep first)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first").copy()
    dups_removed = before_dedup - len(df)
    print(f"Duplicate rows removed (order_id, keep='first'): {dups_removed:,}")

    # 6. Remove test orders
    before_test = len(df)
    df = df.loc[~df["is_test"]].copy()
    test_removed = before_test - len(df)
    print(
        f"Test orders removed (is_test == True): {test_removed:,} "
        f"(raw is_test == True rows before dedup: {raw_test_count:,})"
    )

    # 7. Separate REFUNDED rows, aggregate per original order_id, left-join onto DELIVERED
    refunds = df.loc[df["status"] == "REFUNDED"].copy()
    assert refunds["order_id"].str.endswith("-R").all(), (
        "Found REFUNDED rows whose order_id does not end in '-R'"
    )
    assert (refunds["gmv"] < 0).all(), "Found REFUNDED rows with non-negative gmv"
    assert (df.loc[df["status"] != "REFUNDED", "gmv"] >= 0).all(), (
        "Found non-REFUNDED rows with negative gmv"
    )

    refunds["orig_order_id"] = refunds["order_id"].str.removesuffix("-R")
    refunds["refund_gmv"] = -refunds["gmv"]
    refund_agg = (
        refunds.groupby("orig_order_id", as_index=False)["refund_gmv"]
        .sum()
        .rename(columns={"orig_order_id": "order_id"})
    )

    cancelled_removed = int((df["status"] == "CANCELLED").sum())
    delivered = df.loc[df["status"] == "DELIVERED"].copy()
    delivered = delivered.merge(refund_agg, on="order_id", how="left")
    delivered["refund_gmv"] = delivered["refund_gmv"].fillna(0.0)

    total_refund_source = float((-refunds["gmv"]).sum())
    total_refund_joined = float(delivered["refund_gmv"].sum())
    assert abs(total_refund_source - total_refund_joined) < 1e-6, (
        f"Refund mismatch after join: source={total_refund_source:.2f}, "
        f"joined={total_refund_joined:.2f}"
    )
    print(
        f"Cancelled orders excluded: {cancelled_removed:,}; "
        f"REFUNDED rows aggregated & joined: {len(refunds):,} rows -> "
        f"{len(refund_agg):,} orders (total refund_gmv: INR {total_refund_joined:,.2f})"
    )

    # 8. Add derived columns
    delivered["hour"] = delivered["created_at"].dt.hour.astype("int8")
    delivered["order_date"] = delivered["created_at"].dt.date
    delivered["is_night"] = delivered["hour"].between(0, 3)
    delivered["since_launch"] = delivered["created_at"] >= LAUNCH_TIMESTAMP_IST
    delivered["week_num"] = (
        ((delivered["created_at"].dt.normalize() - DATASET_START_DATE).dt.days // 7) + 1
    ).astype("int16")

    assert delivered["delivered_minutes"].notna().all(), (
        "Null delivered_minutes found in DELIVERED orders"
    )
    assert delivered["promised_minutes"].notna().all(), (
        "Null promised_minutes found in DELIVERED orders"
    )
    delivered["on_time"] = (
        delivered["delivered_minutes"] <= delivered["promised_minutes"]
    )

    # Final integrity assertions
    assert delivered["order_id"].is_unique, "Cleaned orders contain duplicate order_id"
    assert (~delivered["is_test"]).all(), "Cleaned orders contain test rows"
    assert (delivered["status"] == "DELIVERED").all(), (
        "Cleaned orders contain non-DELIVERED rows"
    )
    assert (delivered["gmv"] >= 0).all(), "Cleaned orders contain negative gmv"
    assert (delivered["refund_gmv"] >= 0).all(), (
        "Cleaned orders contain negative refund_gmv"
    )

    # 9. Save to data/clean_orders.parquet
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    delivered = delivered.reset_index(drop=True)
    delivered.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved cleaned delivered orders to: {OUTPUT_PATH}")
    print(f"Final shape: {len(delivered):,} rows x {delivered.shape[1]} cols\n")

    # Verify before/after summary table
    clean_min_ts = delivered["created_at"].min()
    clean_max_ts = delivered["created_at"].max()
    clean_rows = len(delivered)
    quality_rows = [
        ("Row count", f"{raw_row_count:,}", f"{clean_rows:,}"),
        ("Unique order_id", f"{raw_unique_ids:,}", f"{delivered['order_id'].nunique():,}"),
        ("Duplicate order_id rows", f"{raw_dup_count:,}", "0"),
        ("Unique city spellings", f"{raw_unique_cities}", f"{delivered['city'].nunique()}"),
        ("UTC timestamps (legacy_pos)", f"{utc_converted_count:,}", "0 (all naive IST)"),
        ("Test orders (is_test=True)", f"{raw_test_count:,}", "0"),
        ("CANCELLED rows", f"{raw_cancelled_count:,}", "0"),
        ("REFUNDED rows (separate)", f"{raw_refunded_count:,}", "0 (joined as refund_gmv)"),
        ("Orders with refund_gmv > 0", "N/A", f"{int((delivered['refund_gmv'] > 0).sum()):,}"),
        ("Negative gmv rows", f"{raw_neg_gmv_count:,}", f"{int((delivered['gmv'] < 0).sum()):,}"),
        ("Null delivered_minutes", f"{raw_null_delivered_mins:,}", f"{int(delivered['delivered_minutes'].isna().sum()):,}"),
        ("Delivered GMV (INR)", f"{raw_gross_gmv_delivered:,.2f}", f"{delivered['gmv'].sum():,.2f}"),
        ("Total refund_gmv (INR)", f"{raw_refund_gmv:,.2f}", f"{total_refund_joined:,.2f}"),
        ("IST date range", "Mixed UTC/IST", f"{clean_min_ts:%Y-%m-%d} to {clean_max_ts:%Y-%m-%d}"),
        ("Night orders (00:00-03:59)", "N/A", f"{int(delivered['is_night'].sum()):,}"),
        ("Orders since launch", "N/A", f"{int(delivered['since_launch'].sum()):,}"),
    ]
    print_quality_table(quality_rows)


if __name__ == "__main__":
    main()
