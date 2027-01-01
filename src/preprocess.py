"""Modular data curation and feature engineering pipeline for RainPulse.

Curates daily Open-Meteo ERA5 weather observations across 8 spatially distinct
Sri Lankan provincial districts (2010-01-01 to 2023-06-17), removes leaky
precipitation variables, derives cyclical monsoon and causal lag features, and
produces a chronological train/test split without shuffling.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW_CSV = os.path.join(REPO_DIR, "data", "raw", "SriLanka_Weather_Dataset.csv")
CURATED_CSV_PATH = os.path.join(REPO_DIR, "data", "rainpulse_srilanka_8districts_2010_2023.csv")

# Eight spatially distinct provincial districts (one per unique ERA5 grid cell)
DISTRICT_ZONES: Dict[str, str] = {
    "Colombo": "Wet Zone",
    "Ratnapura": "Wet Zone",
    "Galle": "Wet Zone",
    "Kandy": "Wet Zone",
    "Badulla": "Intermediate Zone",
    "Kurunegala": "Intermediate Zone",
    "Trincomalee": "Dry Zone",
    "Jaffna": "Dry Zone",
}

SELECTED_DISTRICTS: List[str] = sorted(DISTRICT_ZONES.keys())
DISTRICT_CODE_MAP: Dict[str, int] = {name: idx for idx, name in enumerate(SELECTED_DISTRICTS)}
ZONE_CODE_MAP: Dict[str, int] = {
    "Dry Zone": 0,
    "Intermediate Zone": 1,
    "Wet Zone": 2,
}

# Official Sri Lanka Department of Meteorology 4 monsoon seasons
MONSOON_BY_MONTH: Dict[int, Tuple[str, int]] = {
    3: ("First Inter-Monsoon", 0),
    4: ("First Inter-Monsoon", 0),
    5: ("Southwest Monsoon", 1),
    6: ("Southwest Monsoon", 1),
    7: ("Southwest Monsoon", 1),
    8: ("Southwest Monsoon", 1),
    9: ("Southwest Monsoon", 1),
    10: ("Second Inter-Monsoon", 2),
    11: ("Second Inter-Monsoon", 2),
    12: ("Northeast Monsoon", 3),
    1: ("Northeast Monsoon", 3),
    2: ("Northeast Monsoon", 3),
}

LEAKY_AND_UNUSED_COLS: List[str] = [
    "precipitation_sum",
    "precipitation_hours",
    "snowfall_sum",
    "weathercode",
    "sunrise",
    "sunset",
    "country",
]

FEATURE_COLS: List[str] = [
    # Calendar & cyclical seasonality (7)
    "month",
    "day_of_year",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "monsoon_code",
    # Spatial & topographic (5)
    "district_code",
    "zone_code",
    "latitude",
    "longitude",
    "elevation",
    # Thermal & humidity proxy (8)
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "temp_diurnal_range",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "apparent_temperature_mean",
    "apparent_temp_gap",
    # Radiative, evaporative & wind dynamics (7)
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "daylight_duration",
    "windspeed_10m_max",
    "windgusts_10m_max",
    "wind_dir_sin",
    "wind_dir_cos",
    # Strictly causal per-city temporal lags (4)
    "rain_lag1",
    "rain_roll3_mean",
    "temp_mean_lag1",
    "et0_lag1",
]

TRAIN_END_DATE = "2021-06-17"


def assign_monsoon(month: int) -> Tuple[str, int]:
    """Return official Sri Lankan monsoon season name and integer code."""
    return MONSOON_BY_MONTH[int(month)]


def build_curated_dataset(
    raw_csv_path: str = DEFAULT_RAW_CSV,
    output_csv_path: str = CURATED_CSV_PATH,
) -> pd.DataFrame:
    """Load raw Sri Lanka weather CSV, engineer features, split chronologically, and export."""
    raw_df = pd.read_csv(raw_csv_path)

    # 1. Spatial deduplication: keep 8 distinct provincial districts
    df = raw_df[raw_df["city"].isin(SELECTED_DISTRICTS)].copy()

    # 2. Parse timestamps and enforce strict chronological order per district
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(["city", "time"]).reset_index(drop=True)

    # 3. Daylight duration (hours) from sunset - sunrise before dropping timestamps
    sunrise_dt = pd.to_datetime(df["sunrise"])
    sunset_dt = pd.to_datetime(df["sunset"])
    df["daylight_duration"] = (sunset_dt - sunrise_dt).dt.total_seconds() / 3600.0

    # 4. Drop leaky and non-predictive columns
    df = df.drop(columns=LEAKY_AND_UNUSED_COLS)

    # 5. Climatic zone and official monsoon season mapping
    df["climatic_zone"] = df["city"].map(DISTRICT_ZONES)
    df["zone_code"] = df["climatic_zone"].map(ZONE_CODE_MAP).astype(int)
    df["district_code"] = df["city"].map(DISTRICT_CODE_MAP).astype(int)

    df["month"] = df["time"].dt.month.astype(int)
    df["day_of_year"] = df["time"].dt.day_of_year.astype(int)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["day_of_year"] / 365.25)

    monsoon_pairs = df["month"].map(MONSOON_BY_MONTH)
    df["monsoon_season"] = monsoon_pairs.map(lambda item: item[0])
    df["monsoon_code"] = monsoon_pairs.map(lambda item: item[1]).astype(int)

    # 6. Thermal, humidity-proxy, and vector wind features
    df["temp_diurnal_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    df["apparent_temp_gap"] = df["apparent_temperature_mean"] - df["temperature_2m_mean"]

    wind_rad = np.deg2rad(df["winddirection_10m_dominant"])
    df["wind_dir_sin"] = np.sin(wind_rad)
    df["wind_dir_cos"] = np.cos(wind_rad)

    # 7. Strictly causal per-city temporal lags (zero leakage from day t)
    city_group = df.groupby("city", sort=False)
    df["rain_lag1"] = city_group["rain_sum"].shift(1)
    df["rain_roll3_mean"] = city_group["rain_sum"].transform(
        lambda series: series.shift(1).rolling(window=3, min_periods=3).mean()
    )
    df["temp_mean_lag1"] = city_group["temperature_2m_mean"].shift(1)
    df["et0_lag1"] = city_group["et0_fao_evapotranspiration"].shift(1)

    # Drop the initial 3 rows per district where causal lag-3 is undefined
    df = df.dropna(subset=["rain_roll3_mean"]).reset_index(drop=True)

    # 8. Chronological train/test split (last 2 full years = 730 days x 8 districts)
    split_cutoff = pd.Timestamp(TRAIN_END_DATE)
    df["split"] = np.where(df["time"] <= split_cutoff, "train", "test")

    # Reorder columns cleanly: identifiers, target, raw wind direction for UI, and 31 FEATURE_COLS
    ordered_cols = [
        "time",
        "city",
        "climatic_zone",
        "monsoon_season",
        "split",
        "rain_sum",
        "winddirection_10m_dominant",
    ] + FEATURE_COLS
    df = df[ordered_cols].copy()
    df["time"] = df["time"].dt.strftime("%Y-%m-%d")

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate Sri Lanka 8-district weather dataset for RainPulse.")
    parser.add_argument("--raw-csv", default=DEFAULT_RAW_CSV, help="Path to raw SriLanka_Weather_Dataset.csv")
    parser.add_argument("--out-csv", default=CURATED_CSV_PATH, help="Output path for curated CSV")
    args = parser.parse_args()

    curated = build_curated_dataset(raw_csv_path=args.raw_csv, output_csv_path=args.out_csv)
    n_train = int((curated["split"] == "train").sum())
    n_test = int((curated["split"] == "test").sum())
    n_nulls = int(curated.isna().sum().sum())
    print(f"Curated dataset saved to: {args.out_csv}")
    print(f"Shape: {curated.shape} | Features: {len(FEATURE_COLS)} | Missing values: {n_nulls}")
    print(f"Train rows: {n_train} ({curated.loc[curated['split'] == 'train', 'time'].min()} to {curated.loc[curated['split'] == 'train', 'time'].max()})")
    print(f"Test rows:  {n_test} ({curated.loc[curated['split'] == 'test', 'time'].min()} to {curated.loc[curated['split'] == 'test', 'time'].max()})")
