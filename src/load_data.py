"""
load_data.py
============
Data ingestion for EPA Air Quality + Health Risk data.
Houston Metropolitan Area — Harris County and surrounding counties.

SOURCES:
  1. EPA AQS API (real air quality data)
  2. Synthetic fallback (same schema — no schema drift)

USAGE:
  python src/load_data.py
"""

import sys
import json
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from schema import (CANONICAL_COLS, AQI_CATEGORIES, EPA_MAP,
                    HOUSTON_INDUSTRIAL_ZIPS, HOUSTON_COUNTIES)

RAW_DIR  = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# EPA AQS API endpoint
EPA_BASE_URL = "https://aqs.epa.gov/data/api"

# Houston area ZIP codes
HOUSTON_ZIPS = [
    "77001","77002","77003","77004","77005",
    "77006","77007","77008","77009","77010",
    "77011","77012","77013","77014","77015",
    "77016","77017","77018","77019","77020",
    "77021","77022","77023","77024","77025",
    "77026","77027","77028","77029","77030",
    "77031","77032","77033","77034","77035",
    "77036","77037","77038","77039","77040",
    "77041","77042","77043","77044","77045",
    "77046","77047","77048","77049","77050",
    "77051","77052","77053","77054","77055",
    "77056","77057","77058","77059","77060",
    "77061","77062","77063","77064","77065",
    "77066","77067","77068","77069","77070",
    "77071","77072","77073","77074","77075",
    "77076","77077","77078","77079","77080",
    "77081","77082","77083","77084","77085",
    "77086","77087","77088","77089","77090",
    "77091","77092","77093","77094","77095",
    "77096","77097","77098","77099",
    "77401","77406","77407","77429","77433",
    "77447","77449","77450","77477","77478",
    "77479","77484","77489","77494","77498",
    "77502","77503","77504","77505","77506",
    "77507","77520","77521","77522","77530",
    "77532","77536","77546","77547","77571",
    "77572","77573","77574","77578","77581",
    "77583","77584","77586","77587","77588",
    "77590","77591","77598",
]


def get_aqi_category(aqi_value):
    """Map numeric AQI to EPA category string."""
    for (low, high), category in AQI_CATEGORIES.items():
        if low <= aqi_value <= high:
            return category
    return "Hazardous"


def normalize_columns(df, source="real"):
    """Map raw column names to canonical schema."""
    if source == "real":
        rename_map = {col: EPA_MAP[col]
                      for col in df.columns if col in EPA_MAP}
        df = df.rename(columns=rename_map)

    # Enforce dtypes
    for col, dtype in CANONICAL_COLS.items():
        if col not in df.columns:
            continue
        try:
            if dtype == "datetime64[ns]":
                df[col] = pd.to_datetime(df[col], errors="coerce")
            elif dtype == "string":
                df[col] = df[col].astype("string")
            elif dtype == "bool":
                df[col] = df[col].astype(bool)
            else:
                df[col] = df[col].astype(dtype)
        except Exception:
            pass
    return df


def download_epa_data():
    """Try to download real EPA AQI data for Houston area."""
    print("  Trying EPA AQS API...")
    try:
        url = (f"{EPA_BASE_URL}/dailyData/byCounty"
               f"?email=test@test.com&key=test"
               f"&param=88101,44201,42101,42401,42602"
               f"&bdate=20190101&edate=20231231"
               f"&state=48&county=201")
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            data = r.json()
            if data.get("Data"):
                df = pd.DataFrame(data["Data"])
                print(f"  EPA data downloaded: {len(df):,} rows")
                return normalize_columns(df, source="real")
    except Exception as e:
        print(f"  EPA API unavailable: {e}")
    return None


def generate_synthetic_data(n_zips=80, years=None):
    """
    Generate realistic synthetic air quality + health data.
    Schema identical to canonical — no drift possible.
    """
    if years is None:
        years = [2019, 2020, 2021, 2022, 2023]

    rng = np.random.default_rng(42)

    zips_sample = rng.choice(HOUSTON_ZIPS, size=n_zips, replace=False).tolist()

    # ZIP code base characteristics
    zip_profiles = {}
    for z in zips_sample:
        is_industrial = z in HOUSTON_INDUSTRIAL_ZIPS
        zip_profiles[z] = {
            "is_industrial":   is_industrial,
            "base_aqi":        rng.uniform(55, 120) if is_industrial else rng.uniform(30, 80),
            "base_pm25":       rng.uniform(12, 35)  if is_industrial else rng.uniform(5, 20),
            "lat":             rng.uniform(29.5, 30.2),
            "lon":             rng.uniform(-95.8, -95.0),
            "population":      int(rng.integers(8000, 45000)),
            "age_65_pct":      rng.uniform(8, 22),
        }

    records = []
    pollutants = ["PM2.5", "Ozone", "PM10", "CO", "NO2", "SO2"]
    seasons    = {"Winter":[12,1,2],"Spring":[3,4,5],"Summer":[6,7,8],"Fall":[9,10,11]}

    for year in years:
        for month in range(1, 13):
            # Seasonal AQI modifier
            season = next(s for s, months in seasons.items() if month in months)
            seasonal_mod = 1.3 if season == "Summer" else 0.9 if season == "Winter" else 1.0

            for zip_code, profile in zip_profiles.items():
                # Daily variation
                aqi   = float(profile["base_aqi"] * seasonal_mod * rng.uniform(0.7, 1.4))
                pm25  = float(profile["base_pm25"] * seasonal_mod * rng.uniform(0.6, 1.5))
                pm10  = float(pm25 * rng.uniform(1.5, 2.5))
                ozone = float(rng.uniform(20, 80) * seasonal_mod)
                co    = float(rng.uniform(0.1, 1.2))
                no2   = float(rng.uniform(5, 45))
                so2   = float(rng.uniform(1, 25) * (1.5 if profile["is_industrial"] else 1.0))

                aqi = min(aqi, 400)
                aqi_cat = get_aqi_category(aqi)

                # Health outcomes (correlated with AQI)
                aqi_factor = aqi / 100
                pop_factor = profile["population"] / 10000
                resp_cases = int(rng.poisson(max(1, 8  * aqi_factor * pop_factor)))
                asthma_er  = int(rng.poisson(max(1, 3  * aqi_factor * pop_factor)))
                copd       = int(rng.poisson(max(1, 2  * aqi_factor * pop_factor)))
                cardio     = int(rng.poisson(max(1, 4  * aqi_factor * pop_factor)))

                records.append({
                    "zip_code":          zip_code,
                    "county":            "Harris",
                    "city":              "Houston",
                    "latitude":          profile["lat"],
                    "longitude":         profile["lon"],
                    "date":              pd.Timestamp(year=year, month=month, day=15),
                    "year":              year,
                    "month":             month,
                    "season":            season,
                    "aqi":               round(aqi, 1),
                    "pm25":              round(pm25, 2),
                    "pm10":              round(pm10, 2),
                    "ozone":             round(ozone, 2),
                    "co":                round(co, 3),
                    "no2":               round(no2, 2),
                    "so2":               round(so2, 2),
                    "main_pollutant":    rng.choice(pollutants),
                    "aqi_category":      aqi_cat,
                    "respiratory_cases": resp_cases,
                    "asthma_er_visits":  asthma_er,
                    "copd_cases":        copd,
                    "cardiovascular":    cardio,
                    "total_population":  profile["population"],
                    "age_65_plus_pct":   round(profile["age_65_pct"], 1),
                    "industrial_zone":   profile["is_industrial"],
                })

    df = pd.DataFrame(records)
    return normalize_columns(df, source="synthetic")


def main():
    print("=" * 58)
    print("  Air Quality Data Loader — Houston MSA")
    print("=" * 58)

    df = download_epa_data()

    if df is None:
        print("\n  Using synthetic dataset (same schema as EPA real data)")
        df = generate_synthetic_data(n_zips=80)
        source = "SYNTHETIC"
    else:
        source = "REAL EPA"

    out = PROC_DIR / "air_quality_houston.csv"
    df.to_csv(out, index=False)

    print(f"\n  [{source}]")
    print(f"  {len(df):,} records saved")
    print(f"  ZIP codes: {df['zip_code'].nunique()}")
    print(f"  Years: {sorted(df['year'].dropna().unique().tolist())}")
    print(f"  Columns: {list(df.columns)}\n")
    return df


if __name__ == "__main__":
    main()
