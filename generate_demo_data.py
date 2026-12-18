#!/usr/bin/env python3
"""
generate_demo_data.py
---------------------
Creates a SYNTHETIC stand-in for `indian_paint_supply_chain_dml.csv` (same 60,000-row
schema, SEED = 2026) so the pipeline and dashboard can be run end to end.

If you already have the real CSV, you do NOT need this script.

Usage:  python generate_demo_data.py [--out indian_paint_supply_chain_dml.csv] [--n 60000]
"""
import argparse

import numpy as np
import pandas as pd

SEED = 2026


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate(n: int = 60_000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    city_tier = rng.choice(["Metro", "Tier_1", "Tier_2", "Tier_3_Rural"], n, p=[0.25, 0.30, 0.25, 0.20])
    region_zone = rng.choice(["North", "South", "East", "West", "Central"], n, p=[0.24, 0.24, 0.16, 0.24, 0.12])
    product_segment = rng.choice(
        ["Interior_Emulsion", "Exterior_WeatherCoat", "Economy_Distemper_Primer", "Waterproofing_Specialty"],
        n, p=[0.35, 0.25, 0.25, 0.15])

    order_month = rng.integers(1, 13, n)
    day_of_week = rng.integers(0, 7, n)

    # Season regime follows the calendar (with some noise)
    base_season = np.select(
        [np.isin(order_month, [6, 7, 8, 9]), np.isin(order_month, [10, 11]), np.isin(order_month, [2, 3, 4, 5])],
        ["Monsoon_Slowdown", "Pre_Festive_Peak", "Peak_Construction"], default="Normal_Offpeak")
    noisy = rng.random(n) < 0.12
    season_regime = np.where(
        noisy, rng.choice(["Normal_Offpeak", "Peak_Construction", "Monsoon_Slowdown", "Pre_Festive_Peak"], n), base_season)

    tier_dist_scale = pd.Series({"Metro": 60, "Tier_1": 180, "Tier_2": 380, "Tier_3_Rural": 650})[city_tier].to_numpy()
    route_distance_km = np.clip(rng.gamma(2.2, tier_dist_scale / 2.2), 5, 2200).round().astype(int)
    seg_vol = pd.Series({"Interior_Emulsion": 380, "Exterior_WeatherCoat": 320,
                         "Economy_Distemper_Primer": 520, "Waterproofing_Specialty": 210})[product_segment].to_numpy()
    dealer_order_volume_l = np.clip(rng.lognormal(np.log(seg_vol), 0.65), 20, 5000).round().astype(int)
    depot_stock_cover_days = np.clip(rng.gamma(4.0, 2.6, n), 0.5, 45).round(1)
    dealer_credit_days = rng.choice([0, 15, 30, 45, 60, 90], n, p=[0.10, 0.20, 0.30, 0.20, 0.15, 0.05])
    competitive_intensity_idx = rng.beta(2.2, 2.2, n).round(3)

    peak = np.isin(season_regime, ["Peak_Construction", "Pre_Festive_Peak"]).astype(float)
    monsoon = (season_regime == "Monsoon_Slowdown").astype(float)
    rural = (city_tier == "Tier_3_Rural").astype(float)
    tier2 = (city_tier == "Tier_2").astype(float)
    low_stock = np.clip(8 - depot_stock_cover_days, 0, None) / 8
    interior = (product_segment == "Interior_Emulsion").astype(float)
    waterproof = (product_segment == "Waterproofing_Specialty").astype(float)
    exterior = (product_segment == "Exterior_WeatherCoat").astype(float)

    # Baseline delay (hours) without either lever
    base = (22 + 0.011 * route_distance_km + 0.0035 * dealer_order_volume_l + 7 * peak + 9 * monsoon
            + 4 * tier2 + 8 * rural + 16 * low_stock + 0.04 * dealer_credit_days
            + 3 * waterproof + 2 * exterior + 5 * competitive_intensity_idx)

    # Confounded treatment assignment (riskier orders are more likely to get the levers)
    z1 = (-1.1 + 0.0009 * route_distance_km + 0.0004 * dealer_order_volume_l + 0.7 * peak
          + 0.6 * low_stock * 3 + 0.5 * (city_tier == "Metro") + 0.6 * competitive_intensity_idx)
    z2 = (-0.9 + 0.9 * interior + 0.5 * exterior - 0.04 * depot_stock_cover_days
          + 0.0003 * dealer_order_volume_l + 0.3 * peak - 0.4 * rural)
    d1 = rng.binomial(1, np.clip(sigmoid(z1), 0.04, 0.96))
    d2 = rng.binomial(1, np.clip(sigmoid(z2), 0.04, 0.96))

    # Heterogeneous true effects (hours); negative = faster delivery
    tau1 = -(3.0 + 0.007 * route_distance_km + 3.5 * rural + 4.0 * peak + 2.0 * monsoon * 0 + 0.0006 * dealer_order_volume_l)
    tau2 = -(2.0 + 5.0 * interior + 3.0 * exterior + 0.0015 * dealer_order_volume_l - 0.25 * depot_stock_cover_days
             + 2.0 * peak) + 0.0 * waterproof
    tau2 = np.minimum(tau2, 1.5 - 0 * tau2)  # allow a few adverse cases
    interaction = 2.5 * d1 * d2

    noise = rng.normal(0, 5.5, n) * (1 + 0.15 * peak)
    y = np.clip(base + tau1 * d1 + tau2 * d2 + interaction + noise, 1.0, None).round(2)

    return pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "delivery_delay_hours": y,
        "priority_dispatch_wave": d1,
        "pre_tinted_ready_stock": d2,
        "city_tier": city_tier,
        "region_zone": region_zone,
        "product_segment": product_segment,
        "season_regime": season_regime,
        "order_month": order_month,
        "day_of_week": day_of_week,
        "dealer_order_volume_l": dealer_order_volume_l,
        "depot_stock_cover_days": depot_stock_cover_days,
        "dealer_credit_days": dealer_credit_days,
        "route_distance_km": route_distance_km,
        "competitive_intensity_idx": competitive_intensity_idx,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="indian_paint_supply_chain_dml.csv")
    ap.add_argument("--n", type=int, default=60_000)
    args = ap.parse_args()
    df = generate(args.n)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")
    print(df.describe(include="all").T[["count", "mean", "min", "max"]].head(15))
