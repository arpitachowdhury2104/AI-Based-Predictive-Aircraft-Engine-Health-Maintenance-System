"""
diagnose_engine.py
------------------------------------------------------------------------------
Feeds real N-CMAPSS rows (replay_unit11.csv) directly into HealthInferenceEngine
-- no UDP, no dashboard -- through TWO paths:

  A) RAW:        the N-CMAPSS values exactly as in the CSV (no conversions).
  B) ROUND-TRIP: CSV -> FlightGear units (replay sender) -> fg_udp_receiver's
                 apply_unit_conversions -> engine. Should reproduce path A.

Reading the result:
  * A bad, B bad     -> problem is in the saved models / scaler / threshold.
  * A good, B bad    -> problem is in the unit conversions (receiver/sender).
  * A good, B good   -> pipeline is fine; the live stream was the issue.

Usage (same Python as the dashboard):
    python diagnose_engine.py --model-dir ./saved_models_8
"""

import argparse

import numpy as np
import pandas as pd

from fg_udp_receiver import FIELD_ORDER, apply_unit_conversions
from health_inference_engine import HealthInferenceEngine
from replay_ncmapss_sender import to_flightgear_units

KEYMAP = {"alt": "altitude", "Mach": "mach", "TRA": "throttle", "T2": "temp_inlet",
          "Wf": "fuel_flow", "Nf": "n1", "Nc": "n2", "T50": "egt"}
N_ROWS = 300


def raw_path(row):
    return {KEYMAP[c]: float(row[c]) for c in KEYMAP}


def roundtrip_path(row):
    parts = [float(v) for v in to_flightgear_units(row).split(",")]
    return apply_unit_conversions(dict(zip(FIELD_ORDER, parts)))


def run(engine, df, to_fg_data):
    engine.buffer.clear()
    mse, rul = [], []
    for _, row in df.iterrows():
        res = engine.update(to_fg_data(row))
        if res is not None:
            mse.append(res["reconstruction_mse"])
            rul.append(res["rul_cycles"])
    mse, rul = np.array(mse), np.array(rul)
    flagged = float(np.mean(mse > engine.anomaly_threshold)) * 100
    return (f"median MSE {np.median(mse):.5f} | flagged {flagged:5.1f}% | "
            f"median RUL {np.median(rul):6.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="./saved_models_8")
    p.add_argument("--model", default="lstm", choices=["lstm", "rf", "xgb"])
    p.add_argument("--csv", default="replay_unit11.csv")
    args = p.parse_args()

    engine = HealthInferenceEngine(args.model_dir, args.model)
    df = pd.read_csv(args.csv)
    mc = df["cycle"].max()
    segments = {
        "HEALTHY (first 20% of life)": df[df["cycle"] <= 0.2 * mc].head(N_ROWS),
        "LATE (last 10% of life)": df[df["cycle"] >= 0.9 * mc].head(N_ROWS),
    }

    print(f"\nAnomaly threshold in use: {engine.anomaly_threshold:.5f}\n")
    for name, seg in segments.items():
        print(name)
        print("  A raw       :", run(engine, seg, raw_path))
        print("  B round-trip:", run(engine, seg, roundtrip_path))

    # Per-feature z-scores for one healthy row, both paths, to spot a bad column.
    row = segments["HEALTHY (first 20% of life)"].iloc[len(segments["HEALTHY (first 20% of life)"]) // 2]
    print("\nOne healthy row, scaled value (z-score) per feature:")
    print(f"  {'feature':8s} {'A raw':>8s} {'B round-trip':>13s}")
    za = engine.scaler.transform(engine.build_feature_row(raw_path(row)).reshape(1, -1))[0]
    zb = engine.scaler.transform(engine.build_feature_row(roundtrip_path(row)).reshape(1, -1))[0]
    for c, a, b in zip(engine.feature_cols, za, zb):
        print(f"  {c:8s} {a:8.2f} {b:13.2f}")


if __name__ == "__main__":
    main()
