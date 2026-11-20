"""
fg_calibration_check.py
------------------------------------------------------------------------------
Listens to FlightGear's UDP stream for a while, converts each packet exactly
like fg_udp_receiver.py does, and compares the averages against the training
data (taken from the saved scaler). Prints how many standard deviations (z)
each sensor is from the training mean, and suggests new calibration constants.

HOW TO USE
  1. Close the dashboard (it holds port 5500; only one program can listen).
  2. Start FlightGear and fly STEADY level flight for the whole run, near the
     middle of the training range (about 22,000 ft, Mach 0.6-0.65, throttle
     around 70%). Calibrating while climbing or idling gives wrong constants.
  3. python fg_calibration_check.py --model-dir ./saved_models_8 --seconds 30

CAUTION: this maps FlightGear's engine onto N-CMAPSS's ranges so the models
get plausible inputs. It is a demo calibration, not a physical validation.
"""

import argparse
import json
import socket
import time

import joblib
import numpy as np

from fg_udp_receiver import (FIELD_ORDER, MAX_NC_RPM, MAX_NF_RPM,
                             apply_unit_conversions)

# FIELD_ORDER name -> N-CMAPSS column
TO_COL = {"altitude": "alt", "mach": "Mach", "throttle": "TRA",
          "temp_inlet": "T2", "fuel_flow": "Wf", "n1": "Nf", "n2": "Nc",
          "egt": "T50"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="./saved_models_8")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--ip", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5500)
    args = p.parse_args()

    scaler = joblib.load(f"{args.model_dir}/scaler.joblib")
    cols = json.load(open(f"{args.model_dir}/config.json"))["feature_cols"]
    mean = dict(zip(cols, scaler.mean_))
    sd = dict(zip(cols, scaler.scale_))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((args.ip, args.port))
    except OSError:
        print(f"Cannot bind {args.ip}:{args.port}. Close the dashboard / "
              f"other receiver first.")
        return
    sock.settimeout(2.0)
    print(f"Listening for {args.seconds:.0f}s on {args.ip}:{args.port} ... "
          f"keep the aircraft in steady level flight.")

    raw_rows, conv_rows = [], []
    end = time.time() + args.seconds
    while time.time() < end:
        try:
            data, _ = sock.recvfrom(2048)
        except socket.timeout:
            continue
        line = data.decode("utf-8", errors="ignore").strip().replace("comma", ",")
        parts = line.split(",")
        if len(parts) != len(FIELD_ORDER):
            continue
        try:
            vals = [float(v) for v in parts]
        except ValueError:
            continue
        raw = dict(zip(FIELD_ORDER, vals))
        raw_rows.append(dict(raw))
        conv_rows.append(apply_unit_conversions(dict(raw)))

    if not conv_rows:
        print("No packets received. Is FlightGear running with the "
              "ncmapss_protocol generic output?")
        return

    n = len(conv_rows)
    print(f"\nReceived {n} packets.\n")
    print(f"{'sensor':7s} {'FG raw':>10s} {'converted':>10s} {'train mean':>11s} "
          f"{'train sd':>9s} {'z':>6s}")
    obs = {}
    for fg_name, col in TO_COL.items():
        raw_m = float(np.mean([r[fg_name] for r in raw_rows]))
        conv_m = float(np.mean([r[fg_name] for r in conv_rows]))
        obs[col] = conv_m
        z = (conv_m - mean[col]) / sd[col]
        flag = "  <-- far out" if abs(z) > 2 else ""
        print(f"{col:7s} {raw_m:10.2f} {conv_m:10.2f} {mean[col]:11.2f} "
              f"{sd[col]:9.2f} {z:6.2f}{flag}")

    print("\nOperating conditions (alt, Mach, TRA, T2) are physical: they cannot "
          "be calibrated.\nIf they show |z| > 2, change how you fly (altitude, "
          "speed, throttle) instead.\n")

    print("Suggested constants for fg_udp_receiver.py (set these, then re-run "
          "this check to confirm z is near 0):")
    print(f"  MAX_NF_RPM      = {MAX_NF_RPM * mean['Nf'] / obs['Nf']:.1f}")
    print(f"  MAX_NC_RPM      = {MAX_NC_RPM * mean['Nc'] / obs['Nc']:.1f}")
    print(f"  FUEL_FLOW_SCALE = {mean['Wf'] / obs['Wf']:.3f}   (new constant)")
    print(f"  EGT_OFFSET_R    = {mean['T50'] - obs['T50']:.1f}   (new constant, rankine)")


if __name__ == "__main__":
    main()
