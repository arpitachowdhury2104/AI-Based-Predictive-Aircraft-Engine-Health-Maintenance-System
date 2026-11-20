"""
replay_ncmapss_sender.py
------------------------------------------------------------------------------
Replays REAL N-CMAPSS rows (exported from Colab as replay_unit11.csv) over UDP,
converted BACK into FlightGear's native units, in the same field order as
ncmapss_protocol.xml. fg_udp_receiver.py / dashboard.py then convert them
forward again, so this tests the whole pipeline end to end with data that is
genuinely inside the training distribution.

Healthy early-life rows should show "Nominal". Late-life rows should show a
falling RUL and eventually a fault. If healthy rows are flagged, the problem
is in the conversions or the models, not in the data.

Usage:
    python replay_ncmapss_sender.py                       # first 20% of life
    python replay_ncmapss_sender.py --from-frac 0.9 --to-frac 1.0
    python replay_ncmapss_sender.py --rate 50 --csv replay_unit11.csv
"""

import argparse
import socket
import time

import pandas as pd

# Must stay in sync with fg_udp_receiver.py
from fg_udp_receiver import MAX_NF_RPM, MAX_NC_RPM

UDP_IP = "127.0.0.1"
UDP_PORT = 5500


def to_flightgear_units(row) -> str:
    mach = row["Mach"]
    throttle_raw = row["TRA"] / 100.0                       # 0-100 -> 0-1
    egt_degf = row["T50"] - 459.67                          # Rankine -> F
    # T2 is TOTAL inlet temperature (Rankine); undo the ram rise to get the
    # static air temperature FlightGear reports (must mirror the receiver).
    static_k = row["T2"] / 1.8 / (1.0 + 0.2 * mach ** 2)
    temp_inlet_c = static_k - 273.15
    fuel_flow_pph = row["Wf"] * 3600.0                      # lb/s -> lb/h
    n1_pct = row["Nf"] / (MAX_NF_RPM / 100.0)               # rpm -> %
    n2_pct = row["Nc"] / (MAX_NC_RPM / 100.0)
    return (f"{row['alt']:.4f},{mach:.5f},{throttle_raw:.4f},{temp_inlet_c:.4f},"
            f"{fuel_flow_pph:.4f},{n1_pct:.4f},{n2_pct:.4f},{egt_degf:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="replay_unit11.csv")
    p.add_argument("--from-frac", type=float, default=0.0)
    p.add_argument("--to-frac", type=float, default=0.2)
    p.add_argument("--rate", type=float, default=20.0, help="packets per second")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    max_cycle = df["cycle"].max()
    df = df[(df["cycle"] >= args.from_frac * max_cycle) &
            (df["cycle"] <= args.to_frac * max_cycle)]
    print(f"Replaying {len(df)} rows (cycles {df['cycle'].min()}-{df['cycle'].max()} "
          f"of {max_cycle}) to {UDP_IP}:{UDP_PORT} at {args.rate} pkt/s. Ctrl+C to stop.")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for _, row in df.iterrows():
            sock.sendto(to_flightgear_units(row).encode("utf-8"), (UDP_IP, UDP_PORT))
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        pass
    print("Done.")


if __name__ == "__main__":
    main()
