"""
fg_udp_receiver.py
------------------------------------------------------------------------------
Implements the Python side of Step 6 (FlightGear<->Python bridge). Opens a
UDP socket matching ncmapss_protocol.xml, parses each incoming comma-separated
line, converts units where FlightGear and N-CMAPSS disagree, and feeds the
result into a HealthInferenceEngine instance.

Run this AFTER launching FlightGear with the generic protocol.

Usage:
    python fg_udp_receiver.py --model-dir /path/to/saved_models --model lstm
"""

import argparse
import socket

from health_inference_engine import HealthInferenceEngine

UDP_IP = "127.0.0.1"
UDP_PORT = 5500

# Must match the chunk name order in ncmapss_protocol.xml exactly.
FIELD_ORDER = ["altitude", "mach", "throttle", "temp_inlet", "fuel_flow", "n1", "n2", "egt"]

# ---- Engine speed calibration constants ------------------------------------
# FlightGear reports N1/N2 as a PERCENT of max rated speed (0-100). N-CMAPSS's
# Nf/Nc columns are physical RPM instead. There is no universal conversion --
# it depends on the specific engine's rated max RPM. The values below are
# rough placeholders chosen to land in the same range your training data
# showed (Nf around 2000 rpm, Nc around 8700 rpm at high power settings --
# see the outlier boxplots from your EDA step). Adjust these two numbers if
# your real FlightGear aircraft's engine has different rated speeds, e.g. by
# comparing readings at a known cruise power setting against your training
# data's typical Nf/Nc values for a similar flight condition.
MAX_NF_RPM = 2000.0   # rpm at 100% N1
MAX_NC_RPM = 9000.0   # rpm at 100% N2


def apply_unit_conversions(fg_data: dict) -> dict:
    """
    Reconcile FlightGear's native units with what N-CMAPSS's training data
    used. N-CMAPSS's actual units (per the DS02 documentation):
      - T2/T50 (and all other temperatures): degrees RANKINE, not Kelvin
      - Wf (fuel flow): pounds per SECOND, not pounds per hour
      - Nf/Nc (spool speeds): physical RPM, not a 0-100 percent
    Getting any of these wrong produces inputs many orders of magnitude off
    from what the scaler/model expect, which shows up as a huge autoencoder
    reconstruction error and a meaningless RUL prediction.
    """
    # Throttle: FlightGear's /controls/engines/engine[0]/throttle is 0-1;
    # N-CMAPSS's TRA (Throttle Resolver Angle) is a 0-100 percentage.
    fg_data["throttle"] = fg_data["throttle"] * 100.0

    # EGT: FlightGear's egt-degf is Fahrenheit; N-CMAPSS's T50 is Rankine.
    # Rankine = Fahrenheit + 459.67 (no other scaling needed).
    fg_data["egt"] = fg_data["egt"] + 459.67

    # Inlet temp: FlightGear's temperature-degc is Celsius; N-CMAPSS's T2 is
    # Rankine. Rankine = Celsius * 9/5 + 491.67.
    fg_data["temp_inlet"] = (fg_data["temp_inlet"] + 273.15) * (1.0 + 0.2 * fg_data["mach"] ** 2) * 1.8

    # Fuel flow: FlightGear's fuel-flow-pph is pounds PER HOUR;
    # N-CMAPSS's Wf is pounds PER SECOND. Divide by 3600 (seconds/hour).
    fg_data["fuel_flow"] = fg_data["fuel_flow"] / 3600.0

    # Spool speeds: FlightGear's n1/n2 are 0-100 percent of rated max;
    # N-CMAPSS's Nf/Nc are physical RPM. Scale by the calibration constants
    # above. THESE ARE PLACEHOLDERS -- recalibrate for your real aircraft.
    fg_data["n1"] = fg_data["n1"] * (MAX_NF_RPM / 100.0)
    fg_data["n2"] = fg_data["n2"] * (MAX_NC_RPM / 100.0)

    return fg_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="Path to saved_models folder")
    parser.add_argument("--model", default="lstm", choices=["lstm", "rf", "xgb"])
    parser.add_argument("--ip", default=UDP_IP)
    parser.add_argument("--port", type=int, default=UDP_PORT)
    args = parser.parse_args()

    engine = HealthInferenceEngine(model_dir=args.model_dir, model_choice=args.model)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.ip, args.port))
    print(f"Listening for FlightGear UDP packets on {args.ip}:{args.port} ...")
    print(f"Expecting {len(FIELD_ORDER)} comma-separated values per packet: {FIELD_ORDER}")

    while True:
        data, _addr = sock.recvfrom(2048)
        line = data.decode("utf-8", errors="ignore").strip()
        if not line:
            continue

        # FlightGear's generic protocol sometimes emits the literal word
        # "comma" instead of an actual comma character when var_separator
        # is set to the keyword "comma" (a known quirk in some FlightGear
        # builds). Normalize both cases so parsing works either way.
        line = line.replace("comma", ",")
        parts = line.split(",")
        if len(parts) != len(FIELD_ORDER):
            print(f"Skipping malformed packet (expected {len(FIELD_ORDER)} fields, got {len(parts)}): {line!r}")
            continue

        try:
            values = [float(v) for v in parts]
        except ValueError:
            print(f"Skipping non-numeric packet: {line!r}")
            continue

        fg_data = dict(zip(FIELD_ORDER, values))
        fg_data = apply_unit_conversions(fg_data)

        result = engine.update(fg_data)
        if result is not None:
            status = result["alert"]
            print(f"RUL: {result['rul_cycles']:6.1f} cycles | "
                  f"Health: {result['health_score_pct']:5.1f}% | "
                  f"Recon MSE: {result['reconstruction_mse']:.6f} | {status}")
            print(f"    [{result['urgency']}] {result['recommendation']}")


if __name__ == "__main__":
    main()
