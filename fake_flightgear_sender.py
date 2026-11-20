"""
fake_flightgear_sender.py
------------------------------------------------------------------------------
Pretends to BE FlightGear, for testing purposes only. Sends fake but
realistic-looking sensor readings over UDP in the exact same format
ncmapss_protocol.xml would produce. Use this to test fg_udp_receiver.py and
health_inference_engine.py BEFORE you have FlightGear installed and
configured.

Usage:
    python fake_flightgear_sender.py
    (then, in another terminal, run fg_udp_receiver.py as normal)
"""

"""
fake_flightgear_sender.py
------------------------------------------------------------------------------
Pretends to BE FlightGear, for testing purposes only. Sends a SIMULATED,
PHYSICALLY-CORRELATED flight profile (climb -> cruise -> descent, repeating)
over UDP in the exact same format ncmapss_protocol.xml would produce.

This version replaces the earlier one, which varied every field with fully
independent random noise -- that produced combinations that never occur in a
real flight (e.g. cruise altitude with idle throttle), which always looked
"anomalous" to the autoencoder regardless of the actual threshold. Here,
every value is DERIVED from a single underlying "throttle fraction" and
"altitude" curve, the same way real engine sensors move together, so the
autoencoder should see something much closer to a genuine healthy pattern
during the cruise segment.

Usage:
    python fake_flightgear_sender.py
    (then, in another terminal, run fg_udp_receiver.py or the dashboard)
"""

import math
import random
import socket
import time

UDP_IP = "127.0.0.1"
UDP_PORT = 5500

# Same order as FIELD_ORDER in fg_udp_receiver.py / ncmapss_protocol.xml:
# altitude, mach, throttle, temp_inlet, fuel_flow, n1, n2, egt

# ---- Flight profile timing (seconds) ----------------------------------------
TAXI_END = 30          # 0-30s: taxi/idle on the ground
CLIMB_END = 210        # 30-210s: climb to cruise altitude
CRUISE_END = 600       # 210-600s: steady cruise
DESCENT_END = 780      # 600-780s: descent
CYCLE_LENGTH = 810      # then repeats

CRUISE_ALT_FT = 35000.0
NOISE_SCALE = 0.01     # small, proportional noise -- realistic sensor jitter,
                       # not independent per-field randomness


def _smoothstep(x: float) -> float:
    """Smooth 0->1 ramp (no sharp corners), x in [0, 1]."""
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def flight_phase(t: float):
    """
    Returns (throttle_frac, altitude_ft, mach) for time t within one cycle,
    all derived from the same underlying flight-phase progress so they move
    together the way a real aircraft's do.
    """
    t = t % CYCLE_LENGTH

    if t < TAXI_END:
        # Ground idle: low throttle, no altitude, no forward speed to speak of.
        throttle_frac = 0.20
        altitude_ft = 0.0
        mach = 0.05

    elif t < CLIMB_END:
        # Climb: throttle high, altitude and mach both ramping up together.
        progress = _smoothstep((t - TAXI_END) / (CLIMB_END - TAXI_END))
        throttle_frac = 0.85 + 0.10 * progress
        altitude_ft = CRUISE_ALT_FT * progress
        mach = 0.30 + 0.48 * progress

    elif t < CRUISE_END:
        # Cruise: steady state, everything holds near-constant.
        throttle_frac = 0.78
        altitude_ft = CRUISE_ALT_FT
        mach = 0.78

    elif t < DESCENT_END:
        # Descent: throttle drops first, then altitude and mach follow down.
        progress = _smoothstep((t - CRUISE_END) / (DESCENT_END - CRUISE_END))
        throttle_frac = 0.78 - 0.55 * progress
        altitude_ft = CRUISE_ALT_FT * (1 - progress)
        mach = 0.78 - 0.55 * progress

    else:
        # Back to ground idle before the cycle repeats.
        throttle_frac = 0.20
        altitude_ft = 0.0
        mach = 0.05

    return throttle_frac, altitude_ft, mach


def fake_reading(t: float) -> str:
    """
    Generate one physically-correlated reading: every sensor is derived from
    the same (throttle_frac, altitude_ft, mach) triple for this instant,
    plus small proportional noise -- mirroring how a real engine's sensors
    move together rather than independently.
    """
    throttle_frac, altitude_ft, mach = flight_phase(t)

    def jitter(value, scale=NOISE_SCALE):
        return value * (1.0 + random.uniform(-scale, scale))

    # Standard-atmosphere-style temperature drop with altitude (rough
    # troposphere approximation: ~1.98 degC per 1000 ft, capped at the
    # tropopause), converted to the temp_inlet field's expected degC.
    temp_inlet_c = 15.0 - 1.98 * min(altitude_ft, 36000) / 1000.0
    temp_inlet_c = jitter(temp_inlet_c, scale=0.02)

    # Everything below is a simple, smooth function of throttle_frac, so a
    # high-throttle climb and a low-throttle descent never accidentally look
    # like the same engine state (which was the core issue with independent
    # per-field random noise).
    fuel_flow_pph = jitter(800.0 + throttle_frac * 2200.0)
    n1_pct = jitter(20.0 + throttle_frac * 75.0)
    n2_pct = jitter(25.0 + throttle_frac * 72.0)
    egt_degf = jitter(380.0 + throttle_frac * 470.0)
    throttle_raw = jitter(throttle_frac, scale=0.02)  # FlightGear-native 0-1 range
    altitude = jitter(max(altitude_ft, 0.0), scale=0.005) if altitude_ft > 0 else 0.0
    mach_val = jitter(mach, scale=0.01) if mach > 0.01 else mach

    return (f"{altitude:.4f},{mach_val:.5f},{throttle_raw:.4f},{temp_inlet_c:.4f},"
            f"{fuel_flow_pph:.4f},{n1_pct:.4f},{n2_pct:.4f},{egt_degf:.4f}")


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"Sending simulated flight-profile packets to {UDP_IP}:{UDP_PORT} ...")
    print(f"Cycle: 0-{TAXI_END}s taxi, {TAXI_END}-{CLIMB_END}s climb, "
          f"{CLIMB_END}-{CRUISE_END}s cruise, {CRUISE_END}-{DESCENT_END}s descent, "
          f"then repeats ({CYCLE_LENGTH}s total).")
    print("Press Ctrl+C to stop.")

    t = 0.0
    try:
        while True:
            line = fake_reading(t)
            sock.sendto(line.encode("utf-8"), (UDP_IP, UDP_PORT))
            phase_t = t % CYCLE_LENGTH
            phase = ("TAXI" if phase_t < TAXI_END else
                     "CLIMB" if phase_t < CLIMB_END else
                     "CRUISE" if phase_t < CRUISE_END else
                     "DESCENT" if phase_t < DESCENT_END else "TAXI")
            print(f"[{phase:7s}] Sent: {line}")
            t += 0.1
            time.sleep(0.1)  # 10 packets/sec, matching the real protocol rate
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
