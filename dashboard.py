"""
dashboard.py
------------------------------------------------------------------------------
Implements Step 8: a live Streamlit dashboard showing RUL, structural health
percentage, autoencoder reconstruction error, and fault alerts, fed by the
same FlightGear UDP bridge used by fg_udp_receiver.py.

IMPORTANT: Do NOT run fg_udp_receiver.py at the same time as this dashboard
-- they both try to listen on the same UDP port (5500), and only one program
can hold that port at a time. Run either this dashboard OR the plain console
receiver, not both.

Usage:
    streamlit run dashboard.py -- --model-dir ./saved_models --model lstm

(Note the extra "--" before the arguments -- that tells Streamlit to pass
everything after it through to this script instead of trying to parse it
itself.)
"""

import argparse
import socket
import sys
import threading
import time
from collections import deque

import streamlit as st

from health_inference_engine import HealthInferenceEngine
from fg_udp_receiver import FIELD_ORDER, apply_unit_conversions, UDP_IP, UDP_PORT

HISTORY_LEN = 60  # how many past readings to keep for the trend charts


class SharedState:
    """Holds the latest inference result plus rolling history, updated by the
    background UDP listener thread and read by the Streamlit UI thread."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest = None          # most recent result dict from the engine
        self.packet_count = 0       # total packets successfully processed
        self.last_packet_time = None
        self.rul_history = deque(maxlen=HISTORY_LEN)
        self.health_history = deque(maxlen=HISTORY_LEN)
        self.mse_history = deque(maxlen=HISTORY_LEN)
        self.error = None           # set if the listener thread crashes

    def update(self, result: dict):
        with self.lock:
            self.latest = result
            self.packet_count += 1
            self.last_packet_time = time.time()
            self.rul_history.append(result["rul_cycles"])
            self.health_history.append(result["health_score_pct"])
            self.mse_history.append(result["reconstruction_mse"])

    def snapshot(self):
        with self.lock:
            return {
                "latest": self.latest,
                "packet_count": self.packet_count,
                "last_packet_time": self.last_packet_time,
                "rul_history": list(self.rul_history),
                "health_history": list(self.health_history),
                "mse_history": list(self.mse_history),
                "error": self.error,
            }


def _listener_loop(state: SharedState, model_dir: str, model_choice: str, ip: str, port: int,
                   min_interval: float):
    """Runs in a background thread for the lifetime of the Streamlit server
    process. Mirrors fg_udp_receiver.py's main loop but writes into
    SharedState instead of printing to a console."""
    try:
        engine = HealthInferenceEngine(model_dir=model_dir, model_choice=model_choice)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((ip, port))

        last_processed = 0.0
        while True:
            data, _addr = sock.recvfrom(2048)
            # The models take ~0.2 s per reading, but FlightGear sends 10 per
            # second. Without this gate the dashboard falls minutes behind and
            # shows stale data. Packets arriving faster than min_interval are
            # dropped, so the dashboard always reflects the present.
            now = time.time()
            if now - last_processed < min_interval:
                continue
            last_processed = now
            line = data.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            line = line.replace("comma", ",")
            parts = line.split(",")
            if len(parts) != len(FIELD_ORDER):
                continue

            try:
                values = [float(v) for v in parts]
            except ValueError:
                continue

            fg_data = dict(zip(FIELD_ORDER, values))
            fg_data = apply_unit_conversions(fg_data)

            result = engine.update(fg_data)
            if result is not None:
                state.update(result)

    except Exception as exc:  # surface any startup/runtime error to the UI
        with state.lock:
            state.error = str(exc)


@st.cache_resource
def get_shared_state(model_dir: str, model_choice: str, ip: str, port: int,
                     min_interval: float) -> SharedState:
    """Cached so the background listener thread is started exactly once per
    Streamlit server process, even though the rest of the script re-runs
    constantly."""
    state = SharedState()
    thread = threading.Thread(
        target=_listener_loop,
        args=(state, model_dir, model_choice, ip, port, min_interval),
        daemon=True,
    )
    thread.start()
    return state


def parse_args():
    # Streamlit passes everything after "--" straight through to sys.argv,
    # so a normal argparse call works here.
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="./saved_models")
    parser.add_argument("--model", default="lstm", choices=["lstm", "rf", "xgb"])
    parser.add_argument("--ip", default=UDP_IP)
    parser.add_argument("--port", type=int, default=UDP_PORT)
    parser.add_argument("--interval", type=float, default=0.5,
                        help="minimum seconds between processed readings "
                             "(0.5 = 2 readings/s; the 30-reading window then "
                             "spans 15 s)")
    # Streamlit itself may inject its own args before the "--"; only parse
    # known args here and ignore the rest.
    args, _unknown = parser.parse_known_args()
    return args


def render_alert_banner(alert: str, is_anomaly: bool):
    if is_anomaly:
        st.error(f"### {alert}")
    else:
        st.success(f"### {alert}")


@st.fragment(run_every=1)
def render_live_metrics(state: SharedState):
    """Re-runs on its own every 1 second, independent of the rest of the
    page, so the numbers update live without a full page reload."""
    snap = state.snapshot()

    if snap["error"]:
        st.error(f"Background listener crashed: {snap['error']}")
        st.info("Check that --model-dir points to a valid saved_models folder "
                "and that no other program (e.g. fg_udp_receiver.py) is "
                "already using this UDP port.")
        return

    if snap["latest"] is None:
        st.info("Waiting for the first 30 readings to arrive before predictions "
                "can start (the model needs a full window of history)...")
        st.caption(f"Packets received so far: {snap['packet_count']}")
        return

    latest = snap["latest"]

    render_alert_banner(latest["alert"], latest["is_anomaly"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Remaining Useful Life", f"{latest['rul_cycles']:.1f} cycles")
    col2.metric("Structural Health", f"{latest['health_score_pct']:.1f}%")
    col3.metric("Reconstruction MSE", f"{latest['reconstruction_mse']:.6f}",
                help=f"Anomaly threshold: {latest['anomaly_threshold']:.6f}")

    st.subheader("Recommendation")
    urgency = latest["urgency"]
    recommendation = latest["recommendation"]
    if urgency == "CRITICAL":
        st.error(f"**{urgency}** — {recommendation}")
    elif urgency == "HIGH":
        st.warning(f"**{urgency}** — {recommendation}")
    elif urgency == "MEDIUM":
        st.info(f"**{urgency}** — {recommendation}")
    else:
        st.success(f"**{urgency}** — {recommendation}")

    st.caption(f"Packets processed: {snap['packet_count']}")

    st.subheader("Trends (last 60 readings)")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.caption("Remaining Useful Life (cycles)")
        st.line_chart(snap["rul_history"], height=200)
    with chart_col2:
        st.caption("Structural Health (%)")
        st.line_chart(snap["health_history"], height=200)

    st.caption("Autoencoder Reconstruction MSE (anomaly signal)")
    st.line_chart(snap["mse_history"], height=200)


def main():
    args = parse_args()

    st.set_page_config(
        page_title="Aircraft Engine Health Dashboard",
        page_icon="\u2708\ufe0f",
        layout="wide",
    )

    st.title("\u2708\ufe0f Aircraft Engine Health Dashboard")
    st.caption(
        f"Model: {args.model.upper()} | Listening on {args.ip}:{args.port} | "
        f"Model directory: {args.model_dir}"
    )

    state = get_shared_state(args.model_dir, args.model, args.ip, args.port,
                             args.interval)

    render_live_metrics(state)


if __name__ == "__main__":
    main()
