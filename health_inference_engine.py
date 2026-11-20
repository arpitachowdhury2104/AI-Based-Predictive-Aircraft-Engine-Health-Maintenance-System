"""
health_inference_engine.py
------------------------------------------------------------------------------
Implements Step 7 of PROCEDURE.docx: maps incoming FlightGear variables onto
the N-CMAPSS parameter set, feeds them through the saved scaler and models,
and calculates a structural health percentage + rule-based alerts.

Usage:
    from health_inference_engine import HealthInferenceEngine

    engine = HealthInferenceEngine(model_dir="/path/to/saved_models",
                                    model_choice="lstm")

    # Call once per incoming FlightGear packet:
    result = engine.update({
        "altitude": 27000.0, "mach": 0.70, "throttle": 82.0,
        "temp_inlet": 255.4, "fuel_flow": 1900.0, "n1": 91.2,
        "n2": 96.4, "egt": 690.0,
    })
    # result is None until `window_size` readings have accumulated, then:
    # {'rul_cycles': 41.2, 'health_score_pct': 63.5, 'reconstruction_mse': 0.00031,
    #  'anomaly_threshold': 0.00014, 'is_anomaly': True, 'alert': '⚠️ FAULT DETECTED'}
"""

import json
from collections import deque

import joblib
import numpy as np
from xgboost import XGBRegressor
from tensorflow.keras.models import load_model


class HealthInferenceEngine:
    def __init__(self, model_dir: str, model_choice: str = "lstm"):
        """
        model_dir: path to the folder containing scaler.joblib, rf_rul_model.joblib,
                   xgb_rul_model.json, lstm_rul_model.keras, autoencoder_model.keras,
                   config.json (must include 'feature_means' — see the Colab
                   snippet that appends this to config.json after training).
        model_choice: 'lstm' (recommended — lowest RMSE/C-MAPSS score in your
                   evaluation), 'rf', or 'xgb'.
        """
        self.model_dir = model_dir
        self.model_choice = model_choice.lower()
        if self.model_choice not in ("lstm", "rf", "xgb"):
            raise ValueError("model_choice must be 'lstm', 'rf', or 'xgb'")

        with open(f"{model_dir}/config.json") as f:
            self.config = json.load(f)

        self.feature_cols = self.config["feature_cols"]
        self.window_size = self.config["window_size"]
        self.rul_cap = self.config["rul_cap"]
        # The original threshold (anomaly_threshold_p95) was calibrated with
        # all 18 sensors real. Live inference only has 8 real + 10 frozen
        # averages, which shifts the baseline reconstruction error upward, so
        # a threshold calibrated on that SAME partial setup is used instead.
        if "live_anomaly_threshold" in self.config:
            self.anomaly_threshold = self.config["live_anomaly_threshold"]
            self.threshold_source = "live-calibrated (8 real + 10 frozen sensors)"
        else:
            self.anomaly_threshold = self.config["anomaly_threshold_p95"]
            self.threshold_source = "ORIGINAL 18-sensor threshold (not calibrated for live use)"
            print("WARNING: config.json has no 'live_anomaly_threshold'. Falling "
                  "back to the original threshold; expect fault flags and "
                  "Health% to be unreliable in live mode.")
        self.feature_means = self.config.get("feature_means", {})

        # ---- RMSE for the active model, used to set recommendation thresholds
        # relative to the model's own VALIDATED prediction error (see
        # _generate_recommendation's docstring for the rationale/citation),
        # rather than an arbitrary fraction of the RUL cap.
        model_name_map = {"lstm": "LSTM", "rf": "Random Forest", "xgb": "XGBoost"}
        target_name = model_name_map[self.model_choice]
        self.model_rmse = None
        for entry in self.config.get("model_scores", []):
            if entry.get("model") == target_name:
                self.model_rmse = float(entry["rmse"])
                break
        if self.model_rmse is None:
            # Fallback if config.json wasn't saved with model_scores for some
            # reason -- a conservative guess, but recommend re-saving config.
            self.model_rmse = 10.0
            print(f"WARNING: no recorded RMSE found for model '{self.model_choice}' "
                  f"in config.json's model_scores -- using a fallback of "
                  f"{self.model_rmse} cycles for recommendation thresholds. "
                  f"Recommendation urgency levels may be miscalibrated.")

        if not self.feature_means:
            raise RuntimeError(
                "config.json has no 'feature_means' — run the feature-means "
                "snippet in your training Colab session and re-save config.json "
                "before using live inference."
            )

        self.scaler = joblib.load(f"{model_dir}/scaler.joblib")
        self.rf_model = joblib.load(f"{model_dir}/rf_rul_model.joblib")
        self.xgb_model = XGBRegressor()
        self.xgb_model.load_model(f"{model_dir}/xgb_rul_model.json")
        self.lstm_model = load_model(f"{model_dir}/lstm_rul_model.keras")
        self.autoencoder = load_model(f"{model_dir}/autoencoder_model.keras")

        # Rolling buffer of the last `window_size` SCALED feature rows.
        self.buffer = deque(maxlen=self.window_size)
        self.mse_history = deque(maxlen=self.window_size)
        # Which of the 18 model features FlightGear genuinely supplies live.
        # Keys are N-CMAPSS column names (must match entries in feature_cols);
        # values are the keys expected in the `fg_data` dict passed to update().
        self.live_feature_map = {
            "alt": "altitude",
            "Mach": "mach",
            "TRA": "throttle",
            "T2": "temp_inlet",
            "Wf": "fuel_flow",
            "Nf": "n1",
            "Nc": "n2",
            "T50": "egt",
        }

        missing_from_model = [c for c in self.live_feature_map if c not in self.feature_cols]
        if missing_from_model:
            raise RuntimeError(
                f"live_feature_map references columns not in config's feature_cols: "
                f"{missing_from_model}. Check your N-CMAPSS variable names match."
            )

        n_live = len(self.live_feature_map)
        n_total = len(self.feature_cols)
        print(f"HealthInferenceEngine ready. model={self.model_choice}, "
              f"{n_live}/{n_total} features are live from FlightGear, "
              f"{n_total - n_live} filled from training-set means.")
        print(f"Anomaly threshold in use: {self.anomaly_threshold:.6f} "
              f"[{self.threshold_source}]")
        print(f"Recommendation thresholds based on {target_name} RMSE = "
              f"{self.model_rmse:.2f} cycles (CRITICAL <= {2*self.model_rmse:.1f}, "
              f"HIGH <= {4*self.model_rmse:.1f}, MEDIUM <= {8*self.model_rmse:.1f}).")

    def build_feature_row(self, fg_data: dict) -> np.ndarray:
        """Assemble one full 18-column row (unscaled) in feature_cols order."""
        row = []
        for col in self.feature_cols:
            if col in self.live_feature_map:
                key = self.live_feature_map[col]
                if key not in fg_data:
                    raise KeyError(f"fg_data is missing expected key '{key}' for column '{col}'")
                row.append(fg_data[key])
            else:
                row.append(self.feature_means.get(col, 0.0))
        return np.array(row, dtype=np.float32)

    def update(self, fg_data: dict):
        """
        Call once per incoming FlightGear reading. Returns None until the
        rolling window has `window_size` samples, then returns a result dict
        on every call after that.
        """
        raw_row = self.build_feature_row(fg_data)
        scaled_row = self.scaler.transform(raw_row.reshape(1, -1)).astype(np.float32)[0]
        self.buffer.append(scaled_row)

        if len(self.buffer) < self.window_size:
            return None

        window = np.array(self.buffer)  # (window_size, n_features)

        # ---- RUL prediction ----
        if self.model_choice == "lstm":
            rul_pred = float(self.lstm_model.predict(window[np.newaxis, ...], verbose=0)[0, 0])
        else:
            stats = np.concatenate([window.mean(0), window.std(0), window.min(0), window.max(0)])
            model = self.rf_model if self.model_choice == "rf" else self.xgb_model
            rul_pred = float(model.predict(stats.reshape(1, -1))[0])

        rul_pred = float(np.clip(rul_pred, 0.0, self.rul_cap))

        # ---- Fault detection (autoencoder reconstruction error on the latest row) ----
        current = scaled_row.reshape(1, -1)
        recon = self.autoencoder.predict(current, verbose=0)
        recon_mse_raw = float(np.mean((current - recon) ** 2))
        self.mse_history.append(recon_mse_raw)
        recon_mse = float(np.median(self.mse_history))
        is_anomaly = recon_mse > self.anomaly_threshold

        # ---- Structural health score (0-100%) ----
        # Combines "how much life is left" with "how unusual do current
        # sensors look" — a rule-based blend, not a learned quantity.
        # RUL-based score, scaled down by how far the sensor error exceeds
        # the normal range. Penalty is 0 while reconstruction error is at or
        # below the threshold, and rises linearly to 100 when it reaches
        # twice the threshold.
        rul_component = 100.0 * (rul_pred / self.rul_cap)
        excess = (recon_mse - self.anomaly_threshold) / self.anomaly_threshold
        anomaly_penalty = 100.0 * min(max(excess, 0.0), 1.0)
        health_score = rul_component * (1.0 - anomaly_penalty / 100.0)

        # ---- Recommendation (rule-based system) -----------------------------
        urgency, recommendation = self._generate_recommendation(rul_pred, is_anomaly)

        return {
            "rul_cycles": round(rul_pred, 1),
            "health_score_pct": round(health_score, 1),
            "reconstruction_mse": recon_mse,
            "anomaly_threshold": self.anomaly_threshold,
            "is_anomaly": bool(is_anomaly),
            "alert": "\u26a0\ufe0f FAULT DETECTED" if is_anomaly else "Nominal",
            "urgency": urgency,
            "recommendation": recommendation,
        }

    def _generate_recommendation(self, rul_cycles: float, is_anomaly: bool):
        """
        Rule-based maintenance recommendation, per the architecture's
        Health Score -> Recommendation (Rule-based system) -> Dashboard flow.
        Deliberately simple if/else logic, not a trained model -- the point
        of this stage is to translate a numeric prediction into a plain
        maintenance action a technician can act on directly.

        THRESHOLD SOURCE: rather than an arbitrary percentage of RUL_CAP,
        thresholds are set as multiples of this model's own VALIDATED RMSE
        (self.model_rmse, taken from config.json's recorded evaluation
        results -- see the training/evaluation notebook). The reasoning: a
        predicted RUL is only meaningfully actionable if it is large relative
        to how much error the model typically has. If predicted RUL is close
        to, or smaller than, the model's own RMSE, the prediction is
        statistically indistinguishable from "critically low" or "zero" --
        the model's uncertainty band swallows the estimate. This follows the
        general idea of evaluating RUL predictions against an uncertainty/
        error band rather than a fixed absolute cutoff, as discussed in:
            Saxena, A., Celaya, J., Saha, B., Saha, S., & Goebel, K. (2008).
            "Metrics for Evaluating Performance of Prognostic Techniques."
            International Conference on Prognostics and Health Management
            (PHM Society).
        """
        # Fault detection overrides everything else -- an unusual sensor
        # pattern right now is more urgent than a still-comfortable RUL
        # estimate, since RUL is a statistical average and can lag behind a
        # sudden, real anomaly.
        if is_anomaly:
            return "CRITICAL", (
                "Immediate inspection required. Sensor readings deviate "
                "significantly from healthy operating patterns, indicating "
                "a possible developing fault."
            )

        rmse = self.model_rmse

        if rul_cycles <= 2 * rmse:
            return "CRITICAL", (
                f"Immediate inspection required. Estimated remaining life "
                f"({rul_cycles:.1f} cycles) is within {2*rmse:.1f} cycles -- "
                f"twice this model's validated RMSE ({rmse:.1f}) -- meaning "
                f"the prediction is statistically indistinguishable from "
                f"critically low or zero remaining life."
            )
        elif rul_cycles <= 4 * rmse:
            return "HIGH", (
                f"Schedule maintenance within the next few flights. "
                f"Estimated remaining life: {rul_cycles:.1f} cycles "
                f"(within 4x the model's RMSE of {rmse:.1f})."
            )
        elif rul_cycles <= 8 * rmse:
            return "MEDIUM", (
                f"Plan for a routine inspection during the next scheduled "
                f"maintenance window. Estimated remaining life: "
                f"{rul_cycles:.1f} cycles (within 8x the model's RMSE of {rmse:.1f})."
            )
        else:
            return "LOW", (
                f"No action needed. Engine is operating within a healthy "
                f"range ({rul_cycles:.1f} cycles remaining estimated, well "
                f"beyond the model's typical error margin of {rmse:.1f} cycles)."
            )
