# AI-Based Predictive Aircraft Engine Health Maintenance System

Final-year team project: RUL prediction and anomaly detection on N-CMAPSS,
connected to a FlightGear simulation and a Streamlit dashboard.

## Overview
The problem is to build a machine-learning framework for predictive aircraft engine maintenance that does three things: it estimates the Remaining Useful Life of an engine from flight-condition and sensor data; it detects abnormal behaviour by learning what healthy behaviour looks like; and it connects both of these to a real-time flight simulation and a live dashboard, so that the health of the engine can be followed from input data to final display.

## Dataset
N-CMAPSS DS02-006: 6.5M+ records, 9 engine units. (source link: https://figshare.com/articles/dataset/N-CMAPSS_DS02-006_h5/20436504?file=36563133)
Models use the 8 parameters FlightGear can supply: altitude, Mach,
throttle, ambient temperature, N1, N2, fuel flow, EGT.

## Pipeline
1. Preprocessing: RUL computed and capped at 125, scaler fit on training
   data only, sequential windowing
2. RUL models: Random Forest, XGBoost, LSTM
3. Anomaly detection: autoencoder (95th-percentile threshold)
4. Real-time: FlightGear -> UDP -> Health Inference Engine -> Streamlit

<img width="375" height="414" alt="image" src="https://github.com/user-attachments/assets/e1ea22dd-2a8f-4067-9d74-5e5688496043" />


## Results
<img width="500" height="333" alt="image" src="https://github.com/user-attachments/assets/a53c636f-8ee3-40f1-bbc7-a7d53b884b59" />
<img width="563" height="375" alt="image" src="https://github.com/user-attachments/assets/d6626c77-142e-4dc4-be6f-2f2c4d61c806" />


| Model         | RMSE |
|---------------|------|
| Random Forest | 42.3 |
| XGBoost       | 28.6 |
| LSTM          | 18.4 |

<img width="563" height="375" alt="image" src="https://github.com/user-attachments/assets/0e07da81-faf8-4fa3-9b07-46b96cd44b88" />


## Dashboard
<img width="752" height="423" alt="image" src="https://github.com/user-attachments/assets/95aa6b7a-f868-4bca-a27e-e3e7a1eb527f" />

## How to Run
(Install: `pip install -r requirements.txt`, then `streamlit run dashboard.py`)

## Limitations
Simulation only, not validated on a physical engine. FlightGear supplies
only 8 parameters.

## Team
(Names and roles. Mine: data preprocessing and results documentation.)
