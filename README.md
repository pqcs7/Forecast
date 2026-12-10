# Forecast

Forecasting SCADA with real data from an Arduino as datalogger.

The forecasting part is an LSTM (TensorFlow/Keras) that predicts the next
step of all weather variables at once and rolls forward autoregressively.

## Layout (`MainCode/`)

| File | Purpose |
| --- | --- |
| `main.py` | Train, evaluate, save the model and plot a forecast |
| `predict.py` | Forecast from a CSV with the saved model (no retraining) |
| `forecasting.py` | Windowing and forecasting helpers shared by both |
| `model_io.py` | Save/load model, scalers and metadata (`artifacts/`) |
| `scalers.py` | Wind sin/cos features, interactive scaler choice, scaling |
| `file_handler.py` | Locate/download/load/split the dataset |
| `train_model.py` | LSTM definition and training |
| `plotting.py` | Loss, validation and forecast plots (saved in `plots/`) |

## Usage

```bash
pip install -r requirements.txt
cd MainCode

# 1. Train (asks which scaler to use per parameter; --defaults skips it)
python main.py
python main.py --defaults

# 2. Forecast later without retraining
python predict.py                 # uses athens.csv
python predict.py recent.csv --steps 24
```

`predict.py` needs a CSV with the same columns as `athens.csv`; the
forecast starts right after its last row and is written to `forecast.csv`.
