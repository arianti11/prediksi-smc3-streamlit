"""Train the two Random Forest models from the original Zenodo workbook.
Run: python train_models.py HRZSI_Dataset_and_Analysis.xlsx
"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

SENSORS = ["SMC1", "SMC2", "SMC3"]
SINGLE_FEATURES = [f"SMC3_lag_{lag}" for lag in range(24)]
MULTI_FEATURES = [f"{sensor}_lag_{lag}" for sensor in SENSORS for lag in range(24)]


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python train_models.py <dataset.xlsx>")
    workbook = Path(sys.argv[1])
    if not workbook.exists():
        raise FileNotFoundError(workbook)

    df = pd.read_excel(workbook, sheet_name="Object_df_raw")
    df["DATE"] = pd.to_datetime(df["DATE"], errors="raise")
    df = df.sort_values("DATE").reset_index(drop=True)

    required = ["DATE", *SENSORS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not df["DATE"].is_monotonic_increasing:
        raise ValueError("DATE must be sorted chronologically")
    if not (df["DATE"].diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("The dataset must have uninterrupted hourly observations")

    model_df = df.copy()
    model_df["Target_SMC3_24H"] = model_df["SMC3"].shift(-24)
    for sensor in SENSORS:
        for lag in range(24):
            model_df[f"{sensor}_lag_{lag}"] = model_df[sensor].shift(lag)

    model_cols = MULTI_FEATURES + ["Target_SMC3_24H"]
    model_df = model_df.dropna(subset=model_cols).copy()
    X_single = model_df[SINGLE_FEATURES]
    X_multi = model_df[MULTI_FEATURES]
    y = model_df["Target_SMC3_24H"]

    split_idx = int(len(model_df) * 0.8)
    gap = 24
    train_end = split_idx - gap
    X_train_single, X_test_single = X_single.iloc[:train_end], X_single.iloc[split_idx:]
    X_train_multi, X_test_multi = X_multi.iloc[:train_end], X_multi.iloc[split_idx:]
    y_train, y_test = y.iloc[:train_end], y.iloc[split_idx:]

    rf_single = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_multi = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_single.fit(X_train_single, y_train)
    rf_multi.fit(X_train_multi, y_train)

    pred_single = rf_single.predict(X_test_single)
    pred_multi = rf_multi.predict(X_test_multi)
    pred_baseline = X_test_single["SMC3_lag_0"].to_numpy()

    metrics = {}
    for name, pred in [
        ("Persistence Baseline", pred_baseline),
        ("Random Forest Single-depth", pred_single),
        ("Random Forest Multidepth", pred_multi),
    ]:
        metrics[name] = {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        }

    artifacts = {
        "rf_single": rf_single,
        "rf_multi": rf_multi,
        "single_features": SINGLE_FEATURES,
        "multi_features": MULTI_FEATURES,
        "metrics": metrics,
        "training_target_min": float(y_train.min()),
        "training_target_max": float(y_train.max()),
        "training_input_ranges": {
            sensor: {
                "min": float(X_train_multi[[f"{sensor}_lag_{lag}" for lag in range(24)]].to_numpy().min()),
                "max": float(X_train_multi[[f"{sensor}_lag_{lag}" for lag in range(24)]].to_numpy().max()),
            }
            for sensor in SENSORS
        },
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "split_ratio": "80:20 chronological with 24-hour gap",
        "n_estimators": 100,
        "random_state": 42,
        "sklearn_version": sklearn.__version__,
        "training_end": str(model_df["DATE"].iloc[train_end - 1]),
        "testing_start": str(model_df["DATE"].iloc[split_idx]),
    }
    out = Path(__file__).parent / "models_smc3.joblib"
    joblib.dump(artifacts, out)
    (Path(__file__).parent / "model_metadata.json").write_text(
        json.dumps({k: v for k, v in artifacts.items() if not k.startswith("rf_")}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved: {out}")
    print(f"Train rows={len(y_train)}, test rows={len(y_test)}")


if __name__ == "__main__":
    main()
