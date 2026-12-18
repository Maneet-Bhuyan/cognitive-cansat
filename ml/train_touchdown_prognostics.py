"""
Touchdown prognostics, aerodynamic descent regime classifier, and sensor-suite
ablation benchmark generator.

Trains:
  1. Quantile GradientBoostingRegressor ensemble (q10, median, q90) predicting
     Time-to-Touchdown (TTD, seconds) during descent.
  2. RandomForestClassifier categorizing descent aerodynamic regimes
     (NOMINAL_PARACHUTE, WIND_SHEAR_DRIFT, FREEFALL_BALLISTIC, PENDULUM_SWING).
  3. 4-configuration sensor-suite ablation benchmarks across all 10 flight
     scenarios (Full_Suite, No_IMU, No_Env_Sensors, GPS_Only) saved to
     ml/ablation_benchmarks.json for the Flight Analysis dashboard.
"""

import glob
import json
import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "test_cases")
MODELS_DIR = os.path.join(BASE_DIR, "ml", "saved_models")
METRICS_PATH = os.path.join(BASE_DIR, "ml", "model_metrics.json")
ABLATION_PATH = os.path.join(BASE_DIR, "ml", "ablation_benchmarks.json")

NOMINAL_DT = 0.8
GRAVITY_M_S2 = 9.80665
R_DRY_AIR = 287.058

FEATURE_COLUMNS = [
    "altitude", "alt_smooth", "vert_vel", "vert_accel",
    "temp", "pressure", "humidity", "air_density", "potential_temp",
    "ax", "ay", "az", "accel_mag",
    "gx", "gy", "gz", "gyro_mag",
    "pitch", "roll", "batteryVoltage", "drag_proxy",
]

ABLATION_FEATURE_SETS: Dict[str, List[str]] = {
    "Full_Suite": ["altitude", "temp", "pressure", "humidity", "ax", "ay", "az", "gx", "gy", "gz", "lat", "lon"],
    "No_IMU": ["altitude", "temp", "pressure", "humidity", "lat", "lon"],
    "No_Env_Sensors": ["altitude", "ax", "ay", "az", "gx", "gy", "gz", "lat", "lon"],
    "GPS_Only": ["altitude", "lat", "lon"],
}


def _infer_regime(scenario_name: str, vert_vel: np.ndarray, gyro_mag: np.ndarray) -> List[str]:
    """Assign aerodynamic descent regime labels per sample."""
    name = scenario_name.lower()
    labels: List[str] = []
    for vz, gm in zip(vert_vel, gyro_mag):
        if "delayed_chute" in name and vz < -12.0:
            labels.append("FREEFALL_BALLISTIC")
        elif "pendulum" in name or gm > 45.0:
            labels.append("PENDULUM_SWING")
        elif "wind_shear" in name:
            labels.append("WIND_SHEAR_DRIFT")
        else:
            labels.append("NOMINAL_PARACHUTE")
    return labels


def process_flight_profile(filepath: str) -> pd.DataFrame:
    """Load one mission CSV, compute kinematic/atmospheric features, and extract descent phase."""
    scenario = os.path.splitext(os.path.basename(filepath))[0]
    df = pd.read_csv(filepath).ffill().bfill()
    n = len(df)
    if n < 10:
        return pd.DataFrame()

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if ts.notna().sum() >= 2:
            t = (ts - ts.iloc[0]).dt.total_seconds().interpolate().bfill().ffill().to_numpy(dtype=float)
        else:
            t = np.arange(n, dtype=float) * NOMINAL_DT
    else:
        t = np.arange(n, dtype=float) * NOMINAL_DT

    dt = float(np.median(np.diff(t))) if n > 1 else NOMINAL_DT
    if not np.isfinite(dt) or dt <= 0:
        dt = NOMINAL_DT
        t = np.arange(n, dtype=float) * dt

    alt = pd.to_numeric(df["altitude"], errors="coerce").interpolate().bfill().ffill().to_numpy(dtype=float)
    win = min(11, (n // 2) * 2 + 1)
    if win % 2 == 0:
        win -= 1
    alt_smooth = savgol_filter(alt, max(5, win), min(3, max(5, win) - 2)) if n >= 7 else alt.copy()

    vert_vel = np.gradient(alt_smooth, dt)
    vert_accel = np.gradient(vert_vel, dt)

    temp = pd.to_numeric(df["temp"], errors="coerce").bfill().ffill().to_numpy(dtype=float)
    pressure = np.clip(pd.to_numeric(df["pressure"], errors="coerce").bfill().ffill().to_numpy(dtype=float), 10.0, 1500.0)
    humidity = pd.to_numeric(df.get("humidity", 50.0), errors="coerce").bfill().ffill().to_numpy(dtype=float)
    air_density = (pressure * 100.0) / (R_DRY_AIR * (temp + 273.15))
    potential_temp = (temp + 273.15) * (1013.25 / pressure) ** 0.286 - 273.15

    ax = pd.to_numeric(df.get("ax", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ay = pd.to_numeric(df.get("ay", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    az = pd.to_numeric(df.get("az", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)
    gx = pd.to_numeric(df.get("gx", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    gy = pd.to_numeric(df.get("gy", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    gz = pd.to_numeric(df.get("gz", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    accel_mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    gyro_mag = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    pitch = pd.to_numeric(df.get("pitch", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    roll = pd.to_numeric(df.get("roll", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    batt = pd.to_numeric(df.get("batteryVoltage", 3.9), errors="coerce").fillna(3.9).to_numpy(dtype=float)

    # Dynamic pressure / drag proxy proportional to rho * v_z^2
    drag_proxy = 0.5 * air_density * (vert_vel ** 2)

    apogee_idx = int(np.argmax(alt_smooth))
    if alt_smooth[apogee_idx] < 25.0 or apogee_idx >= n - 5:
        return pd.DataFrame()

    # Touchdown index: first post-apogee sample within 5 m of ground level
    post_alt = alt_smooth[apogee_idx:]
    ground_alt = float(np.percentile(alt_smooth[:max(5, n // 10)], 10))
    td_rel = np.where(post_alt <= ground_alt + 5.0)[0]
    td_idx = apogee_idx + int(td_rel[0]) if len(td_rel) else n - 1
    td_time = t[td_idx]

    sl = slice(apogee_idx, td_idx + 1)
    ttd = np.maximum(0.0, td_time - t[sl])

    out = pd.DataFrame({
        "scenario": scenario,
        "elapsed_s": t[sl],
        "altitude": alt[sl],
        "alt_smooth": alt_smooth[sl],
        "vert_vel": vert_vel[sl],
        "vert_accel": vert_accel[sl],
        "temp": temp[sl],
        "pressure": pressure[sl],
        "humidity": humidity[sl],
        "air_density": air_density[sl],
        "potential_temp": potential_temp[sl],
        "ax": ax[sl], "ay": ay[sl], "az": az[sl],
        "accel_mag": accel_mag[sl],
        "gx": gx[sl], "gy": gy[sl], "gz": gz[sl],
        "gyro_mag": gyro_mag[sl],
        "pitch": pitch[sl], "roll": roll[sl],
        "batteryVoltage": batt[sl],
        "drag_proxy": drag_proxy[sl],
        "ttd_seconds": ttd,
        "descent_regime": _infer_regime(scenario, vert_vel[sl], gyro_mag[sl]),
    })
    return out


def run_descent_analytics(dataset: pd.DataFrame) -> Dict[str, float]:
    """Compute summary descent aerodynamics statistics across the combined dataset."""
    if dataset.empty:
        return {}
    return {
        "samples": int(len(dataset)),
        "mean_descent_rate_mps": round(float(dataset["vert_vel"].mean()), 3),
        "max_altitude_m": round(float(dataset["alt_smooth"].max()), 2),
        "mean_air_density_kg_m3": round(float(dataset["air_density"].mean()), 4),
    }


def train_touchdown_prognostics(dataset: pd.DataFrame) -> Dict[str, object]:
    """Train quantile TTD regressors and descent regime classifier, and persist artifacts."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    X = dataset[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_ttd = dataset["ttd_seconds"].to_numpy(dtype=float)
    y_reg = dataset["descent_regime"].to_numpy()

    X_tr, X_te, y_tr, y_te, r_tr, r_te = train_test_split(
        X, y_ttd, y_reg, test_size=0.2, random_state=42, stratify=y_reg
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    model_median = GradientBoostingRegressor(
        loss="quantile", alpha=0.5, n_estimators=180, max_depth=5, learning_rate=0.06, random_state=42
    )
    model_q10 = GradientBoostingRegressor(
        loss="quantile", alpha=0.1, n_estimators=150, max_depth=4, learning_rate=0.06, random_state=42
    )
    model_q90 = GradientBoostingRegressor(
        loss="quantile", alpha=0.9, n_estimators=150, max_depth=4, learning_rate=0.06, random_state=42
    )

    model_median.fit(X_tr_s, y_tr)
    model_q10.fit(X_tr_s, y_tr)
    model_q90.fit(X_tr_s, y_tr)

    pred_med = model_median.predict(X_te_s)
    pred_q10 = model_q10.predict(X_te_s)
    pred_q90 = model_q90.predict(X_te_s)

    r2 = float(r2_score(y_te, pred_med))
    rmse = float(np.sqrt(mean_squared_error(y_te, pred_med)))
    mae = float(mean_absolute_error(y_te, pred_med))

    # Naive constant-velocity physics baseline: TTD = alt / max(|v_z|, 1.0)
    alt_idx = FEATURE_COLUMNS.index("alt_smooth")
    vel_idx = FEATURE_COLUMNS.index("vert_vel")
    naive_ttd = np.clip(X_te[:, alt_idx] / np.maximum(np.abs(X_te[:, vel_idx]), 1.0), 0.0, 600.0)
    naive_rmse = float(np.sqrt(mean_squared_error(y_te, naive_ttd)))
    err_reduction = 100.0 * (1.0 - rmse / naive_rmse) if naive_rmse > 0 else 0.0

    # 80% Prediction Interval Coverage Probability (PICP)
    lower = np.minimum(pred_q10, pred_q90)
    upper = np.maximum(pred_q10, pred_q90)
    picp = float(100.0 * np.mean((y_te >= lower) & (y_te <= upper)))

    clf_regime = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
    clf_regime.fit(X_tr_s, r_tr)
    reg_acc = float(100.0 * accuracy_score(r_te, clf_regime.predict(X_te_s)))

    metrics = {
        "algorithm": "GradientBoostingRegressor (Quantile Loss) + RandomForestClassifier",
        "dataset_descent_samples": int(len(dataset)),
        "r2_score": round(r2, 4),
        "rmse_seconds": round(rmse, 2),
        "mae_seconds": round(mae, 2),
        "naive_physics_baseline_rmse": round(naive_rmse, 2),
        "error_reduction_pct": round(err_reduction, 1),
        "uncertainty_80pct_coverage_picp": round(picp, 2),
        "regime_classification_accuracy": round(reg_acc, 2),
        "features_count": len(FEATURE_COLUMNS),
    }

    artifact = {
        "scaler": scaler,
        "model_median": model_median,
        "model_q10": model_q10,
        "model_q90": model_q90,
        "classifier_regime": clf_regime,
        "feature_names": list(FEATURE_COLUMNS),
        "regime_classes": list(clf_regime.classes_),
        "metrics": metrics,
    }
    model_path = os.path.join(MODELS_DIR, "touchdown_prognostics.joblib")
    joblib.dump(artifact, model_path)

    # Update master ml/model_metrics.json
    master: Dict[str, object] = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as fh:
            master = json.load(fh)
    master["touchdown_prognostics"] = metrics
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(master, fh, indent=2)

    print(f"[TouchdownPrognostics] Saved {model_path} | R2={metrics['r2_score']} RMSE={metrics['rmse_seconds']}s PICP={metrics['uncertainty_80pct_coverage_picp']}%")
    return metrics


def _haversine_meters(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in meters."""
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def generate_ablation_benchmarks(data_dir: str = DATA_DIR, output_path: str = ABLATION_PATH) -> Dict[str, object]:
    """Run 4-sensor-suite touchdown localization ablation across all 10 scenarios."""
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    train_records: List[Dict[str, object]] = []
    test_records: List[Dict[str, object]] = []

    for path in csv_files:
        scenario = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path).ffill().bfill()
        if len(df) < 20 or not {"lat", "lon"}.issubset(df.columns):
            continue

        # Predict 5-step-ahead (4 s) horizontal coordinates to benchmark sensor-suite impact
        horizon = 5
        sub = df.iloc[:-horizon].reset_index(drop=True)
        y_lat = pd.to_numeric(df["lat"].iloc[horizon:].reset_index(drop=True), errors="coerce").ffill().bfill().to_numpy(dtype=float)
        y_lon = pd.to_numeric(df["lon"].iloc[horizon:].reset_index(drop=True), errors="coerce").ffill().bfill().to_numpy(dtype=float)
        y = np.column_stack([y_lat, y_lon])

        split_idx = int(len(sub) * 0.75)
        for suite_name, cols in ABLATION_FEATURE_SETS.items():
            avail = [c for c in cols if c in sub.columns]
            X = sub[avail].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            X_tr, X_te = X[:split_idx], X[split_idx:]
            y_tr, y_te = y[:split_idx], y[split_idx:]

            reg = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42, n_jobs=-1)
            reg.fit(X_tr, y_tr)

            for bucket, X_eval, y_eval in ((train_records, X_tr, y_tr), (test_records, X_te, y_te)):
                pred = reg.predict(X_eval)
                dist_m = _haversine_meters(y_eval[:, 0], y_eval[:, 1], pred[:, 0], pred[:, 1])
                mae_m = float(np.mean(dist_m))
                mae_deg = float(np.mean(np.abs(y_eval - pred)))
                r2_val = float(r2_score(y_eval, pred)) if np.std(y_eval) > 1e-9 else 1.0
                bucket.append({
                    "scenario": scenario,
                    "feature_set": suite_name,
                    "mae_m": round(mae_m, 2),
                    "mae_deg": round(mae_deg, 6),
                    "r2": round(max(-1.0, min(1.0, r2_val)), 4),
                })

    # Compute aggregate module impact over test set
    def _mean_for(suite: str) -> float:
        vals = [r["mae_m"] for r in test_records if r["feature_set"] == suite]
        return float(np.mean(vals)) if vals else 0.0

    full_mean = _mean_for("Full_Suite")
    module_impact: Dict[str, float] = {"Full_Suite_mean_m": round(full_mean, 2)}
    for suite in ("No_IMU", "No_Env_Sensors", "GPS_Only"):
        m = _mean_for(suite)
        deg_pct = ((m - full_mean) / full_mean * 100.0) if full_mean > 0 else 0.0
        module_impact[f"{suite}_mean_m"] = round(m, 2)
        module_impact[f"{suite}_degradation_pct"] = round(deg_pct, 1)

    payload = {
        "training": train_records,
        "testing": test_records,
        "module_impact": module_impact,
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[TouchdownPrognostics] Wrote {output_path} ({len(test_records)} test benchmarks)")
    return payload


def main() -> Tuple[Dict[str, object], Dict[str, object]]:
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    frames = [process_flight_profile(p) for p in csv_files]
    frames = [f for f in frames if not f.empty]
    combined_dataset = pd.concat(frames, ignore_index=True)

    run_descent_analytics(combined_dataset)
    metrics = train_touchdown_prognostics(combined_dataset)
    ablation = generate_ablation_benchmarks(DATA_DIR, ABLATION_PATH)
    return metrics, ablation


if __name__ == "__main__":
    main()
