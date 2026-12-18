"""
Telemetry data-quality analyzer.

Objective, rule-based checks on flight telemetry CSV data: packet integrity,
timestamp continuity, per-sensor completeness / range validity, and sensor
dropout detection (GNSS fix loss, disconnected sensors, battery voltage sag).
No subjective scoring is applied; every number is derived directly from data.
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PRIMARY_TELEMETRY_FIELDS = [
    "temp", "pressure", "altitude",
    "gx", "gy", "gz",
    "ax", "ay", "az",
    "lat", "lon", "humidity", "batteryVoltage",
]
DERIVED_TELEMETRY_FIELDS = ["pitch", "roll", "accelMag"]

# Sensor operating envelopes (BMP/DHT, MPU6050, NEO-6M GNSS, 1S LiPo)
DEFAULT_PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "temp": (-50.0, 85.0),
    "pressure": (10.0, 1150.0),
    "altitude": (-100.0, 45000.0),
    "gx": (-2000.0, 2000.0), "gy": (-2000.0, 2000.0), "gz": (-2000.0, 2000.0),
    "ax": (-16.0, 16.0), "ay": (-16.0, 16.0), "az": (-16.0, 16.0),
    "lat": (-90.0, 90.0), "lon": (-180.0, 180.0),
    "humidity": (0.0, 100.0),
    "batteryVoltage": (3.00, 4.35),
}

LOW_BATTERY_SAG_V = 3.4
MIN_GNSS_RUN = 2
MIN_SENSOR_RUN = 3
MIN_BATTERY_RUN = 2


@dataclass
class PacketIntegrityReport:
    total_rows: int = 0
    valid_packets: int = 0
    corrupted_rows: int = 0
    duplicate_packets: int = 0
    missing_packets_estimate: int = 0
    packet_completeness_pct: float = 0.0


@dataclass
class TemporalGap:
    start_index: int
    end_index: int
    start_timestamp: str
    end_timestamp: str
    interval_sec: float
    missing_packets_estimate: int


@dataclass
class TemporalIntegrityReport:
    timestamp_count: int = 0
    nominal_interval_sec: float = 0.8
    mean_interval_sec: Optional[float] = None
    median_interval_sec: Optional[float] = None
    min_interval_sec: Optional[float] = None
    max_interval_sec: Optional[float] = None
    std_interval_sec: Optional[float] = None
    timestamp_gaps: List[Dict[str, Any]] = field(default_factory=list)
    gap_count: int = 0
    irregular_intervals_count: int = 0


@dataclass
class FieldCompleteness:
    field_name: str
    total_samples: int = 0
    non_null_count: int = 0
    missing_count: int = 0
    availability_pct: float = 0.0
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    mean_value: Optional[float] = None
    out_of_range_count: int = 0
    non_numeric_count: int = 0


@dataclass
class NumericValidityReport:
    nan_count: int = 0
    inf_count: int = 0
    non_numeric_count: int = 0
    malformed_rows_count: int = 0


@dataclass
class FlightDurationReport:
    start_timestamp: Optional[str] = None
    end_timestamp: Optional[str] = None
    duration_sec: float = 0.0


@dataclass
class TelemetryQualityReport:
    status: str
    packet_integrity: PacketIntegrityReport = field(default_factory=PacketIntegrityReport)
    temporal_integrity: TemporalIntegrityReport = field(default_factory=TemporalIntegrityReport)
    sensor_completeness: Dict[str, FieldCompleteness] = field(default_factory=dict)
    numeric_validity: NumericValidityReport = field(default_factory=NumericValidityReport)
    flight_duration: FlightDurationReport = field(default_factory=FlightDurationReport)
    sensor_dropouts: List[Dict[str, Any]] = field(default_factory=list)
    issues_log: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)

        def rnd(container: Dict[str, Any], key: str, nd: int) -> None:
            if container.get(key) is not None:
                container[key] = round(container[key], nd)

        rnd(d["packet_integrity"], "packet_completeness_pct", 2)
        for k in ("mean_interval_sec", "median_interval_sec", "min_interval_sec",
                  "max_interval_sec", "std_interval_sec"):
            rnd(d["temporal_integrity"], k, 3)
        rnd(d["flight_duration"], "duration_sec", 2)
        for fc in d["sensor_completeness"].values():
            rnd(fc, "availability_pct", 2)
            for k in ("min_value", "max_value", "mean_value"):
                rnd(fc, k, 3)
        return d


def _parse_ts(value: Any) -> Optional[datetime]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        ts = pd.to_datetime(str(value).strip(), utc=True, errors="coerce")
    except Exception:
        return None
    if ts is None or pd.isna(ts):
        return None
    return ts.to_pydatetime()


def _runs(mask: np.ndarray) -> List[Tuple[int, int, int]]:
    """Return (start, end, length) for each run of consecutive True values."""
    out: List[Tuple[int, int, int]] = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1, i - start))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1, len(mask) - start))
    return out


class TelemetryQualityAnalyzer:
    """Evaluates telemetry completeness, validity and temporal continuity."""

    def __init__(
        self,
        nominal_interval_sec: float = 0.8,
        gap_threshold_sec: float = 2.0,
        physical_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        self.nominal_dt = float(nominal_interval_sec)
        self.gap_threshold = float(gap_threshold_sec)
        self.physical_bounds = physical_bounds or DEFAULT_PHYSICAL_BOUNDS

    # ------------------------------------------------------------------ inputs
    def analyze_file(self, csv_filepath: str) -> TelemetryQualityReport:
        if not os.path.exists(csv_filepath):
            r = TelemetryQualityReport(status="error")
            r.issues_log.append(f"File not found: {csv_filepath}")
            return r
        try:
            with open(csv_filepath, "r", encoding="utf-8", errors="replace") as fh:
                return self.analyze_csv_string(fh.read())
        except Exception as exc:
            r = TelemetryQualityReport(status="error")
            r.issues_log.append(f"Failed to read file: {exc}")
            return r

    def analyze_csv_string(self, csv_text: str) -> TelemetryQualityReport:
        lines = [ln.strip() for ln in (csv_text or "").splitlines() if ln.strip()]
        if not lines:
            r = TelemetryQualityReport(status="empty")
            r.issues_log.append("Dataset is empty: 0 rows provided.")
            return r

        tokens = [t.strip() for t in lines[0].split(",")]
        has_header = "timestamp" in tokens or any(t in PRIMARY_TELEMETRY_FIELDS for t in tokens)
        text = csv_text
        if not has_header and len(tokens) == len(PRIMARY_TELEMETRY_FIELDS):
            # headerless raw rows carry only the 13 primary fields
            text = ",".join(PRIMARY_TELEMETRY_FIELDS) + "\n" + csv_text
        raw_rows = len(lines) - (1 if has_header else 0)

        try:
            df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
        except Exception as exc:
            r = TelemetryQualityReport(status="malformed")
            r.numeric_validity.malformed_rows_count = len(lines)
            r.issues_log.append(f"Malformed CSV syntax: {exc}")
            return r

        malformed = max(0, raw_rows - len(df))
        return self.analyze_dataframe(df, initial_malformed_count=malformed, raw_rows_count=raw_rows)

    # ---------------------------------------------------------------- analysis
    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        initial_malformed_count: int = 0,
        raw_rows_count: Optional[int] = None,
    ) -> TelemetryQualityReport:
        report = TelemetryQualityReport(status="success")
        report.temporal_integrity.nominal_interval_sec = self.nominal_dt
        total = len(df)
        report.packet_integrity.total_rows = total + initial_malformed_count if raw_rows_count is None else raw_rows_count
        report.numeric_validity.malformed_rows_count = initial_malformed_count

        if initial_malformed_count:
            report.issues_log.append(f"{initial_malformed_count} malformed CSV rows skipped.")

        if total == 0:
            report.status = "empty"
            report.issues_log.append("Dataset contains 0 rows after header parsing.")
            return report

        df = df.reset_index(drop=True)

        # --- duplicates
        dup_rows = int(df.duplicated().sum())
        dup_ts = int(df["timestamp"].duplicated().sum()) if "timestamp" in df.columns else 0
        report.packet_integrity.duplicate_packets = max(dup_rows, dup_ts)
        if report.packet_integrity.duplicate_packets:
            report.issues_log.append(f"{report.packet_integrity.duplicate_packets} duplicate telemetry packets detected.")

        # --- numeric validity and per-field completeness
        numeric: Dict[str, pd.Series] = {}
        corrupted_mask = np.zeros(total, dtype=bool)
        for col in PRIMARY_TELEMETRY_FIELDS + DERIVED_TELEMETRY_FIELDS:
            if col not in df.columns:
                if col in PRIMARY_TELEMETRY_FIELDS:
                    report.issues_log.append(f"Missing telemetry column: {col}")
                continue
            raw = df[col]
            num = pd.to_numeric(raw, errors="coerce")
            was_null = raw.isna()
            non_numeric = num.isna() & ~was_null
            inf_mask = np.isinf(num.to_numpy(dtype=float, na_value=np.nan))
            num = num.mask(inf_mask)
            numeric[col] = num

            report.numeric_validity.nan_count += int(was_null.sum())
            report.numeric_validity.inf_count += int(inf_mask.sum())
            report.numeric_validity.non_numeric_count += int(non_numeric.sum())
            corrupted_mask |= non_numeric.to_numpy() | inf_mask

            valid = num.dropna()
            fc = FieldCompleteness(field_name=col, total_samples=total)
            fc.non_null_count = int(len(valid))
            fc.missing_count = total - fc.non_null_count
            fc.availability_pct = 100.0 * fc.non_null_count / total
            fc.non_numeric_count = int(non_numeric.sum())
            if len(valid):
                fc.min_value = float(valid.min())
                fc.max_value = float(valid.max())
                fc.mean_value = float(valid.mean())
            bounds = self.physical_bounds.get(col)
            if bounds and len(valid):
                fc.out_of_range_count = int(((valid < bounds[0]) | (valid > bounds[1])).sum())
                if fc.out_of_range_count:
                    report.issues_log.append(
                        f"{col}: {fc.out_of_range_count} samples outside physical range {bounds}."
                    )
            if fc.non_numeric_count:
                report.issues_log.append(f"{col}: {fc.non_numeric_count} non-numeric values.")
            report.sensor_completeness[col] = fc

        report.packet_integrity.corrupted_rows = int(corrupted_mask.sum()) + initial_malformed_count

        # --- temporal integrity
        timestamps: List[Optional[datetime]] = []
        if "timestamp" in df.columns:
            timestamps = [_parse_ts(v) for v in df["timestamp"]]
        valid_idx = [i for i, t in enumerate(timestamps) if t is not None]
        missing_estimate = 0
        if valid_idx:
            report.temporal_integrity.timestamp_count = len(valid_idx)
            report.flight_duration.start_timestamp = df["timestamp"].iloc[valid_idx[0]]
            report.flight_duration.end_timestamp = df["timestamp"].iloc[valid_idx[-1]]
            report.flight_duration.duration_sec = (
                timestamps[valid_idx[-1]] - timestamps[valid_idx[0]]
            ).total_seconds()
        if len(valid_idx) >= 2:
            intervals = []
            for a, b in zip(valid_idx[:-1], valid_idx[1:]):
                dt = (timestamps[b] - timestamps[a]).total_seconds()
                intervals.append(dt)
                if dt > self.gap_threshold:
                    miss = max(0, int(round(dt / self.nominal_dt)) - 1)
                    missing_estimate += miss
                    report.temporal_integrity.timestamp_gaps.append(asdict(TemporalGap(
                        start_index=a, end_index=b,
                        start_timestamp=str(df["timestamp"].iloc[a]),
                        end_timestamp=str(df["timestamp"].iloc[b]),
                        interval_sec=round(dt, 3),
                        missing_packets_estimate=miss,
                    )))
            arr = np.array(intervals, dtype=float)
            ti = report.temporal_integrity
            ti.mean_interval_sec = float(arr.mean())
            ti.median_interval_sec = float(np.median(arr))
            ti.min_interval_sec = float(arr.min())
            ti.max_interval_sec = float(arr.max())
            ti.std_interval_sec = float(arr.std())
            ti.gap_count = len(ti.timestamp_gaps)
            ti.irregular_intervals_count = int((np.abs(arr - self.nominal_dt) > 0.5 * self.nominal_dt).sum())
            if ti.gap_count:
                report.issues_log.append(
                    f"{ti.gap_count} timestamp gaps over {self.gap_threshold}s (~{missing_estimate} packets missing)."
                )
            if (arr <= 0).any():
                report.issues_log.append(f"{int((arr <= 0).sum())} non-monotonic timestamps detected.")
        elif "timestamp" in df.columns:
            report.issues_log.append("Fewer than two valid timestamps; temporal analysis skipped.")

        # --- packet integrity summary
        pi = report.packet_integrity
        pi.missing_packets_estimate = missing_estimate
        pi.valid_packets = max(0, total - int(corrupted_mask.sum()) - pi.duplicate_packets)
        expected = pi.valid_packets + pi.missing_packets_estimate + pi.corrupted_rows
        pi.packet_completeness_pct = 100.0 * pi.valid_packets / expected if expected else 0.0

        self._detect_dropouts(df, numeric, timestamps, report)
        return report

    # --------------------------------------------------------------- dropouts
    def _ts_at(self, df: pd.DataFrame, i: int) -> Optional[str]:
        return str(df["timestamp"].iloc[i]) if "timestamp" in df.columns else None

    def _duration(self, timestamps: List[Optional[datetime]], s: int, e: int, length: int) -> float:
        if timestamps and timestamps[s] is not None and timestamps[e] is not None:
            return (timestamps[e] - timestamps[s]).total_seconds()
        return length * self.nominal_dt

    def _add(self, report, df, timestamps, sensor, dtype, s, e, length, description):
        report.sensor_dropouts.append(asdict(SensorDropoutEvent(
            sensor=sensor, dropout_type=dtype, start_index=s, end_index=e,
            start_timestamp=self._ts_at(df, s), end_timestamp=self._ts_at(df, e),
            duration_sec=round(self._duration(timestamps, s, e, length), 3),
            packet_count=length, description=description,
        )))
        report.issues_log.append(description)

    def _detect_dropouts(self, df, numeric, timestamps, report) -> None:
        # GNSS fix loss: lat/lon missing or reported as exactly (0, 0)
        if "lat" in numeric and "lon" in numeric:
            lat, lon = numeric["lat"], numeric["lon"]
            lost = (lat.isna() | lon.isna() | ((lat == 0) & (lon == 0))).to_numpy()
            for s, e, n in _runs(lost):
                if n >= MIN_GNSS_RUN:
                    self._add(report, df, timestamps, "GPS (lat/lon)", "GNSS_FIX_LOSS", s, e, n,
                              f"GNSS fix lost for {n} consecutive packets (rows {s}-{e}).")

        # Other sensors: long runs of missing values
        for col in PRIMARY_TELEMETRY_FIELDS:
            if col in ("lat", "lon", "batteryVoltage") or col not in numeric:
                continue
            for s, e, n in _runs(numeric[col].isna().to_numpy()):
                if n >= MIN_SENSOR_RUN:
                    self._add(report, df, timestamps, col, "SENSOR_DISCONNECTED", s, e, n,
                              f"Sensor '{col}' returned no data for {n} consecutive packets (rows {s}-{e}).")

        # Battery voltage sag
        if "batteryVoltage" in numeric:
            sag = (numeric["batteryVoltage"] < LOW_BATTERY_SAG_V).fillna(False).to_numpy(dtype=bool)
            for s, e, n in _runs(sag):
                if n >= MIN_BATTERY_RUN:
                    low = float(numeric["batteryVoltage"].iloc[s:e + 1].min())
                    self._add(report, df, timestamps, "batteryVoltage", "BATTERY_VOLTAGE_SAG", s, e, n,
                              f"Battery below {LOW_BATTERY_SAG_V} V for {n} packets (minimum {low:.2f} V).")


@dataclass
class SensorDropoutEvent:
    sensor: str
    dropout_type: str
    start_index: int
    end_index: int
    start_timestamp: Optional[str]
    end_timestamp: Optional[str]
    duration_sec: float
    packet_count: int
    description: str
