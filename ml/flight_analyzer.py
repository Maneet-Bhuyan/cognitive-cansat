"""
Automated post-flight telemetry analyzer and publication report generator.

Processes CanSat CSV flight profiles, applies Savitzky-Golay kinematic smoothing,
computes mission statistics (apogee, velocities, G-shocks, atmospheric lapse rate,
landing coordinates), and exports a multi-page PDF report plus a 4-panel
publication PNG figure for each mission alongside a consolidated summary CSV.
"""

import argparse
import glob
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "test_cases")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "reports")

# Nominal sampling interval (s) used when timestamps are absent or unparseable
DEFAULT_DT_SEC = 0.8


class FlightAnalyzer:
    """Computes flight kinematics, atmospheric profiles, and PDF/PNG reports for one mission."""

    def __init__(self, csv_path: str, output_dir: Optional[str] = None):
        self.csv_path = os.path.abspath(csv_path)
        self.mission_name = os.path.splitext(os.path.basename(self.csv_path))[0]
        self.output_dir = os.path.abspath(output_dir or DEFAULT_OUTPUT_DIR)
        self.pdf_dir = os.path.join(self.output_dir, "pdf")
        self.fig_dir = os.path.join(self.output_dir, "figures")
        os.makedirs(self.pdf_dir, exist_ok=True)
        os.makedirs(self.fig_dir, exist_ok=True)

        self.df: Optional[pd.DataFrame] = None
        self.stats: Dict[str, object] = {}

    def load_and_preprocess(self) -> pd.DataFrame:
        """Load telemetry CSV, derive elapsed time, smooth altitude, and compute derivatives."""
        df = pd.read_csv(self.csv_path)
        df = df.ffill().bfill()
        n = len(df)

        # Elapsed time axis
        if "timestamp" in df.columns:
            parsed = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            if parsed.notna().sum() >= 2:
                elapsed = (parsed - parsed.iloc[0]).dt.total_seconds().interpolate().bfill().ffill()
                df["elapsed_s"] = elapsed.to_numpy(dtype=float)
            else:
                df["elapsed_s"] = np.arange(n, dtype=float) * DEFAULT_DT_SEC
        else:
            df["elapsed_s"] = np.arange(n, dtype=float) * DEFAULT_DT_SEC

        # Ensure positive monotonic step for numerical gradient
        t = df["elapsed_s"].to_numpy(dtype=float)
        dt_med = float(np.median(np.diff(t))) if n > 1 else DEFAULT_DT_SEC
        if not np.isfinite(dt_med) or dt_med <= 0:
            dt_med = DEFAULT_DT_SEC
            t = np.arange(n, dtype=float) * dt_med
            df["elapsed_s"] = t

        alt_raw = pd.to_numeric(df["altitude"], errors="coerce").interpolate().bfill().ffill().to_numpy(dtype=float)
        if n >= 7:
            win = min(11, (n // 2) * 2 + 1)
            if win % 2 == 0:
                win -= 1
            win = max(5, win)
            poly = min(3, win - 2)
            alt_smooth = savgol_filter(alt_raw, window_length=win, polyorder=poly)
        else:
            alt_smooth = alt_raw.copy()

        df["alt_smooth"] = alt_smooth
        df["vert_vel"] = np.gradient(alt_smooth, dt_med)

        # Total acceleration magnitude (Gs)
        if "accelMag" in df.columns:
            accel_mag = pd.to_numeric(df["accelMag"], errors="coerce").bfill().ffill().to_numpy(dtype=float)
        elif {"ax", "ay", "az"}.issubset(df.columns):
            ax = pd.to_numeric(df["ax"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ay = pd.to_numeric(df["ay"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            az = pd.to_numeric(df["az"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
            accel_mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
        else:
            accel_mag = np.ones(n, dtype=float)
        df["accel_mag"] = accel_mag

        # Potential temperature (K -> C) and sanitized numeric columns
        p = np.clip(pd.to_numeric(df["pressure"], errors="coerce").bfill().ffill().to_numpy(dtype=float), 10.0, 1500.0)
        temp_c = pd.to_numeric(df["temp"], errors="coerce").bfill().ffill().to_numpy(dtype=float)
        df["pressure"] = p
        df["temp"] = temp_c
        df["potential_temp"] = (temp_c + 273.15) * (1013.25 / p) ** 0.286 - 273.15

        self.df = df
        return df

    def calculate_statistics(self) -> Dict[str, object]:
        """Extract mission summary KPIs matching reports/all_missions_summary.csv."""
        if self.df is None:
            self.load_and_preprocess()
        df = self.df
        assert df is not None

        apogee_idx = int(np.argmax(df["alt_smooth"].to_numpy()))
        apogee_m = float(df["alt_smooth"].iloc[apogee_idx])
        time_to_apogee = float(df["elapsed_s"].iloc[apogee_idx])

        vel = df["vert_vel"].to_numpy()
        max_ascent = float(np.max(vel)) if len(vel) else 0.0
        max_descent = float(np.min(vel)) if len(vel) else 0.0

        accel = df["accel_mag"].to_numpy()
        max_g = float(np.max(accel)) if len(accel) else 1.0
        tail_n = max(1, min(5, len(accel)))
        touchdown_g = float(np.max(accel[-tail_n:])) if len(accel) else 1.0

        duration_s = float(df["elapsed_s"].iloc[-1] - df["elapsed_s"].iloc[0]) if len(df) > 1 else 0.0
        temp = pd.to_numeric(df["temp"], errors="coerce").dropna()
        pres = pd.to_numeric(df["pressure"], errors="coerce").dropna()

        # Environmental lapse rate (C per 100 m) via linear fit over altitude
        alt_span = float(df["alt_smooth"].max() - df["alt_smooth"].min())
        if alt_span > 20.0 and len(temp) >= 5:
            valid = df[["alt_smooth", "temp"]].dropna()
            slope, _ = np.polyfit(valid["alt_smooth"].to_numpy(dtype=float), valid["temp"].to_numpy(dtype=float), 1)
            lapse_rate = float(-slope * 100.0)
        else:
            lapse_rate = 0.0

        # Final valid GNSS fix
        lat_s = pd.to_numeric(df["lat"], errors="coerce").dropna() if "lat" in df.columns else pd.Series(dtype=float)
        lon_s = pd.to_numeric(df["lon"], errors="coerce").dropna() if "lon" in df.columns else pd.Series(dtype=float)
        valid_gps = df[(pd.to_numeric(df.get("lat", 0), errors="coerce").fillna(0) != 0) &
                       (pd.to_numeric(df.get("lon", 0), errors="coerce").fillna(0) != 0)]
        if len(valid_gps):
            land_lat = float(valid_gps["lat"].iloc[-1])
            land_lon = float(valid_gps["lon"].iloc[-1])
        else:
            land_lat = float(lat_s.iloc[-1]) if len(lat_s) else 0.0
            land_lon = float(lon_s.iloc[-1]) if len(lon_s) else 0.0

        self.stats = {
            "Mission Name": self.mission_name,
            "Apogee (m)": round(apogee_m, 2),
            "Time to Apogee (s)": round(time_to_apogee, 2),
            "Max Ascent Velocity (m/s)": round(max_ascent, 2),
            "Max Descent Velocity (m/s)": round(max_descent, 2),
            "Max G-Shock (Gs)": round(max_g, 2),
            "Touchdown Shock (Gs)": round(touchdown_g, 2),
            "Mission Duration (s)": round(duration_s, 2),
            "Min Temperature (°C)": round(float(temp.min()), 2) if len(temp) else 0.0,
            "Max Temperature (°C)": round(float(temp.max()), 2) if len(temp) else 0.0,
            "Min Pressure (hPa)": round(float(pres.min()), 2) if len(pres) else 0.0,
            "Max Pressure (hPa)": round(float(pres.max()), 2) if len(pres) else 0.0,
            "Lapse Rate (°C/100m)": round(lapse_rate, 3),
            "Telemetry Frames": int(len(df)),
            "Landing Lat": round(land_lat, 6),
            "Landing Lon": round(land_lon, 6),
        }
        return self.stats

    def _save_fig(self, fig: plt.Figure, pdf: PdfPages, filename_suffix: Optional[str] = None) -> None:
        """Append figure to the mission PDF and optionally save a 300-DPI PNG."""
        pdf.savefig(fig, bbox_inches="tight")
        if filename_suffix:
            out_png = os.path.join(self.fig_dir, f"{self.mission_name}_{filename_suffix}.png")
            fig.savefig(out_png, dpi=220, bbox_inches="tight")
        plt.close(fig)

    def generate_plots_and_report(self) -> str:
        """Generate the 4-panel publication PNG and multi-page mission PDF report."""
        if self.df is None:
            self.load_and_preprocess()
        if not self.stats:
            self.calculate_statistics()
        df = self.df
        assert df is not None

        pdf_path = os.path.join(self.pdf_dir, f"{self.mission_name}_Flight_Report.pdf")
        t = df["elapsed_s"].to_numpy()

        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.alpha": 0.3,
        })

        with PdfPages(pdf_path) as pdf:
            # Page 1: Publication 4-panel overview (also saved as standalone PNG)
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            fig.suptitle(f"Cognitive CanSat Post-Flight Telemetry Report: {self.mission_name}", fontsize=13, fontweight="bold")

            ax = axes[0, 0]
            ax.plot(t, df["altitude"], color="#94a3b8", lw=1.0, alpha=0.6, label="Raw Barometric")
            ax.plot(t, df["alt_smooth"], color="#0284c7", lw=2.0, label="Savitzky-Golay Smoothed")
            ax.axhline(self.stats["Apogee (m)"], color="#dc2626", ls="--", lw=1.0, alpha=0.7)
            ax.set_title("Altitude Profile")
            ax.set_xlabel("Elapsed Time (s)")
            ax.set_ylabel("Altitude (m)")
            ax.legend(fontsize=8)

            ax = axes[0, 1]
            ax.plot(t, df["vert_vel"], color="#059669", lw=1.6)
            ax.axhline(0.0, color="#475569", lw=0.8, ls=":")
            ax.set_title("Vertical Velocity (dz/dt)")
            ax.set_xlabel("Elapsed Time (s)")
            ax.set_ylabel("Velocity (m/s)")

            ax = axes[1, 0]
            ax.plot(df["temp"], df["alt_smooth"], color="#ea580c", lw=1.6, label="Ambient Temp")
            ax.plot(df["potential_temp"], df["alt_smooth"], color="#7c3aed", lw=1.2, ls="--", label="Potential Temp")
            ax.set_title("Atmospheric Sounding")
            ax.set_xlabel("Temperature (°C)")
            ax.set_ylabel("Altitude (m)")
            ax.legend(fontsize=8)

            ax = axes[1, 1]
            ax.plot(t, df["accel_mag"], color="#b91c1c", lw=1.5)
            ax.axhline(1.0, color="#64748b", lw=0.8, ls=":")
            ax.set_title("3-Axis Acceleration Magnitude")
            ax.set_xlabel("Elapsed Time (s)")
            ax.set_ylabel("Load Factor (G)")

            fig.tight_layout(rect=[0, 0, 1, 0.95])
            self._save_fig(fig, pdf, filename_suffix="Publication_4Panel")

            # Page 2: Mission KPI Summary Table (PDF only)
            fig_tbl, ax_tbl = plt.subplots(figsize=(10, 6))
            ax_tbl.axis("off")
            ax_tbl.set_title(f"Mission Telemetry Summary — {self.mission_name}", fontsize=13, fontweight="bold", pad=12)
            rows = [[k, str(v)] for k, v in self.stats.items()]
            tbl = ax_tbl.table(cellText=rows, colLabels=["Metric", "Value"], loc="center", cellLoc="left")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(9)
            tbl.scale(1.0, 1.35)
            self._save_fig(fig_tbl, pdf, filename_suffix=None)

        return pdf_path


def analyze_single_flight(csv_path: str, output_dir: Optional[str] = None) -> Dict[str, object]:
    """Run full preprocessing, KPI calculation, and report generation for a single CSV."""
    analyzer = FlightAnalyzer(csv_path, output_dir=output_dir)
    analyzer.load_and_preprocess()
    stats = analyzer.calculate_statistics()
    analyzer.generate_plots_and_report()
    return stats


def analyze_all_test_cases(data_dir: Optional[str] = None, output_dir: Optional[str] = None) -> pd.DataFrame:
    """Batch-analyze every CSV flight profile in data_dir and write all_missions_summary.csv."""
    src_dir = os.path.abspath(data_dir or DEFAULT_DATA_DIR)
    out_dir = os.path.abspath(output_dir or DEFAULT_OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(src_dir, "*.csv")))
    records: List[Dict[str, object]] = []
    for path in csv_files:
        records.append(analyze_single_flight(path, output_dir=out_dir))

    summary_df = pd.DataFrame(records)
    summary_csv = os.path.join(out_dir, "all_missions_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"[FlightAnalyzer] Generated {len(records)} flight reports -> {summary_csv}")
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cognitive CanSat Automated Post-Flight Telemetry Analyzer")
    parser.add_argument("--file", help="Path to single CSV (e.g. test_cases/01_nominal_sounding_flight.csv)")
    parser.add_argument("--dir", default=DEFAULT_DATA_DIR, help="Directory containing CSV test cases")
    parser.add_argument("--all", action="store_true", help="Batch analyze all CSV files in --dir")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Output directory for generated PDFs and PNGs")
    args = parser.parse_args()

    if args.file:
        res = analyze_single_flight(args.file, output_dir=args.output)
        print(res)
    else:
        analyze_all_test_cases(data_dir=args.dir, output_dir=args.output)
