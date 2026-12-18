"""Tests for the telemetry data-quality analyzer."""
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.telemetry_analyzer import TelemetryQualityAnalyzer

HEADER = "timestamp,temp,pressure,altitude,gx,gy,gz,ax,ay,az,lat,lon,humidity,batteryVoltage,pitch,roll,accelMag"


def row(i, **over):
    v = dict(temp=20, pressure=1000, altitude=i, gx=0, gy=0, gz=0, ax=0, ay=0, az=1,
             lat=22.5, lon=88.3, humidity=50, batteryVoltage=4.0, pitch=0, roll=0, accelMag=1)
    v.update(over)
    sec = i * 0.8
    ts = f"2026-01-01T00:{int(sec // 60):02d}:{sec % 60:06.3f}Z"
    return ts + "," + ",".join(str(v[k]) for k in HEADER.split(",")[1:])


class TestTelemetryQualityAnalyzer(unittest.TestCase):
    def setUp(self):
        self.an = TelemetryQualityAnalyzer(nominal_interval_sec=0.8, gap_threshold_sec=2.0)

    def test_clean_data(self):
        csv = "\n".join([HEADER] + [row(i) for i in range(20)])
        d = self.an.analyze_csv_string(csv).to_dict()
        self.assertEqual(d["status"], "success")
        self.assertEqual(d["packet_integrity"]["total_rows"], 20)
        self.assertEqual(d["packet_integrity"]["packet_completeness_pct"], 100.0)
        self.assertEqual(d["temporal_integrity"]["gap_count"], 0)
        self.assertEqual(d["sensor_dropouts"], [])
        self.assertAlmostEqual(d["flight_duration"]["duration_sec"], 15.2, places=1)

    def test_gap_and_gnss_loss_and_battery_sag(self):
        rows = [row(i) for i in range(10)]
        rows += [row(i) for i in range(20, 30)]  # ~8 s gap
        rows[2] = row(2, lat="", lon="")
        rows[3] = row(3, lat="", lon="")
        rows[5] = row(5, batteryVoltage=3.2)
        rows[6] = row(6, batteryVoltage=3.1)
        d = self.an.analyze_csv_string("\n".join([HEADER] + rows)).to_dict()
        self.assertEqual(d["temporal_integrity"]["gap_count"], 1)
        self.assertGreater(d["packet_integrity"]["missing_packets_estimate"], 0)
        types = {x["dropout_type"] for x in d["sensor_dropouts"]}
        self.assertIn("GNSS_FIX_LOSS", types)
        self.assertIn("BATTERY_VOLTAGE_SAG", types)

    def test_empty_and_missing_file(self):
        self.assertEqual(self.an.analyze_csv_string("").status, "empty")
        self.assertEqual(self.an.analyze_file("nope.csv").status, "error")

    def test_all_scenarios_analyze(self):
        folder = PROJECT_ROOT / "test_cases"
        for f in sorted(folder.glob("*.csv")):
            d = self.an.analyze_file(str(f)).to_dict()
            self.assertEqual(d["status"], "success", f.name)
            for key in ("packet_integrity", "temporal_integrity", "sensor_completeness",
                        "flight_duration", "sensor_dropouts", "issues_log", "numeric_validity"):
                self.assertIn(key, d)


if __name__ == "__main__":
    unittest.main()
