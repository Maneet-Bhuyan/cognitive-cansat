"""
Automated Test Suite for CanSat & Telemetry Pipeline Integration,
Production Security Hardening, and Artifact Endpoints.
Validates schema translation, pipeline bridge queuing, FastAPI endpoints,
security path-traversal guards, and offline fault-tolerance.
"""

import asyncio
import os
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import HTTPException
from backend.core.pipeline_bridge import PipelineBridge
import backend.app as app_module


class TestPipelineBridge(unittest.TestCase):
    """Tests the lightweight no-op PipelineBridge used by the ground station."""

    def test_bridge_status_shape(self):
        bridge = PipelineBridge(broker="localhost:19092")
        status = bridge.get_status()
        for key in ("enabled", "connected", "broker", "telemetry_topic", "events_topic",
                    "queue_size", "packets_queued", "packets_dropped", "kafka_available"):
            self.assertIn(key, status)
        self.assertEqual(status["broker"], "localhost:19092")
        self.assertFalse(status["connected"])

    def test_publish_is_noop_but_counted(self):
        bridge = PipelineBridge()
        self.assertTrue(bridge.publish_telemetry({"altitude": 10.0}, mission_id="T1"))
        self.assertTrue(bridge.publish_event("EVT", "INFO", "desc", 1.0, mission_id="T1"))
        self.assertEqual(bridge.packets_queued, 1)
        bridge.set_enabled(False)
        self.assertFalse(bridge.publish_telemetry({"altitude": 11.0}))
        self.assertEqual(bridge.packets_dropped, 1)

    def test_reconfigure(self):
        bridge = PipelineBridge()
        bridge.reconfigure(broker="example:9092", enabled=False)
        self.assertEqual(bridge.get_status()["broker"], "example:9092")
        self.assertFalse(bridge.get_status()["enabled"])


class TestFastAPIEndpointsAndSecurity(unittest.TestCase):
    """Tests FastAPI endpoints, path traversal protection, and research artifacts."""

    def test_get_pipeline_status(self):
        data = app_module.get_pipeline_status()
        self.assertEqual(data["status"], "success")
        p = data["pipeline"]
        self.assertIn("enabled", p)
        self.assertIn("connected", p)
        self.assertIn("broker", p)
        self.assertIn("timescaledb_online", p)
        self.assertEqual(p["grafana_url"], "http://localhost:3000")
        self.assertEqual(p["minio_console_url"], "http://localhost:9001")

    def test_update_pipeline_config(self):
        req = app_module.PipelineConfigRequest(enabled=True)
        data = app_module.update_pipeline_config(req)
        self.assertEqual(data["status"], "success")
        self.assertTrue(data["pipeline"]["enabled"])

    def test_get_timescale_summary_offline_graceful(self):
        data = app_module.get_timescale_summary(limit=5)
        self.assertIn(data["status"], ("online", "offline"))
        self.assertIsInstance(data.get("telemetry"), list)

    def test_stream_scenario_to_pipeline(self):
        req = app_module.ScenarioStreamRequest(
            scenario="01_nominal_sounding_flight",
            rate_hz=50.0,
            mission_id="TEST_INTEG_FLIGHT",
        )
        data = app_module.trigger_scenario_pipeline_stream(req)
        self.assertEqual(data["status"], "started")
        self.assertEqual(data["scenario"], "01_nominal_sounding_flight")
        self.assertEqual(data["mission_id"], "TEST_INTEG_FLIGHT")

    def test_security_path_traversal_guard(self):
        with self.assertRaises(HTTPException) as ctx:
            app_module._resolve_safe_scenario_csv("../../backend/app")
        self.assertIn(ctx.exception.status_code, (400, 404))

        with self.assertRaises(HTTPException) as ctx2:
            app_module._resolve_safe_scenario_csv("..\\..\\secret$file")
        self.assertIn(ctx2.exception.status_code, (400, 404))

        clean_name, valid_path = app_module._resolve_safe_scenario_csv("01_nominal_sounding_flight")
        self.assertEqual(clean_name, "01_nominal_sounding_flight")
        self.assertTrue(os.path.isfile(valid_path))

    def test_health_and_research_artifact_endpoints(self):
        health = app_module.get_health()
        self.assertEqual(health["status"], "online")
        self.assertTrue(health["models_loaded"])
        self.assertTrue(health["security_headers_enabled"])

        pitch_page = app_module.serve_pitch_html()
        self.assertTrue(os.path.isfile(pitch_page.path))

        pptx_path = PROJECT_ROOT / "reports" / "Cognitive_CanSat_Pitch_Deck.pptx"
        if pptx_path.exists():  # optional: fetched by scripts/download_assets.py --deck
            pptx_resp = app_module.download_pitch_deck_pptx()
            self.assertGreater(os.path.getsize(pptx_resp.path), 100_000)
        else:
            with self.assertRaises(HTTPException) as ctx:
                app_module.download_pitch_deck_pptx()
            self.assertEqual(ctx.exception.status_code, 404)

        tex_resp = app_module.download_ieee_paper_tex()
        self.assertTrue(os.path.isfile(tex_resp.path))
        self.assertGreater(os.path.getsize(tex_resp.path), 40_000)


if __name__ == "__main__":
    unittest.main()
