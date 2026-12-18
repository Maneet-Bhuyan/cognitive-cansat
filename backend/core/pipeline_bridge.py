"""
Minimal telemetry pipeline bridge.

The original project optionally streamed telemetry to an external broker.
This lightweight bridge keeps the same interface used by ``backend/app.py``
and the dashboard, but never opens network connections. Packets are counted
and discarded, so Mission Control works identically with no extra services.
"""

import os
import threading
from typing import Any, Dict, Optional


class PipelineBridge:
    """No-op bridge that tracks counters and exposes the status shape the HUD expects."""

    def __init__(
        self,
        broker: Optional[str] = None,
        telemetry_topic: str = "cansat.telemetry.raw",
        events_topic: str = "cansat.telemetry.events",
        queue_size: int = 5000,
        enabled: bool = True,
    ):
        self.broker = broker or os.environ.get("CANSAT_KAFKA_BROKER", "localhost:19092")
        self.telemetry_topic = telemetry_topic
        self.events_topic = events_topic
        self.queue_size = queue_size
        self.enabled = enabled
        self._lock = threading.Lock()
        self.packets_queued = 0
        self.packets_sent = 0
        self.packets_dropped = 0
        self.events_sent = 0
        self.errors = 0
        self.last_error: Optional[str] = None
        self.last_sent_timestamp: Optional[float] = None

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def publish_telemetry(self, data: Dict[str, Any], mission_id: str = "MISSION_ALPHA_01") -> bool:
        with self._lock:
            if not self.enabled:
                self.packets_dropped += 1
                return False
            self.packets_queued += 1
            return True

    def publish_event(
        self,
        event_type: str,
        severity: str = "INFO",
        description: str = "",
        metric_value: Optional[float] = None,
        mission_id: str = "MISSION_ALPHA_01",
    ) -> bool:
        with self._lock:
            if not self.enabled:
                return False
            self.events_sent += 1
            return True

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "connected": False,
            "broker": self.broker,
            "telemetry_topic": self.telemetry_topic,
            "events_topic": self.events_topic,
            "queue_size": 0,
            "packets_queued": self.packets_queued,
            "packets_sent": self.packets_sent,
            "packets_dropped": self.packets_dropped,
            "errors": self.errors,
            "last_error": self.last_error,
            "last_sent_timestamp": self.last_sent_timestamp,
            "kafka_available": False,
        }

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reconfigure(self, broker: Optional[str] = None, enabled: Optional[bool] = None) -> None:
        if broker:
            self.broker = broker
        if enabled is not None:
            self.enabled = bool(enabled)


_pipeline_bridge_instance: Optional[PipelineBridge] = None


def get_pipeline_bridge() -> PipelineBridge:
    global _pipeline_bridge_instance
    if _pipeline_bridge_instance is None:
        _pipeline_bridge_instance = PipelineBridge()
        _pipeline_bridge_instance.start()
    return _pipeline_bridge_instance
