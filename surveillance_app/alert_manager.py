"""
alert_manager.py — Track and log suspicious behaviour alerts.

Alerts are stored in memory (no DB required) and exposed to Streamlit
via a simple list. Deduplication prevents the same person from generating
hundreds of alerts per second.
"""

import time
from dataclasses import dataclass, field
from collections import defaultdict

ALERT_BEHAVIORS     = {"FIGHTING", "CROUCHING", "LOITERING"}
ALERT_COOLDOWN_SECS = 15    # min seconds between repeated alerts for same person+behavior
MAX_ALERTS          = 200   # rolling window kept in memory


@dataclass
class Alert:
    timestamp: float
    global_id: int
    behavior: str
    duration: float

    @property
    def time_str(self) -> str:
        t = time.localtime(self.timestamp)
        return f"{t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d}"

    @property
    def emoji(self) -> str:
        return {
            "FIGHTING":  "🔴",
            "CROUCHING": "🟡",
            "LOITERING": "🟠",
        }.get(self.behavior, "⚪")


class AlertManager:

    def __init__(self):
        self._alerts: list[Alert] = []
        # (global_id, behavior) → last alert timestamp
        self._last_alerted: dict[tuple, float] = defaultdict(float)

    def check(self, global_id: int, behavior: str, duration: float):
        """Call every frame for every person. Adds alert if warranted."""
        if behavior not in ALERT_BEHAVIORS:
            return

        key = (global_id, behavior)
        now = time.time()

        # Cooldown check
        if now - self._last_alerted[key] < ALERT_COOLDOWN_SECS:
            return

        # For loitering, only alert after enough dwell time
        if behavior == "LOITERING" and duration < 25:
            return

        self._last_alerted[key] = now
        alert = Alert(timestamp=now, global_id=global_id,
                      behavior=behavior, duration=duration)
        self._alerts.append(alert)

        # Keep rolling window
        if len(self._alerts) > MAX_ALERTS:
            self._alerts.pop(0)

    def get_recent(self, n: int = 50) -> list[Alert]:
        """Return the n most recent alerts, newest first."""
        return list(reversed(self._alerts[-n:]))

    def clear(self):
        self._alerts.clear()
        self._last_alerted.clear()

    @property
    def total_count(self) -> int:
        return len(self._alerts)
