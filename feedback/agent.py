"""
feedback/agent.py
=================
Minimal feedback processor for Telegram callback actions.
"""

from __future__ import annotations

import json
from typing import Any


class FeedbackAgent:
    """Processes reviewer feedback and persists it in the project DB."""

    def __init__(self, db):
        self.db = db

    @staticmethod
    def _load_json_list(raw: Any) -> list:
        if raw is None:
            return []
        if isinstance(raw, list):
            return raw
        if not isinstance(raw, str) or not raw.strip():
            return []
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []

    def process_feedback(
        self,
        alert_id: int,
        feedback_type: str,
        corrected_label: str | None = None,
        reviewer: str = "system",
        notes: str | None = None,
    ) -> dict:
        """
        Save feedback and create training pairs when useful.

        feedback_type: one of correct | false_alarm | wrong_label
        """
        if feedback_type not in {"correct", "false_alarm", "wrong_label"}:
            raise ValueError(f"Unsupported feedback_type: {feedback_type}")

        if feedback_type == "wrong_label" and not corrected_label:
            raise ValueError("corrected_label is required for wrong_label feedback")

        feedback_id = self.db.insert_feedback(
            alert_id=alert_id,
            feedback_type=feedback_type,
            corrected_label=corrected_label,
            reviewer=reviewer,
            notes=notes,
        )

        alert = self.db.get_alert(alert_id)
        if not alert:
            return {
                "feedback_id": feedback_id,
                "alert_id": alert_id,
                "training_pairs_created": 0,
                "status": "feedback_saved_alert_missing",
            }

        # Derive final ground-truth label from feedback type.
        if feedback_type == "false_alarm":
            correct_label = "None"
            anomaly_score = 0
        elif feedback_type == "wrong_label":
            correct_label = corrected_label or "None"
            anomaly_score = int(alert.get("anomaly_score", 0))
        else:  # correct
            correct_label = alert.get("crime_type", "None")
            anomaly_score = int(alert.get("anomaly_score", 0))

        frame_paths = self._load_json_list(alert.get("frame_paths"))
        created = 0
        for frame_path in frame_paths:
            self.db.insert_training_pair(
                alert_id=alert_id,
                frame_path=str(frame_path),
                bboxes=[],
                correct_label=correct_label,
                anomaly_score=anomaly_score,
            )
            created += 1

        return {
            "feedback_id": feedback_id,
            "alert_id": alert_id,
            "training_pairs_created": created,
            "correct_label": correct_label,
            "status": "ok",
        }
