"""
detector.py — YOLOv8x-pose detection + ByteTrack tracking.

Returns per-frame list of TrackedPerson objects containing:
  - track_id  (stable across frames)
  - bbox       (x1,y1,x2,y2)
  - keypoints  (17,3) array → [x, y, conf]
  - conf       detection confidence
"""

import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy import so app doesn't crash if ultralytics not yet installed
try:
    from ultralytics import YOLO
    import torch
    ULTRALYTICS_OK = True
except ImportError:
    ULTRALYTICS_OK = False
    logger.error("ultralytics not installed. Run: pip install ultralytics")


# COCO 17 keypoint names — index matches array position
KEYPOINT_NAMES = [
    "nose",          # 0
    "left_eye",      # 1
    "right_eye",     # 2
    "left_ear",      # 3
    "right_ear",     # 4
    "left_shoulder", # 5
    "right_shoulder",# 6
    "left_elbow",    # 7
    "right_elbow",   # 8
    "left_wrist",    # 9
    "right_wrist",   # 10
    "left_hip",      # 11
    "right_hip",     # 12
    "left_knee",     # 13
    "right_knee",    # 14
    "left_ankle",    # 15
    "right_ankle",   # 16
]

# Skeleton limb connections for drawing
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2),         # nose → eyes
    (1, 3), (2, 4),         # eyes → ears
    (5, 6),                 # shoulder ↔ shoulder
    (5, 7), (7, 9),         # left arm
    (6, 8), (8, 10),        # right arm
    (5, 11), (6, 12),       # torso sides
    (11, 12),               # hip ↔ hip
    (11, 13), (13, 15),     # left leg
    (12, 14), (14, 16),     # right leg
]


@dataclass
class TrackedPerson:
    track_id: int                        # ByteTrack ID (per-session)
    global_id: Optional[int]            # Re-ID assigned global ID
    bbox: np.ndarray                    # (4,) [x1,y1,x2,y2]
    keypoints: np.ndarray               # (17,3) [x,y,conf]
    conf: float                         # detection confidence
    frame_id: int


class PoseDetector:
    """
    Wraps YOLOv8x-pose with ByteTrack.
    Model is downloaded automatically on first use (~140 MB).
    """

    MODEL_NAME = "yolov8x-pose.pt"      # best accuracy; swap to yolov8n-pose.pt for speed

    def __init__(self, model_name: str = "yolov8n-pose.pt", conf_threshold: float = 0.4, device: str = "auto"):
        if not ULTRALYTICS_OK:
            raise RuntimeError("ultralytics package required.")

        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.conf_threshold = conf_threshold
        self._model = None

        logger.info(f"PoseDetector init — model={model_name}, device={device}, conf={conf_threshold}")

    def load(self):
        """Download / load model. Call once before first detect()."""
        logger.info(f"Loading {self.model_name} …")
        self._model = YOLO(self.model_name)
        self._model.to(self.device)
        logger.info("Model ready.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def detect(self, frame: np.ndarray, frame_id: int) -> list[TrackedPerson]:
        """
        Run detection + tracking on a BGR frame.
        Returns list of TrackedPerson (may be empty).
        """
        if self._model is None:
            raise RuntimeError("Call load() before detect().")

        results = self._model.track(
            frame,
            persist=True,           # keeps ByteTrack state between calls
            tracker="bytetrack.yaml",
            conf=self.conf_threshold,
            iou=0.5,
            verbose=False,
            device=self.device,
        )

        persons: list[TrackedPerson] = []

        if not results or results[0] is None:
            return persons

        result = results[0]

        # No detections
        if result.boxes is None or len(result.boxes) == 0:
            return persons

        boxes     = result.boxes
        keypoints_data = result.keypoints  # may be None if model didn't find any

        n = len(boxes)

        for i in range(n):
            # ── bounding box ───────────────────────────────────────────
            box  = boxes[i]
            bbox = box.xyxy[0].cpu().numpy().astype(float)   # [x1,y1,x2,y2]
            conf = float(box.conf[0].cpu())

            # track id — may be None if tracker lost it this frame
            tid = int(box.id[0].cpu()) if box.id is not None else -1

            # ── keypoints ──────────────────────────────────────────────
            if keypoints_data is not None and i < len(keypoints_data.data):
                kp = keypoints_data.data[i].cpu().numpy()   # (17,3)
            else:
                kp = np.zeros((17, 3), dtype=float)

            persons.append(TrackedPerson(
                track_id=tid,
                global_id=None,         # filled in by reid.py
                bbox=bbox,
                keypoints=kp,
                conf=conf,
                frame_id=frame_id,
            ))

        return persons
