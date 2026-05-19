"""
renderer.py — Draw bounding boxes, skeletons, ID labels, and behavior overlays.

All drawing is done on a copy of the BGR frame using OpenCV.
Skeleton lines are only drawn when BOTH endpoint keypoints are confident.
Face keypoints are drawn but skipped gracefully when invisible (back-facing).
"""

import cv2
import numpy as np
from action_classifier import KP_CONF_THRESHOLD
from detector import SKELETON_CONNECTIONS

# ── Behaviour → colour (BGR) ─────────────────────────────────────────────── #
BEHAVIOR_COLORS = {
    "WALKING":   (50,  205,  50),    # green
    "RUNNING":   (255, 140,   0),    # blue-ish orange
    "STANDING":  (200, 200, 200),    # light grey
    "CROUCHING": (0,   215, 255),    # yellow
    "LOITERING": (0,   140, 255),    # orange
    "FIGHTING":  (0,     0, 255),    # red
    "UNKNOWN":   (128, 128, 128),    # grey
}

SKELETON_COLOR     = (0, 255, 180)   # cyan-green
KEYPOINT_COLOR     = (255, 255, 255) # white dots
KEYPOINT_RADIUS    = 4
LIMB_THICKNESS     = 2
BOX_THICKNESS      = 2
LABEL_FONT         = cv2.FONT_HERSHEY_DUPLEX
LABEL_SCALE        = 0.55
LABEL_THICKNESS    = 1

# Alert flash — red tint on frame when fighting detected
ALERT_BEHAVIORS    = {"FIGHTING", "CROUCHING"}


def draw_frame(frame: np.ndarray,
               persons: list,          # list of TrackedPerson with global_id set
               behaviors: dict,        # global_id → behavior str
               durations: dict,        # global_id → seconds float
               show_skeleton: bool = True,
               show_ids: bool = True) -> np.ndarray:
    """
    Render all persons onto a copy of frame and return the annotated image.
    """
    out = frame.copy()

    # Collect fighting persons for overlay tint
    fighting = any(b == "FIGHTING" for b in behaviors.values())

    if fighting:
        _flash_overlay(out, color=(0, 0, 80), alpha=0.25)

    all_bboxes = [p.bbox for p in persons]

    for person in persons:
        gid      = person.global_id or person.track_id
        behavior = behaviors.get(gid, "UNKNOWN")
        duration = durations.get(gid, 0.0)
        color    = BEHAVIOR_COLORS.get(behavior, BEHAVIOR_COLORS["UNKNOWN"])
        kp       = person.keypoints     # (17,3)
        bbox     = person.bbox.astype(int)

        # Bounding box
        cv2.rectangle(out, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                      color, BOX_THICKNESS)

        # Skeleton
        if show_skeleton:
            _draw_skeleton(out, kp)

        # Label
        if show_ids:
            _draw_label(out, bbox, gid, behavior, duration, color)

    # Info bar
    _draw_info_bar(out, len(persons))

    return out


# ── Sub-routines ─────────────────────────────────────────────────────────── #

def _draw_skeleton(frame: np.ndarray, kp: np.ndarray):
    """Draw keypoint dots and limb lines — only where confidence is sufficient."""
    # Limb connections
    for (a, b) in SKELETON_CONNECTIONS:
        if kp[a, 2] > KP_CONF_THRESHOLD and kp[b, 2] > KP_CONF_THRESHOLD:
            pt_a = (int(kp[a, 0]), int(kp[a, 1]))
            pt_b = (int(kp[b, 0]), int(kp[b, 1]))
            cv2.line(frame, pt_a, pt_b, SKELETON_COLOR, LIMB_THICKNESS,
                     lineType=cv2.LINE_AA)

    # Keypoint dots
    for i in range(17):
        if kp[i, 2] > KP_CONF_THRESHOLD:
            cx, cy = int(kp[i, 0]), int(kp[i, 1])
            cv2.circle(frame, (cx, cy), KEYPOINT_RADIUS, KEYPOINT_COLOR, -1,
                       lineType=cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), KEYPOINT_RADIUS + 1, SKELETON_COLOR, 1,
                       lineType=cv2.LINE_AA)


def _draw_label(frame: np.ndarray,
                bbox: np.ndarray,
                global_id: int,
                behavior: str,
                duration: float,
                color: tuple):
    """Draw ID + behavior label above the bounding box."""
    mins = int(duration // 60)
    secs = int(duration % 60)
    if mins > 0:
        dur_str = f"{mins}m{secs:02d}s"
    else:
        dur_str = f"{secs}s"

    text = f"ID:{global_id}  {behavior}  {dur_str}"

    (tw, th), baseline = cv2.getTextSize(text, LABEL_FONT, LABEL_SCALE, LABEL_THICKNESS)

    x1, y1 = bbox[0], bbox[1]
    label_y = max(y1 - 8, th + 8)

    # Background pill
    cv2.rectangle(frame,
                  (x1, label_y - th - 6),
                  (x1 + tw + 10, label_y + baseline - 2),
                  color, -1)

    # Text (dark for visibility)
    text_color = (0, 0, 0) if _is_light(color) else (255, 255, 255)
    cv2.putText(frame, text,
                (x1 + 5, label_y - 2),
                LABEL_FONT, LABEL_SCALE, text_color, LABEL_THICKNESS,
                lineType=cv2.LINE_AA)


def _draw_info_bar(frame: np.ndarray, person_count: int):
    """Small info strip at top-left."""
    text = f"Persons detected: {person_count}"
    cv2.rectangle(frame, (0, 0), (250, 28), (20, 20, 20), -1)
    cv2.putText(frame, text, (6, 20), LABEL_FONT, 0.55,
                (200, 230, 200), 1, lineType=cv2.LINE_AA)


def _flash_overlay(frame: np.ndarray, color: tuple, alpha: float):
    """Blend a solid colour overlay — used for fight alert."""
    overlay = frame.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def _is_light(bgr: tuple) -> bool:
    """True if colour is light enough to need dark text."""
    b, g, r = bgr
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return luminance > 140
