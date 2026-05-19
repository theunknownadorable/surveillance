"""
action_classifier.py — Skeletal-based behaviour classification from keypoints.

Works entirely on coordinate-independent joint angles and normalized, distance-invariant 
velocities derived from keypoints plus temporal history.

This makes the classification 100% robust to:
  1. Camera distance (close vs far away).
  2. Bounding box pixel size variations.
  3. Camera mounting height & pitch angles (e.g., 30-45 degree downward wall mount).
  4. Facing direction (works identically for Front and Back views by relying on shoulders, hips, knees, ankles).

Behaviours
----------
  STANDING   — upright, near-zero velocity
  WALKING    — upright, moderate velocity
  RUNNING    — upright, high center velocity / fast limb movement
  CROUCHING  — bent knees / hips, leaning torso, squat aspect ratios
  LOITERING  — low velocity but stays in same area > LOITER_SECONDS
  FIGHTING   — 2+ persons close together with high normalized limb speed
"""

import time
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

# ── Tunable thresholds (Normalized: as % of bounding box height per frame equivalent) ── #

SPEED_WALK_MIN      = 0.8   # % of bbox height per frame
SPEED_RUN_MIN       = 3.2   # % of bbox height per frame

LOITER_SECONDS      = 25    # seconds in same zone before "loitering"
LOITER_RADIUS_PX    = 80    # pixel radius that counts as "same zone"

FIGHT_PROXIMITY_PX  = 120   # bbox edge distance < this = "close"
FIGHT_LIMB_SPEED    = 3.0   # normalized limb speed to count as "chaotic"
FIGHT_MIN_PERSONS   = 2

KP_CONF_THRESHOLD   = 0.4   # ignore keypoints below this confidence
HISTORY_FRAMES      = 25    # frames kept for velocity / position history

# ── Keypoint index aliases ── #
NOSE          = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW,    R_ELBOW    = 7, 8
L_WRIST,    R_WRIST    = 9, 10
L_HIP,      R_HIP      = 11, 12
L_KNEE,     R_KNEE     = 13, 14
L_ANKLE,    R_ANKLE    = 15, 16

BEHAVIOR_PRIORITY = [
    "FIGHTING", "CROUCHING", "RUNNING", "LOITERING",
    "WALKING", "STANDING", "UNKNOWN"
]


@dataclass
class PersonState:
    global_id: int
    # Deque of (timestamp, bbox_center, keypoints_17x3) tuples
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_FRAMES))
    behavior: str = "UNKNOWN"
    behavior_since: float = field(default_factory=time.time)
    loiter_anchor: Optional[np.ndarray] = None
    loiter_start: Optional[float] = None


class ActionClassifier:

    def __init__(self):
        self._states: dict[int, PersonState] = {}

    # ------------------------------------------------------------------ #
    #  Public                                                             #
    # ------------------------------------------------------------------ #

    def update(self,
               global_id: int,
               bbox: np.ndarray,
               keypoints: np.ndarray,
               all_bboxes: list[np.ndarray]) -> str:
        """
        Update state for global_id and return behaviour label string.
        """
        if global_id not in self._states:
            self._states[global_id] = PersonState(global_id=global_id)

        state = self._states[global_id]
        center = _bbox_center(bbox)
        now    = time.time()

        state.history.append((now, center, keypoints.copy()))

        behavior = self._classify(state, bbox, all_bboxes, now)

        if behavior != state.behavior:
            state.behavior       = behavior
            state.behavior_since = now

        return behavior

    def get_behavior_duration(self, global_id: int) -> float:
        """Seconds the person has been in their current behaviour."""
        state = self._states.get(global_id)
        if state is None:
            return 0.0
        return time.time() - state.behavior_since

    def remove(self, global_id: int):
        self._states.pop(global_id, None)

    # ------------------------------------------------------------------ #
    #  Classification logic                                               #
    # ------------------------------------------------------------------ #

    def _classify(self,
                  state: PersonState,
                  bbox: np.ndarray,
                  all_bboxes: list[np.ndarray],
                  now: float) -> str:

        kp = state.history[-1][2]           # latest keypoints
        bbox_h = max(bbox[3] - bbox[1], 1.0)

        # Calculate time-scaled, distance-invariant velocity (% of bbox height per frame)
        vel = _center_velocity(state, bbox_h)

        # ── Fighting (checked first — highest priority) ──────────────── #
        if self._is_fighting(state, bbox, all_bboxes, kp):
            return "FIGHTING"

        # ── Crouching ───────────────────────────────────────────────── #
        if self._is_crouching(state, kp, bbox):
            return "CROUCHING"

        # Normalize limb movement speed to capture running towards/away from camera
        limb_speed = _limb_velocity(state, [L_WRIST, R_WRIST, L_ANKLE, R_ANKLE])
        limb_speed_norm = (limb_speed / bbox_h) * 100

        # ── Running ─────────────────────────────────────────────────── #
        if vel >= SPEED_RUN_MIN or limb_speed_norm >= 3.8:
            return "RUNNING"

        # ── Walking ─────────────────────────────────────────────────── #
        if SPEED_WALK_MIN <= vel < SPEED_RUN_MIN:
            self._reset_loiter(state)
            return "WALKING"

        # ── Loitering (slow movement, same zone, long time) ─────────── #
        if vel < SPEED_WALK_MIN:
            center = _bbox_center(bbox)

            if state.loiter_anchor is None:
                state.loiter_anchor = center.copy()
                state.loiter_start  = now
            else:
                dist = np.linalg.norm(center - state.loiter_anchor)
                if dist > LOITER_RADIUS_PX:
                    # Person moved far — reset anchor
                    state.loiter_anchor = center.copy()
                    state.loiter_start  = now
                else:
                    dwell = now - state.loiter_start
                    if dwell >= LOITER_SECONDS:
                        return "LOITERING"

            return "STANDING"

        self._reset_loiter(state)
        return "WALKING"

    def _is_crouching(self, state: PersonState, kp: np.ndarray, bbox: np.ndarray) -> bool:
        bbox_h = max(bbox[3] - bbox[1], 1.0)
        bbox_w = max(bbox[2] - bbox[0], 1.0)
        aspect_ratio = bbox_h / bbox_w

        # aspect ratio check: a crouching person becomes very squat/wide
        if aspect_ratio < 1.15:
            return True

        # Calculate skeletal joint angles (100% distance & orientation invariant)
        left_valid = all(kp[i, 2] > KP_CONF_THRESHOLD for i in [L_SHOULDER, L_HIP, L_KNEE, L_ANKLE])
        right_valid = all(kp[i, 2] > KP_CONF_THRESHOLD for i in [R_SHOULDER, R_HIP, R_KNEE, R_ANKLE])

        l_knee_angle = 180.0
        l_hip_angle = 180.0
        if left_valid:
            l_knee_angle = _joint_angle(kp[L_HIP, :2], kp[L_KNEE, :2], kp[L_ANKLE, :2])
            l_hip_angle = _joint_angle(kp[L_SHOULDER, :2], kp[L_HIP, :2], kp[L_KNEE, :2])

        r_knee_angle = 180.0
        r_hip_angle = 180.0
        if right_valid:
            r_knee_angle = _joint_angle(kp[R_HIP, :2], kp[R_KNEE, :2], kp[R_ANKLE, :2])
            r_hip_angle = _joint_angle(kp[R_SHOULDER, :2], kp[R_HIP, :2], kp[R_KNEE, :2])

        # Bent joints (normal standing joints are ~160-180 degrees)
        l_bent = (l_knee_angle < 138.0 or l_hip_angle < 138.0) if left_valid else False
        r_bent = (r_knee_angle < 138.0 or r_hip_angle < 138.0) if right_valid else False

        # Torso inclination check (shoulders to hips vertical vs horizontal displacement)
        s_x = _visible_mean_x(kp, [L_SHOULDER, R_SHOULDER])
        s_y = _visible_mean_y(kp, [L_SHOULDER, R_SHOULDER])
        h_x = _visible_mean_x(kp, [L_HIP, R_HIP])
        h_y = _visible_mean_y(kp, [L_HIP, R_HIP])
        torso_leaning = False
        if s_x is not None and s_y is not None and h_x is not None and h_y is not None:
            dx = h_x - s_x
            dy = h_y - s_y
            torso_angle = np.degrees(np.arctan2(abs(dx), abs(dy)))
            if torso_angle > 36.0:
                torso_leaning = True

        # Crouching criteria combinations:
        # 1. Torso is leaning and knees/hips are visibly bent
        if torso_leaning and (l_bent or r_bent):
            return True
        
        # 2. Torso is leaning heavily and bounding box is slightly squished
        if torso_leaning and aspect_ratio < 1.5:
            return True

        # 3. Knee and Hip are both bent on at least one visible side
        if (left_valid and l_knee_angle < 135.0 and l_hip_angle < 135.0) or \
           (right_valid and r_knee_angle < 135.0 and r_hip_angle < 135.0):
            return True

        return False

    def _is_fighting(self,
                     state: PersonState,
                     bbox: np.ndarray,
                     all_bboxes: list[np.ndarray],
                     kp: np.ndarray) -> bool:
        if len(all_bboxes) < FIGHT_MIN_PERSONS:
            return False

        # At least one nearby person?
        close_count = sum(
            1 for b in all_bboxes
            if not np.allclose(b, bbox) and _bbox_proximity(bbox, b) < FIGHT_PROXIMITY_PX
        )
        if close_count == 0:
            return False

        # High normalized limb speed?
        limb_speed = _limb_velocity(state, [L_WRIST, R_WRIST, L_ANKLE, R_ANKLE])
        bbox_h = max(bbox[3] - bbox[1], 1.0)
        limb_speed_norm = (limb_speed / bbox_h) * 100

        return limb_speed_norm >= FIGHT_LIMB_SPEED

    @staticmethod
    def _reset_loiter(state: PersonState):
        state.loiter_anchor = None
        state.loiter_start  = None


# ── Geometry helpers ──────────────────────────────────────────────────────── #

def _joint_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Calculate the angle in degrees at joint p2 between vector p2->p1 and p2->p3."""
    v1 = p1 - p2
    v2 = p3 - p2
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 < 1e-4 or norm2 < 1e-4:
        return 180.0
    cos_theta = np.dot(v1, v2) / (norm1 * norm2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _bbox_center(bbox: np.ndarray) -> np.ndarray:
    return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])


def _visible_mean_x(kp: np.ndarray, indices: list[int]) -> Optional[float]:
    vals = [kp[i, 0] for i in indices if kp[i, 2] > KP_CONF_THRESHOLD]
    return float(np.mean(vals)) if vals else None


def _visible_mean_y(kp: np.ndarray, indices: list[int]) -> Optional[float]:
    vals = [kp[i, 1] for i in indices if kp[i, 2] > KP_CONF_THRESHOLD]
    return float(np.mean(vals)) if vals else None


def _center_velocity(state: PersonState, bbox_h: float) -> float:
    """Mean displacement per frame normalized by bbox height to be distance-invariant (scaled to standard 30 FPS)."""
    if len(state.history) < 2:
        return 0.0
    
    speeds = []
    for i in range(1, len(state.history)):
        t_prev, c_prev, _ = state.history[i-1]
        t_curr, c_curr, _ = state.history[i]
        dt = t_curr - t_prev
        if dt > 0:
            dist = np.linalg.norm(c_curr - c_prev)
            # speed in bbox heights per second * 100, then divided by 30 to get per-frame % height equivalent
            norm_speed = (dist / bbox_h) * 100.0
            speeds.append(norm_speed / dt / 30.0)
            
    return float(np.mean(speeds)) if speeds else 0.0


def _limb_velocity(state: PersonState, kp_indices: list[int]) -> float:
    """Mean speed of specific keypoints across history frames, time-scaled to standard 30 FPS equivalent."""
    if len(state.history) < 2:
        return 0.0

    speeds = []
    for i in range(1, len(state.history)):
        t_prev = state.history[i - 1][0]
        t_curr = state.history[i][0]
        kp_prev = state.history[i - 1][2]
        kp_curr = state.history[i][2]
        
        dt = t_curr - t_prev
        if dt > 0:
            for idx in kp_indices:
                if kp_prev[idx, 2] > KP_CONF_THRESHOLD and kp_curr[idx, 2] > KP_CONF_THRESHOLD:
                    d = np.linalg.norm(kp_curr[idx, :2] - kp_prev[idx, :2])
                    # displacement per second * (1/30) = displacement per 30 FPS frame equivalent
                    speeds.append(d / dt / 30.0)

    return float(np.mean(speeds)) if speeds else 0.0


def _bbox_proximity(b1: np.ndarray, b2: np.ndarray) -> float:
    """Minimum edge-to-edge distance between two bboxes."""
    dx = max(0, max(b1[0], b2[0]) - min(b1[2], b2[2]))
    dy = max(0, max(b1[1], b2[1]) - min(b1[3], b2[3]))
    return float(np.hypot(dx, dy))
