import numpy as np
from collections import defaultdict, deque
from config import *


class BehaviorAnalyzer:
    """Rule-based behavior engine using only body keypoints.
    Orientation-agnostic: works for front view, back view, and side view."""

    def __init__(self, loiter_time=None, loiter_radius=None, fight_dist=None):
        self.loiter_time = loiter_time if loiter_time is not None else LOITERING_TIME_SEC
        self.loiter_radius = loiter_radius if loiter_radius is not None else LOITERING_RADIUS_PX
        self.fight_dist = fight_dist if fight_dist is not None else FIGHT_PROXIMITY_PX

        self.history = defaultdict(lambda: {
            'positions': deque(maxlen=30),      # (cx, cy, timestamp)
            'keypoints': deque(maxlen=30),
            'loiter_start': None,
            'loiter_center': None,
            'standing_height': None,
        })

    def analyze(self, global_id, bbox, keypoints, timestamp):
        """Returns: (behavior_name, confidence, velocity, torso_angle, height_ratio)"""
        hist = self.history[global_id]
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        hist['positions'].append((cx, cy, timestamp))
        hist['keypoints'].append(keypoints)

        # ── Velocity (px/sec) ──
        velocity = 0.0
        if len(hist['positions']) >= 2:
            x_prev, y_prev, t_prev = hist['positions'][-2]
            dt = timestamp - t_prev
            if dt > 0:
                velocity = np.hypot(cx - x_prev, cy - y_prev) / dt

        # ── Standing height reference ──
        head_y = None
        # Back view: nose/eyes invisible → fallback to ears, then shoulders
        for idx in [0, 3, 4, 1, 2, 5, 6]:
            if keypoints[idx][2] > 0.3:
                head_y = keypoints[idx][1]
                break
        ankle_y = None
        for idx in [15, 16]:
            if keypoints[idx][2] > 0.3:
                ankle_y = keypoints[idx][1]
                break

        height_px = abs(head_y - ankle_y) if (head_y and ankle_y) else (y2 - y1)
        if hist['standing_height'] is None and height_px > 50:
            hist['standing_height'] = height_px

        # ── Torso angle (shoulder-mid to hip-mid) ──
        ls = self._kp(keypoints, 5)
        rs = self._kp(keypoints, 6)
        lh = self._kp(keypoints, 11)
        rh = self._kp(keypoints, 12)

        torso_angle = 90.0
        if ls is not None and rs is not None and lh is not None and rh is not None:
            shoulder_y = (ls[1] + rs[1]) / 2.0
            hip_y = (lh[1] + rh[1]) / 2.0
            shoulder_x = (ls[0] + rs[0]) / 2.0
            hip_x = (lh[0] + rh[0]) / 2.0
            dx = hip_x - shoulder_x
            dy = hip_y - shoulder_y
            torso_angle = np.degrees(np.arctan2(abs(dx), abs(dy)))

        # ── Classification ──
        behavior = "UNKNOWN"
        confidence = 0.5

        height_ratio = height_px / (hist['standing_height'] + 1e-6) if hist['standing_height'] else 1.0

        # Crouching: torso leaning far forward OR height collapsed significantly
        if torso_angle > CROUCHING_TORSO_ANGLE or height_ratio < 0.65:
            behavior = "CROUCHING"
            confidence = 0.88
        else:
            if velocity < STANDING_VELOCITY_THRESH:
                behavior = "STANDING"
                confidence = 0.92
            elif velocity < WALKING_VELOCITY_MAX:
                behavior = "WALKING"
                confidence = min(0.95, 0.65 + velocity * 0.05)
            else:
                behavior = "RUNNING"
                confidence = min(0.95, 0.75 + velocity * 0.02)

        # ── Loitering override ──
        if behavior in ["STANDING", "WALKING"] and velocity < 0.5:
            if hist['loiter_start'] is None:
                hist['loiter_start'] = timestamp
                hist['loiter_center'] = (cx, cy)
            else:
                center = hist['loiter_center']
                if center and np.hypot(cx - center[0], cy - center[1]) < self.loiter_radius:
                    elapsed = timestamp - hist['loiter_start']
                    if elapsed > self.loiter_time:
                        behavior = "LOITERING"
                        confidence = min(0.9, 0.5 + elapsed / 600.0)
                else:
                    hist['loiter_start'] = timestamp
                    hist['loiter_center'] = (cx, cy)
        else:
            hist['loiter_start'] = None
            hist['loiter_center'] = None

        return behavior, confidence, velocity, torso_angle, height_ratio

    def detect_fighting(self, persons):
        """Multi-person spatial + kinematic fighting heuristic."""
        fighters = []
        n = len(persons)
        for i in range(n):
            for j in range(i + 1, n):
                p1, p2 = persons[i], persons[j]
                c1 = ((p1['bbox'][0] + p1['bbox'][2]) / 2, (p1['bbox'][1] + p1['bbox'][3]) / 2)
                c2 = ((p2['bbox'][0] + p2['bbox'][2]) / 2, (p2['bbox'][1] + p2['bbox'][3]) / 2)
                dist = np.hypot(c1[0] - c2[0], c1[1] - c2[1])

                if dist < self.fight_dist:
                    v1 = p1.get('velocity', 0)
                    v2 = p2.get('velocity', 0)

                    # Skeleton intertwine check
                    k1, k2 = p1['keypoints'], p2['keypoints']
                    close_kpts = 0
                    for ki in range(17):
                        for kj in range(17):
                            if k1[ki][2] > 0.3 and k2[kj][2] > 0.3:
                                d = np.hypot(k1[ki][0] - k2[kj][0], k1[ki][1] - k2[kj][1])
                                if d < 30:
                                    close_kpts += 1

                    if (v1 > 2.5 and v2 > 2.5) or close_kpts >= 3:
                        fighters.append((p1['global_id'], p2['global_id']))
        return fighters

    @staticmethod
    def _kp(kpts, idx):
        if kpts[idx][2] < 0.3:
            return None
        return kpts[idx][:2]