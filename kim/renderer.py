import cv2
import numpy as np

# COCO 17 keypoint skeleton (0-indexed)
SKELETON_PAIRS = [
    (15, 13), (13, 11),       # left leg
    (16, 14), (14, 12),       # right leg
    (11, 12),                 # hips
    (5, 11), (6, 12),         # torso sides
    (5, 6),                   # shoulders
    (5, 7), (6, 8),           # upper arms
    (7, 9), (8, 10),          # lower arms
    (1, 2),                   # eyes
    (0, 1), (0, 2),           # nose to eyes
    (1, 3), (2, 4),           # eyes to ears
    (3, 5), (4, 6),           # ears to shoulders
]

COLORS = {
    "STANDING": (0, 255, 0),
    "WALKING": (0, 255, 0),
    "RUNNING": (0, 200, 255),
    "CROUCHING": (0, 0, 255),
    "LOITERING": (0, 165, 255),
    "FIGHTING": (0, 0, 255),
    "UNKNOWN": (128, 128, 128),
}


def draw_frame(frame, persons, fighters=None):
    for p in persons:
        x1, y1, x2, y2 = map(int, p['bbox'])
        color = COLORS.get(p['behavior'], (128, 128, 128))

        # ── Bounding box ──
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ── Skeleton ──
        kpts = p['keypoints']
        for (i, j) in SKELETON_PAIRS:
            if kpts[i][2] > 0.3 and kpts[j][2] > 0.3:
                pt1 = (int(kpts[i][0]), int(kpts[i][1]))
                pt2 = (int(kpts[j][0]), int(kpts[j][1]))
                cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)

        # ── Keypoint dots ──
        for idx in range(17):
            if kpts[idx][2] > 0.3:
                cx, cy = int(kpts[idx][0]), int(kpts[idx][1])
                cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
                cv2.circle(frame, (cx, cy), 4, color, 1)

        # ── Label above box ──
        label = f"ID:{p['global_id']} | {p['behavior']} | {p['confidence']:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = y1 - 10 if y1 - 10 > th else y1 + th + 10
        cv2.rectangle(frame, (x1, ty - th - 5), (x1 + tw, ty + 5), color, -1)
        cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # ── Fighting alert banner ──
    if fighters:
        alert = "FIGHTING: " + ", ".join([f"ID{a}-ID{b}" for a, b in fighters])
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
        cv2.putText(frame, alert, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)

    return frame