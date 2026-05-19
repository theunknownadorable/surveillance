import os

# ── Camera ──
RTSP_URL = os.getenv("RTSP_URL", "rtsp://admin:Mahi%237078@192.168.1.64:554/Streaming/Channels/102")
# Use 101 for main stream (high res), 102 for sub-stream (faster)

# ── YOLO11 Pose ──
YOLO_MODEL = "yolo11n-pose.pt"   # n/s/m/x — n is fastest, x is most accurate
YOLO_CONF = 0.5
YOLO_IOU = 0.45
TRACKER = "bytetrack.yaml"
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"
# DEVICE = "cuda"  # change to "cpu" if no GPU

# ── ReID & 1-Hour Memory ──
REID_IMG_SIZE = (128, 256)       # (W, H) for person crop
REID_SIM_THRESHOLD = 0.75        # cosine similarity (0–1)
REID_MEMORY_HOURS = 1

# ── Behavior Thresholds ──
LOITERING_TIME_SEC = 300         # 5 minutes
LOITERING_RADIUS_PX = 50         # pixels
CROUCHING_TORSO_ANGLE = 50       # degrees from vertical
STANDING_VELOCITY_THRESH = 0.5   # px/sec
WALKING_VELOCITY_MAX = 6.0
RUNNING_VELOCITY_MIN = 6.0
FIGHT_PROXIMITY_PX = 80          # centroid distance
FIGHT_ACCEL_THRESH = 15.0

# ── System ──
MAX_QUEUE_SIZE = 3               # keep latency low; drop old frames if full