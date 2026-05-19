"""
reid.py — Appearance-based Re-Identification using a lightweight embedding.

Strategy:
  1. Crop the person's bounding box from the frame.
  2. Compute a colour-histogram + HOG hybrid embedding (no GPU needed,
     runs fast, good enough for a single-camera indoor scene).
  3. On each new ByteTrack ID, compare against all embeddings stored in
     the last MEMORY_SECONDS seconds.
  4. If cosine similarity > SIMILARITY_THRESHOLD → same person → restore
     their global_id so label stays consistent.

Note: If torchreid / OSNet is available it is used instead for better
accuracy. The code tries OSNet first and falls back to the histogram method
so the app always works even without a GPU.
"""

import time
import logging
import numpy as np
import cv2
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)

MEMORY_SECONDS     = 3600   # 1 hour
SIMILARITY_THRESHOLD = 0.72


# ── Try to load OSNet (torchreid) for better embeddings ──────────────────── #
_osnet = None

def _try_load_osnet():
    global _osnet
    try:
        import torchreid
        import torch
        _osnet = torchreid.models.build_model(
            name="osnet_x0_25",
            num_classes=1000,
            pretrained=True,
        )
        _osnet.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _osnet = _osnet.to(device)
        _osnet._device = device
        logger.info("OSNet Re-ID model loaded (better accuracy).")
    except Exception as e:
        logger.info(f"OSNet not available ({e}). Using histogram Re-ID fallback.")
        _osnet = None

_try_load_osnet()


# ── Embedding functions ───────────────────────────────────────────────────── #

def _osnet_embedding(crop: np.ndarray) -> np.ndarray:
    """Return 512-d L2-normalised embedding via OSNet."""
    import torch
    import torchvision.transforms as T

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(crop).unsqueeze(0).to(_osnet._device)
    with torch.no_grad():
        feat = _osnet(tensor)
    feat = feat.cpu().numpy().flatten()
    feat /= (np.linalg.norm(feat) + 1e-6)
    return feat


def _histogram_embedding(crop: np.ndarray) -> np.ndarray:
    """
    Colour histogram in HSV space (fast, no GPU).
    Bins: H=16, S=8, V=4  → 512-d vector, matches OSNet dim for easy swap.
    """
    if crop is None or crop.size == 0:
        return np.zeros(512, dtype=float)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

    # HOG on grayscale crop for texture/shape info
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 128))
    hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
    hog_feat = hog.compute(resized).flatten()[:464]   # truncate to fit 512

    feat = np.concatenate([h_hist, s_hist, v_hist, hog_feat])
    feat = feat[:512]
    # pad if shorter
    if len(feat) < 512:
        feat = np.pad(feat, (0, 512 - len(feat)))

    norm = np.linalg.norm(feat)
    feat = feat / (norm + 1e-6)
    return feat.astype(np.float32)


def compute_embedding(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Crop bbox from frame and return embedding."""
    x1, y1, x2, y2 = map(int, bbox)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return np.zeros(512, dtype=float)

    crop = frame[y1:y2, x1:x2]

    if _osnet is not None:
        try:
            return _osnet_embedding(crop)
        except Exception:
            pass
    return _histogram_embedding(crop)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


# ── PersonMemory ─────────────────────────────────────────────────────────── #

class PersonRecord:
    __slots__ = ("global_id", "embeddings", "last_seen", "behavior_history",
                 "first_seen", "bbox_history")

    def __init__(self, global_id: int, embedding: np.ndarray):
        self.global_id       = global_id
        self.embeddings      = [embedding]   # rolling list, max 10
        self.last_seen       = time.time()
        self.first_seen      = time.time()
        self.behavior_history: list[str] = []
        self.bbox_history: list[np.ndarray] = []

    def update(self, embedding: np.ndarray, behavior: str, bbox: np.ndarray):
        self.last_seen = time.time()
        self.embeddings.append(embedding)
        if len(self.embeddings) > 10:
            self.embeddings.pop(0)
        self.behavior_history.append(behavior)
        if len(self.behavior_history) > 200:
            self.behavior_history.pop(0)
        self.bbox_history.append(bbox)
        if len(self.bbox_history) > 300:
            self.bbox_history.pop(0)

    @property
    def mean_embedding(self) -> np.ndarray:
        arr = np.array(self.embeddings)
        mean = arr.mean(axis=0)
        mean /= (np.linalg.norm(mean) + 1e-6)
        return mean


class ReIDMemory:
    """
    Maps ByteTrack track_id → stable global_id.
    Persists identity for MEMORY_SECONDS after a person leaves frame.
    """

    def __init__(self):
        self._next_global_id = 1
        # track_id  → global_id  (active in current session)
        self._track_to_global: dict[int, int] = {}
        # global_id → PersonRecord
        self._records: dict[int, PersonRecord] = {}
        # Cleanup runs every N frames
        self._cleanup_counter = 0

    # ------------------------------------------------------------------ #

    def assign(self,
               track_id: int,
               embedding: np.ndarray,
               behavior: str,
               bbox: np.ndarray) -> int:
        """
        Given a ByteTrack track_id and current embedding, return the
        persistent global_id for this person.
        """
        # Already seen this track in current session
        if track_id in self._track_to_global:
            gid = self._track_to_global[track_id]
            if gid in self._records:
                self._records[gid].update(embedding, behavior, bbox)
            return gid

        # New track_id → try to match against memory
        gid = self._match_or_create(embedding)
        self._track_to_global[track_id] = gid
        self._records[gid].update(embedding, behavior, bbox)
        return gid

    def get_record(self, global_id: int) -> Optional[PersonRecord]:
        return self._records.get(global_id)

    def all_records(self) -> dict[int, PersonRecord]:
        return dict(self._records)

    def cleanup(self):
        """Remove records older than MEMORY_SECONDS."""
        self._cleanup_counter += 1
        if self._cleanup_counter < 300:   # every ~300 frames
            return
        self._cleanup_counter = 0

        now = time.time()
        expired = [gid for gid, rec in self._records.items()
                   if now - rec.last_seen > MEMORY_SECONDS]
        for gid in expired:
            del self._records[gid]

        # Also clean stale track→global mappings
        active_gids = set(self._records.keys())
        self._track_to_global = {
            tid: gid for tid, gid in self._track_to_global.items()
            if gid in active_gids
        }

    # ------------------------------------------------------------------ #

    def _match_or_create(self, embedding: np.ndarray) -> int:
        """Find best matching record or create a new one."""
        best_gid   = None
        best_score = 0.0
        now        = time.time()

        for gid, rec in self._records.items():
            # Only consider records seen in the last MEMORY_SECONDS
            if now - rec.last_seen > MEMORY_SECONDS:
                continue
            score = cosine_similarity(embedding, rec.mean_embedding)
            if score > best_score:
                best_score = score
                best_gid   = gid

        if best_score >= SIMILARITY_THRESHOLD and best_gid is not None:
            logger.debug(f"Re-ID match: global_id={best_gid} score={best_score:.3f}")
            return best_gid

        # Create new record
        gid = self._next_global_id
        self._next_global_id += 1
        self._records[gid] = PersonRecord(gid, embedding)
        return gid
