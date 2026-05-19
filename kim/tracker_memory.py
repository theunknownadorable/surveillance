import sqlite3
import threading
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as T
from datetime import datetime, timedelta
from collections import deque
from config import *


class ReIDExtractor:
    """Lightweight ResNet18 appearance embedding (pretrained on ImageNet).
    Works robustly for same-camera short-term ReID without extra training."""

    def __init__(self):
        weights = models.ResNet18_Weights.DEFAULT
        self.model = models.resnet18(weights=weights)
        self.model.fc = torch.nn.Identity()          # remove classifier
        self.model.eval().to(DEVICE)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((REID_IMG_SIZE[1], REID_IMG_SIZE[0])),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def extract(self, person_crop: np.ndarray):
        if person_crop.size == 0 or person_crop.shape[0] < 40 or person_crop.shape[1] < 20:
            return np.zeros(512, dtype=np.float32)
        img = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feat = self.model(tensor)
        feat = feat.cpu().numpy().flatten()
        feat = feat / (np.linalg.norm(feat) + 1e-8)
        return feat.astype(np.float32)


class PersonMemory:
    """1-hour persistent memory: ByteTrack IDs are mapped to stable Global IDs
    via deep ReID features + spatial proximity."""

    def __init__(self):
        self.conn = sqlite3.connect("person_memory.db", check_same_thread=False)
        self.lock = threading.Lock()
        self._init_db()
        self.reid = ReIDExtractor()
        self.active_map = {}          # byte_track_id -> global_id
        with self.lock:
            c = self.conn.cursor()
            c.execute("SELECT MAX(global_id) FROM persons")
            row = c.fetchone()
            self.next_id = (row[0] + 1) if (row and row[0] is not None) else 1
        self.feature_cache = {}       # global_id -> (feat_vector, last_update)

    def _init_db(self):
        with self.lock:
            c = self.conn.cursor()
            c.execute('''
                CREATE TABLE IF NOT EXISTS persons (
                    global_id INTEGER PRIMARY KEY,
                    feature BLOB,
                    last_cx REAL,
                    last_cy REAL,
                    last_seen TIMESTAMP,
                    behavior_history TEXT
                )
            ''')
            self.conn.commit()

    def cleanup(self):
        cutoff = datetime.now() - timedelta(hours=REID_MEMORY_HOURS)
        with self.lock:
            c = self.conn.cursor()
            c.execute("DELETE FROM persons WHERE last_seen < ?", (cutoff,))
            self.conn.commit()

    def register_or_update(self, byte_track_id: int, bbox, person_crop, behavior: str):
        self.cleanup()
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        # Already tracked this frame → return known global ID
        if byte_track_id in self.active_map:
            gid = self.active_map[byte_track_id]
            self._update_record(gid, cx, cy, behavior)
            return gid

        # New track: extract appearance and try to match a lost person
        feat = self.reid.extract(person_crop)
        gid = self._match(feat, cx, cy)

        if gid is None:
            # Brand new person
            gid = self.next_id
            self.next_id += 1
            with self.lock:
                c = self.conn.cursor()
                c.execute('''
                    INSERT INTO persons (global_id, feature, last_cx, last_cy, last_seen, behavior_history)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (gid, feat.tobytes(), cx, cy, datetime.now(), str([behavior])))
                self.conn.commit()
        else:
            # Re-appeared lost person → update record and EMA-smooth feature
            self._update_record(gid, cx, cy, behavior)
            if gid in self.feature_cache:
                old_feat, _ = self.feature_cache[gid]
                new_feat = 0.9 * old_feat + 0.1 * feat
                new_feat = new_feat / (np.linalg.norm(new_feat) + 1e-8)
                self.feature_cache[gid] = (new_feat, datetime.now())
                with self.lock:
                    c = self.conn.cursor()
                    c.execute("UPDATE persons SET feature=? WHERE global_id=?",
                              (new_feat.astype(np.float32).tobytes(), gid))
                    self.conn.commit()

        self.active_map[byte_track_id] = gid
        self.feature_cache[gid] = (feat, datetime.now())
        return gid

    def _match(self, feat, cx, cy):
        """Match against all lost persons from the last hour."""
        cutoff = datetime.now() - timedelta(hours=REID_MEMORY_HOURS)
        active_gids = tuple(self.active_map.values())

        with self.lock:
            c = self.conn.cursor()
            if active_gids:
                placeholders = ','.join('?' * len(active_gids))
                c.execute(f'''
                    SELECT global_id, feature, last_cx, last_cy FROM persons
                    WHERE last_seen > ? AND global_id NOT IN ({placeholders})
                ''', (cutoff, *active_gids))
            else:
                c.execute('''
                    SELECT global_id, feature, last_cx, last_cy FROM persons
                    WHERE last_seen > ?
                ''', (cutoff,))
            rows = c.fetchall()

        best_sim = REID_SIM_THRESHOLD
        best_gid = None
        for gid, db_feat_blob, last_cx, last_cy in rows:
            db_feat = np.frombuffer(db_feat_blob, dtype=np.float32)
            sim = np.dot(feat, db_feat)  # both are L2-normalized
            # Spatial proximity bonus (same camera, likely same door/area)
            dist = np.hypot(cx - last_cx, cy - last_cy)
            if dist < 100:
                sim += 0.1
            if sim > best_sim:
                best_sim = sim
                best_gid = gid
        return best_gid

    def _update_record(self, gid, cx, cy, behavior):
        with self.lock:
            c = self.conn.cursor()
            c.execute('''
                UPDATE persons
                SET last_cx=?, last_cy=?, last_seen=?, behavior_history=?
                WHERE global_id=?
            ''', (cx, cy, datetime.now(), str([behavior]), gid))
            self.conn.commit()

    def mark_lost(self, byte_track_id: int):
        if byte_track_id in self.active_map:
            del self.active_map[byte_track_id]

    def get_active_ids(self):
        return set(self.active_map.keys())