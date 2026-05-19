import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
import mediapipe as mp
from ultralytics import YOLO
from torchvision import models, transforms

from alerts import check_and_trigger_alert


# ==========================================
# POSE EXTRACTOR & MODEL ARCHITECTURE
# ==========================================

def normalize_keypoints(keypoints):
    # keypoints: np.ndarray of shape (66,)
    if np.all(keypoints == 0):
        return keypoints
    
    xs = keypoints[0::2]
    ys = keypoints[1::2]
    
    # Translate hips to (0, 0) if detected, otherwise translate mean to (0, 0)
    # Hips are landmark 23 (left hip) and 24 (right hip)
    if xs[23] != 0 and xs[24] != 0:
        origin_x = (xs[23] + xs[24]) / 2.0
        origin_y = (ys[23] + ys[24]) / 2.0
    else:
        # Fallback to mean of non-zero landmarks
        non_zero = (xs != 0) | (ys != 0)
        if not np.any(non_zero):
            return keypoints
        origin_x = np.mean(xs[non_zero])
        origin_y = np.mean(ys[non_zero])
        
    shifted_xs = np.where(xs != 0, xs - origin_x, 0.0)
    shifted_ys = np.where(ys != 0, ys - origin_y, 0.0)
    
    # Scale coordinates so that the bounding box fits in [-0.5, 0.5]
    valid_xs = shifted_xs[shifted_xs != 0]
    valid_ys = shifted_ys[shifted_ys != 0]
    
    if len(valid_xs) > 0 and len(valid_ys) > 0:
        min_x, max_x = np.min(valid_xs), np.max(valid_xs)
        min_y, max_y = np.min(valid_ys), np.max(valid_ys)
        scale = max(max_x - min_x, max_y - min_y, 1e-8)
        
        normalized_xs = shifted_xs / scale
        normalized_ys = shifted_ys / scale
    else:
        normalized_xs = shifted_xs
        normalized_ys = shifted_ys
        
    norm_kps = np.zeros(66)
    norm_kps[0::2] = normalized_xs
    norm_kps[1::2] = normalized_ys
    return norm_kps


class PoseExtractor:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(static_image_mode=False)

    def extract(self, frame):
        result = self.pose.process(frame)
        if result.pose_landmarks:
            keypoints = []
            for lm in result.pose_landmarks.landmark:
                keypoints.extend([lm.x, lm.y])
            kps = np.array(keypoints)  # 66 values
            return normalize_keypoints(kps)
        else:
            return np.zeros(66)

class PoseLSTM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=66,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]  # last frame
        return self.fc(out)


@st.cache_resource
def load_reid_model(device: torch.device):
    reid_model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    reid_model.classifier = nn.Identity()  # Strip classifier to get 576-d feature vector
    reid_model.to(device)
    reid_model.eval()
    
    reid_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 64)),  # Standard Re-ID size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return reid_model, reid_transform


class ReIDDatabase:
    def __init__(self, threshold: float = 0.75, max_age_seconds: float = 3600.0):
        self.threshold = threshold
        self.max_age_seconds = max_age_seconds
        self.db = {}  # global_id -> {"embedding": np.ndarray, "last_seen": float}
        self.yolo_to_global = {}  # yolo_track_id -> global_id
        self.next_global_id = 1

    def clean_expired(self):
        current_time = time.time()
        expired_ids = [
            gid for gid, data in self.db.items()
            if current_time - data["last_seen"] > self.max_age_seconds
        ]
        for gid in expired_ids:
            del self.db[gid]
        self.yolo_to_global = {yid: g for yid, g in self.yolo_to_global.items() if g in self.db}

    def get_global_id(self, yolo_track_id: int, crop_emb: np.ndarray) -> int:
        self.clean_expired()
        current_time = time.time()

        if yolo_track_id in self.yolo_to_global:
            gid = self.yolo_to_global[yolo_track_id]
            if gid in self.db:
                self.db[gid]["last_seen"] = current_time
                self.db[gid]["embedding"] = 0.9 * self.db[gid]["embedding"] + 0.1 * crop_emb
                self.db[gid]["embedding"] /= np.linalg.norm(self.db[gid]["embedding"]) + 1e-8
            return gid

        best_gid = None
        best_sim = -1.0

        for gid, data in self.db.items():
            db_emb = data["embedding"]
            sim = np.dot(db_emb, crop_emb) / (np.linalg.norm(db_emb) * np.linalg.norm(crop_emb) + 1e-8)
            if sim > best_sim:
                best_sim = sim
                best_gid = gid

        if best_sim >= self.threshold:
            self.yolo_to_global[yolo_track_id] = best_gid
            self.db[best_gid]["last_seen"] = current_time
            self.db[best_gid]["embedding"] = 0.9 * self.db[best_gid]["embedding"] + 0.1 * crop_emb
            self.db[best_gid]["embedding"] /= np.linalg.norm(self.db[best_gid]["embedding"]) + 1e-8
            return best_gid
        else:
            new_gid = self.next_global_id
            self.next_global_id += 1
            self.db[new_gid] = {
                "embedding": crop_emb / (np.linalg.norm(crop_emb) + 1e-8),
                "last_seen": current_time
            }
            self.yolo_to_global[yolo_track_id] = new_gid
            return new_gid


def extract_reid_embedding(crop: np.ndarray, model, transform, device) -> np.ndarray:
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = transform(crop_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(tensor)
        emb = emb.squeeze().cpu().numpy()
    return emb


@st.cache_resource
def load_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[nn.Module, List[str]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classes = checkpoint.get("classes")

    if not classes or not isinstance(classes, list):
        raise RuntimeError("Checkpoint is missing valid 'classes'.")

    model = PoseLSTM(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes


@st.cache_resource
def load_yolo_model() -> YOLO:
    return YOLO("yolov8n.pt")


# ==========================================
# THREADED RTSP SOURCE
# ==========================================

class ThreadedRTSPSource:
    """
    Reads frames from an RTSP stream in a background thread to avoid lag.
    """
    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url
        self.cap = cv2.VideoCapture(rtsp_url)
        self.frame: Optional[np.ndarray] = None
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, args=(), daemon=True)

    def start(self):
        self.thread.start()
        return self

    def update(self):
        while True:
            if self.stopped:
                self.cap.release()
                return

            if not self.cap.isOpened():
                # Try to reconnect
                self.cap = cv2.VideoCapture(self.rtsp_url)
                time.sleep(2)
                continue

            ret, frame = self.cap.read()
            if not ret:
                # Potential disconnect or end of stream
                time.sleep(0.1)
                continue

            with self.lock:
                self.frame = frame

    def read(self) -> Optional[np.ndarray]:
        with self.lock:
            return self.frame

    def stop(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


# ==========================================
# MAIN APP
# ==========================================

def main():
    st.set_page_config(page_title="CCTV RTSP Action Classifier", layout="wide")
    
    st.title("📹 CCTV RTSP Live Analysis")
    st.markdown("""
    Monitor your CCTV feed in real-time with automatic posture and action detection.
    """)

    # Sidebar parameters
    st.sidebar.header("Connection Settings")
    default_url = "rtsp://admin:Mahi%237078@192.168.1.64:554/Streaming/Channels/102"
    rtsp_url = st.sidebar.text_input("RTSP URL", value=default_url)
    
    st.sidebar.header("Model Settings")
    default_model_path = str(Path("models") / "best_model.pt")
    model_path = st.sidebar.text_input("Model path", value=default_model_path)
    threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.01)
    
    st.sidebar.header("YOLO Settings")
    enable_yolo = st.sidebar.toggle("Enable YOLO Person Detection (Bounding Boxes)", value=True)
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(model_path).exists():
        st.error(f"Model not found at {model_path}. Please train a model first.")
        st.stop()

    try:
        model, classes = load_checkpoint(model_path, device)
        reid_model, reid_transform = load_reid_model(device)
        pose_extractor = PoseExtractor()
        seq_len = 20  # Sequence length expected by PoseLSTM
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

    st.sidebar.success(f"Device: {device} | Classes: {len(classes)}")

    yolo_model = None
    if enable_yolo:
        try:
            yolo_model = load_yolo_model()
            st.sidebar.success("YOLO Model loaded.")
        except Exception as e:
            st.sidebar.error(f"Error loading YOLO: {e}")
            enable_yolo = False

    # Layout
    col_video, col_results = st.columns([2, 1])
    
    with col_video:
        video_placeholder = st.empty()
    
    with col_results:
        st.subheader("Live Prediction")
        pred_text = st.empty()
        probs_chart = st.empty()
        st.divider()
        st.caption("Status: Detecting...")

    # Start button
    if st.button("Start Feed"):
        source = ThreadedRTSPSource(rtsp_url).start()
        
        # Re-ID database
        reid_db = ReIDDatabase(threshold=0.75)
        
        # Keypoint buffers and predictions per global ID
        track_buffers = {}
        last_predictions = {}
        
        # Legacy buffers
        frame_buffer: Deque[np.ndarray] = deque(maxlen=seq_len)
        legacy_last_prediction = ("Waiting for frames...", 0.0, [0.0] * len(classes))
        
        try:
            frame_count = 0
            while True:
                frame = source.read()
                if frame is None:
                    video_placeholder.info("Connecting to RTSP stream...")
                    time.sleep(0.5)
                    continue

                # Process frame for display
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                display_frame = rgb_frame.copy()

                frame_count += 1

                if enable_yolo and yolo_model:
                    # Run YOLOv8 Tracking
                    yolo_results = yolo_model.track(frame, persist=True, classes=[0], verbose=False)
                    boxes = yolo_results[0].boxes
                    
                    if boxes is not None and len(boxes) > 0:
                        xyxy_list = boxes.xyxy.cpu().numpy()
                        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                        
                        for idx, xyxy in enumerate(xyxy_list):
                            x1, y1, x2, y2 = map(int, xyxy)
                            
                            # Validate crop dimensions
                            if (x2 - x1) < 10 or (y2 - y1) < 10:
                                continue
                                
                            # Crop person
                            crop = frame[y1:y2, x1:x2]
                            
                            # Get or assign persistent ID
                            if track_ids is not None:
                                yolo_track_id = track_ids[idx]
                                if yolo_track_id not in reid_db.yolo_to_global:
                                    try:
                                        crop_emb = extract_reid_embedding(crop, reid_model, reid_transform, device)
                                        global_id = reid_db.get_global_id(yolo_track_id, crop_emb)
                                    except Exception:
                                        global_id = reid_db.get_global_id(yolo_track_id, np.zeros(576))
                                else:
                                    global_id = reid_db.yolo_to_global[yolo_track_id]
                            else:
                                global_id = 999
                                
                            # Initialize buffer for this global ID if not present
                            if global_id not in track_buffers:
                                track_buffers[global_id] = deque(maxlen=seq_len)
                                last_predictions[global_id] = ("Waiting...", 0.0)
                                
                            # Extract pose from cropped person
                            try:
                                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                keypoints = pose_extractor.extract(crop_rgb)
                            except Exception:
                                keypoints = np.zeros(66)
                                
                            track_buffers[global_id].append(keypoints)
                            
                            # Run PoseLSTM classification every 5 frames per person
                            if len(track_buffers[global_id]) == seq_len and frame_count % 5 == 0:
                                clip = torch.tensor(np.array(track_buffers[global_id]), dtype=torch.float32).unsqueeze(0).to(device)
                                with torch.no_grad():
                                    logits = model(clip)
                                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
                                    pred_idx = int(torch.argmax(probs).item())
                                    pred_class = classes[pred_idx]
                                    pred_conf = float(probs[pred_idx].item())
                                    
                                if pred_conf >= threshold:
                                    label = pred_class
                                else:
                                    label = f"Uncertain ({pred_class})"
                                    
                                last_predictions[global_id] = (label, pred_conf)
                                
                                # Trigger alert
                                if pred_conf >= threshold:
                                    check_and_trigger_alert(pred_class, pred_conf)
                                    
                            # Draw bounding box and label
                            label, conf = last_predictions[global_id]
                            color = (0, 255, 0) if "fight" not in label.lower() else (255, 0, 0)
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                            
                            text = f"Person {global_id}: {label} ({conf:.1%})"
                            cv2.putText(display_frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                            
                    # Update UI for YOLO mode
                    video_placeholder.image(display_frame, width="stretch")
                    
                    summary_md = "### **Active Targets:**\n\n"
                    if len(last_predictions) > 0:
                        for gid, (lbl, cnf) in sorted(last_predictions.items()):
                            summary_md += f"- **Person {gid}:** `{lbl}` (Conf: `{cnf:.1%}`)\n"
                    else:
                        summary_md += "No targets detected."
                    pred_text.markdown(summary_md)
                    
                else:
                    # Legacy mode (no YOLO / single person full-frame)
                    keypoints = pose_extractor.extract(rgb_frame)
                    frame_buffer.append(keypoints)
                    
                    if len(frame_buffer) == seq_len and frame_count % 5 == 0:
                        clip = torch.tensor(np.array(frame_buffer), dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            logits = model(clip)
                            probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
                            pred_idx = int(torch.argmax(probs).item())
                            pred_class = classes[pred_idx]
                            pred_conf = float(probs[pred_idx].item())
                            
                        if pred_conf >= threshold:
                            label = pred_class
                        else:
                            label = f"Uncertain ({pred_class})"
                        
                        legacy_last_prediction = (label, pred_conf, probs.tolist())
                        
                        if pred_conf >= threshold:
                            check_and_trigger_alert(pred_class, pred_conf)

                    # Annotate frame
                    label, conf, probs_list = legacy_last_prediction
                    img = Image.fromarray(display_frame)
                    draw = ImageDraw.Draw(img)
                    draw.rectangle((10, 10, 500, 50), fill=(0, 0, 0))
                    draw.text((20, 20), f"Pred: {label} | Conf: {conf:.2%}", fill=(255, 255, 255))
                    
                    video_placeholder.image(img, width="stretch")
                    pred_text.markdown(f"### **Prediction:** `{label}`  \n### **Confidence:** `{conf:.2%}`")
                    probs_chart.bar_chart(
                        {
                            "class": classes,
                            "probability": probs_list,
                        },
                        x="class",
                        y="probability",
                        width="stretch",
                    )
                
                # Slight sleep to allow Streamlit to handle UI events
                time.sleep(0.033) # ~30 FPS UI target
                
        except Exception as e:
            st.error(f"Stream encountered an error: {e}")
        finally:
            source.stop()
            st.warning("Stream stopped.")
    else:
        video_placeholder.info("Click 'Start Feed' to connect to the CCTV cameras.")

if __name__ == "__main__":
    main()
