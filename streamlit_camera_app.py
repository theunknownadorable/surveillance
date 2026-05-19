from collections import deque
from pathlib import Path
from typing import Deque, List, Tuple
import threading
import time

import av
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import models, transforms
from ultralytics import YOLO
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer
from alerts import check_and_trigger_alert


class FrameAverageModel(nn.Module):
    """
    Same model architecture used during training.
    Input:  (B, F, C, H, W)
    Output: (B, num_classes)
    """

    def __init__(self, num_classes: int, backbone_name: str = "resnet18") -> None:
        super().__init__()
        if backbone_name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, f, c, h, w = x.shape
        x = x.view(b * f, c, h, w)
        logits = self.backbone(x)
        logits = logits.view(b, f, -1)
        return logits.mean(dim=1)


@st.cache_resource
def load_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[nn.Module, List[str], int, int]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classes = checkpoint.get("classes")
    frames_per_clip = checkpoint.get("frames_per_clip")
    resize = checkpoint.get("resize", 224)

    if not classes or not isinstance(classes, list):
        raise RuntimeError("Checkpoint is missing valid 'classes'.")
    if not isinstance(frames_per_clip, int):
        raise RuntimeError("Checkpoint is missing valid 'frames_per_clip'.")
    if not isinstance(resize, int):
        raise RuntimeError("Checkpoint has invalid 'resize'.")

    model = FrameAverageModel(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes, frames_per_clip, resize


@st.cache_resource
def load_yolo_model() -> YOLO:
   return YOLO("yolov8n.pt")


def build_frame_transform(resize: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((resize, resize)),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class CameraClassifierProcessor(VideoProcessorBase):
    def __init__(
        self,
        model: nn.Module,
        classes: List[str],
        frames_per_clip: int,
        transform: transforms.Compose,
        device: torch.device,
        threshold: float,
        enable_yolo: bool = False,
        yolo_model: YOLO = None,
    ) -> None:
        self.model = model
        self.classes = classes
        self.frames_per_clip = frames_per_clip
        self.transform = transform
        self.device = device
        self.threshold = threshold
        self.enable_yolo = enable_yolo
        self.yolo_model = yolo_model
        self.buffer: Deque[torch.Tensor] = deque(maxlen=frames_per_clip)
        self.last_label = "Collecting frames..."
        self.last_conf = 0.0
        self.last_probs: List[float] = [0.0 for _ in classes]
        self.frame_counter = 0
        self._lock = threading.Lock()

    def _predict_if_ready(self) -> None:
        if len(self.buffer) < self.frames_per_clip:
            return

        # Run every 3 frames to reduce CPU load.
        if self.frame_counter % 3 != 0:
            return

        clip = torch.stack(list(self.buffer), dim=0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(clip)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
            pred_idx = int(torch.argmax(probs).item())
            pred_class = self.classes[pred_idx]
            pred_conf = float(probs[pred_idx].item())

        with self._lock:
            if pred_conf >= self.threshold:
                self.last_label = pred_class
            else:
                self.last_label = f"Uncertain ({pred_class})"
            self.last_conf = pred_conf
            self.last_probs = [float(x) for x in probs.tolist()]
            
        # Trigger alert if dangerous action detected (with cooldown handled in alerts.py)
        if pred_conf >= self.threshold:
            check_and_trigger_alert(pred_class, pred_conf)

    def get_latest_prediction(self) -> Tuple[str, float, List[float]]:
        with self._lock:
            return self.last_label, self.last_conf, list(self.last_probs)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        rgb = frame.to_ndarray(format="rgb24")
        display_rgb = rgb.copy()

        if self.enable_yolo and self.yolo_model:
            results = self.yolo_model.predict(rgb, classes=[0], verbose=False)
            display_rgb = results[0].plot()

        frame_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        frame_tensor = self.transform(frame_tensor)
        self.buffer.append(frame_tensor)
        self.frame_counter += 1
        self._predict_if_ready()

        img = Image.fromarray(display_rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle((5, 5, 430, 35), fill=(0, 0, 0))
        draw.text((10, 10), f"Pred: {self.last_label} | Conf: {self.last_conf:.2%}", fill=(255, 255, 255))
        out = np.array(img)
        return av.VideoFrame.from_ndarray(out, format="rgb24")


def main() -> None:
    st.set_page_config(page_title="Camera Action Classifier", layout="centered")
    st.title("Live Camera Action Classifier")
    st.write("Start webcam and detect posture/action using your trained model.")

    default_model_path = str(Path("models") / "best_model.pt")
    model_path = st.text_input("Model checkpoint path", value=default_model_path)
    threshold = st.slider("Confidence threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    st.subheader("YOLO Settings")
    enable_yolo = st.toggle("Enable YOLO Person Detection (Bounding Boxes)", value=False)

    if not Path(model_path).exists():
        st.warning(f"Model checkpoint not found: {model_path}")
        st.stop()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.info(f"Inference device: **{device}**")

    try:
        model, classes, frames_per_clip, resize = load_checkpoint(model_path, device)
    except Exception as exc:
        st.error(f"Could not load checkpoint: {exc}")
        st.stop()

    st.write(
        f"Loaded model with **{len(classes)} classes**, "
        f"**frames_per_clip={frames_per_clip}**, **resize={resize}**"
    )

    transform = build_frame_transform(resize=resize)

    yolo_model = None
    if enable_yolo:
        try:
            yolo_model = load_yolo_model()
            st.success("YOLO Model loaded.")
        except Exception as e:
            st.error(f"Error loading YOLO: {e}")
            enable_yolo = False

    rtc_configuration = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

    st.subheader("Live camera feed")
    st.caption("Allow camera access in the browser. Prediction is drawn on the video.")
    ctx = webrtc_streamer(
        key="camera-classifier",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_configuration,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: CameraClassifierProcessor(
            model=model,
            classes=classes,
            frames_per_clip=frames_per_clip,
            transform=transform,
            device=device,
            threshold=threshold,
            enable_yolo=enable_yolo,
            yolo_model=yolo_model if enable_yolo else None,
        ),
        async_processing=True,
    )

    st.subheader("Live prediction")
    pred_text = st.empty()
    probs_chart = st.empty()
    if ctx.state.playing and ctx.video_processor:
        while ctx.state.playing:
            label, conf, probs = ctx.video_processor.get_latest_prediction()
            pred_text.markdown(f"**Prediction:** `{label}`  \n**Confidence:** `{conf:.2%}`")
            probs_chart.bar_chart(
                {
                    "class": classes,
                    "probability": probs,
                },
                x="class",
                y="probability",
                use_container_width=True,
            )
            time.sleep(0.5)


if __name__ == "__main__":
    main()
