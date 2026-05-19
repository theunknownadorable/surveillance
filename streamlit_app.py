import tempfile
from pathlib import Path
from typing import List, Tuple
import traceback

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.io import read_video, write_video
from ultralytics import YOLO
import numpy as np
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


def build_frame_transform(resize: int = 224) -> transforms.Compose:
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


def sample_clip(video: torch.Tensor, frames_per_clip: int, transform: transforms.Compose) -> torch.Tensor:
    # video shape: (T, H, W, C), uint8
    total_frames = video.shape[0]
    if total_frames == 0:
        raise RuntimeError("Uploaded video has zero frames.")

    if total_frames >= frames_per_clip:
        indices = torch.linspace(0, total_frames - 1, steps=frames_per_clip).long()
    else:
        repeat = (frames_per_clip + total_frames - 1) // total_frames
        idx = torch.arange(total_frames).repeat(repeat)
        indices = idx[:frames_per_clip]

    clip = video[indices]  # (F, H, W, C)
    clip = clip.permute(0, 3, 1, 2)  # (F, C, H, W)
    clip = transform(clip / 255.0)
    return clip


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


def main() -> None:
    st.set_page_config(page_title="Posture/Action Classifier", layout="centered")
    st.title("Posture/Action Video Classifier")
    st.write("Upload a video and classify it using your trained model checkpoint.")

    default_model_path = str(Path("models") / "best_model.pt")
    model_path = st.text_input("Model checkpoint path", value=default_model_path)
    threshold = st.slider("Confidence threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    st.subheader("YOLO Settings")
    enable_yolo = st.toggle("Enable YOLO Person Detection (Bounding Boxes)", value=False)

    uploaded_file = st.file_uploader(
        "Upload a video file",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if st.button("Classify", type="primary"):
        if not uploaded_file:
            st.warning("Please upload a video first.")
            return
        if not Path(model_path).exists():
            st.error(f"Model checkpoint not found: {model_path}")
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        st.info(f"Running inference on: **{device}**")

        with st.spinner("Loading model..."):
            model, classes, frames_per_clip, resize = load_checkpoint(model_path, device)
            transform = build_frame_transform(resize=resize)

        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            temp_video_path = tmp_file.name

        try:
            with st.spinner("Reading and classifying video..."):
                video, _, info = read_video(temp_video_path, pts_unit="sec")
                clip = sample_clip(video, frames_per_clip=frames_per_clip, transform=transform)
                clip = clip.unsqueeze(0).to(device)  # (1, F, C, H, W)

                with torch.no_grad():
                    logits = model(clip)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
                    pred_idx = int(torch.argmax(probs).item())
                    pred_class = classes[pred_idx]
                    pred_conf = float(probs[pred_idx].item())

                st.success(f"Predicted category: **{pred_class}**")
                st.write(f"Confidence: **{pred_conf:.2%}**")
                
                # Check for dangerous action and trigger alert (cooldown not strictly needed for file upload but included)
                check_and_trigger_alert(pred_class, pred_conf, use_cooldown=False)
                if pred_conf < threshold:
                    st.warning(
                        "Confidence is below your selected threshold. "
                        "Prediction may be uncertain."
                    )

                st.subheader("All class probabilities")
                prob_rows = [{"class": cls, "probability": float(probs[i].item())} for i, cls in enumerate(classes)]
                prob_rows = sorted(prob_rows, key=lambda x: x["probability"], reverse=True)
                st.dataframe(prob_rows, use_container_width=True)

                if enable_yolo:
                    st.info("Generating YOLO annotated video viewer...")
                    yolo_model = load_yolo_model()
                    annotated_frames = []
                    # Process frame by frame
                    for i in range(video.shape[0]):
                        frame_np = video[i].numpy() # RGB
                        results = yolo_model.predict(frame_np, classes=[0], verbose=False)
                        annot_frame = results[0].plot()
                        annotated_frames.append(annot_frame)

                    # Ensure write_video receives uint8 frames in (T, H, W, C)
                    annot_tensor = torch.from_numpy(np.stack(annotated_frames)).to(torch.uint8)
                    out_video_path = temp_video_path + "_annot.mp4"
                    # Prefer source FPS, fallback to 30, and cast to int to avoid backend type errors.
                    src_fps = info.get("video_fps", 30.0)
                    safe_fps = max(1, int(round(float(src_fps))))
                    try:
                        write_video(out_video_path, annot_tensor, fps=safe_fps, video_codec="libx264")
                    except Exception:
                        # Codec fallback for environments where libx264 is unavailable.
                        write_video(out_video_path, annot_tensor, fps=safe_fps)
                    st.video(out_video_path)
        except Exception as exc:
            st.error(f"Failed to classify video: {exc}")
            st.code(traceback.format_exc(), language="text")


if __name__ == "__main__":
    main()
