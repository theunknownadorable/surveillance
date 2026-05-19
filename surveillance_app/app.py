"""
app.py — Streamlit entry point for CCTV Surveillance System.

Run with:
    streamlit run app.py

Layout
------
  Sidebar  : camera config, model settings, behavior filters
  Main col : live video feed
  Right col: alert log + statistics
"""

import streamlit as st
import cv2
import numpy as np
import time
import threading
import logging
from collections import Counter

# ── Page config (must be first Streamlit call) ────────────────────────────── #
st.set_page_config(
    page_title="Campus CCTV Surveillance",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Logging ───────────────────────────────────────────────────────────────── #
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Local imports ─────────────────────────────────────────────────────────── #
from camera import CameraStream, build_hikvision_rtsp
from detector import PoseDetector
from reid import ReIDMemory, compute_embedding
from action_classifier import ActionClassifier
from renderer import draw_frame
from alert_manager import AlertManager

# ── Streamlit session-state initialisation ────────────────────────────────── #
def _init_state():
    defaults = dict(
        running        = False,
        camera         = None,
        detector       = None,
        reid_memory    = None,
        classifier     = None,
        alert_manager  = None,
        frame_count    = 0,
        fps_display    = 0.0,
        person_count   = 0,
        behavior_counts= {},
        last_frame_rgb = None,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─────────────────────────────────────────────────────────────────────────── #
#  Sidebar — Configuration                                                    #
# ─────────────────────────────────────────────────────────────────────────── #

with st.sidebar:
    st.title("🎥 CCTV Control")
    st.divider()

    # Camera source
    st.subheader("Camera Source")
    source_mode = st.radio("Mode", ["Hikvision RTSP", "Webcam", "Video File"],
                           horizontal=True)

    if source_mode == "Hikvision RTSP":
        cam_ip   = st.text_input("Camera IP", value="192.168.1.64:554")
        cam_user = st.text_input("Username",  value="admin")
        cam_pass = st.text_input("Password",  value="Mahi%237078", type="password")
        cam_ch   = st.number_input("Channel", min_value=1, max_value=32, value=1)
        stream_q = st.radio("Stream Quality", ["Main (High Res)", "Sub (Low Res / Faster)"],
                            index=1)
        stream_n = 1 if "Main" in stream_q else 2
        camera_source = build_hikvision_rtsp(cam_ip, cam_user, cam_pass,
                                             channel=int(cam_ch), stream=stream_n)
        st.code(camera_source, language=None)

    elif source_mode == "Webcam":
        cam_idx = st.number_input("Webcam index", min_value=0, max_value=10, value=0)
        camera_source = int(cam_idx)

    else:  # Video file
        video_path = st.text_input("Video file path", value="test_video.mp4")
        camera_source = video_path

    st.divider()

    # Detection settings
    st.subheader("Detection Settings")
    yolo_model = st.selectbox(
        "YOLO Model",
        ["yolov8n-pose.pt", "yolov8s-pose.pt", "yolov8m-pose.pt", "yolov8x-pose.pt"],
        index=0,
        help="n = fastest (recommended for CPU), x = most accurate (heavy)."
    )
    conf_thresh = st.slider("Confidence threshold", 0.2, 0.9, 0.40, 0.05)
    show_skeleton = st.toggle("Show skeleton", value=True)
    show_ids      = st.toggle("Show IDs & labels", value=True)
    frame_skip    = st.slider("Process every N frames", 1, 4, 2,
                              help="1 = every frame (slower), 2-4 = skip frames (faster)")

    st.divider()

    # Behaviour filter
    st.subheader("Behaviour Filters")
    filter_behaviors = st.multiselect(
        "Show alerts for",
        ["FIGHTING", "LOITERING", "CROUCHING", "RUNNING", "WALKING", "STANDING"],
        default=["FIGHTING", "LOITERING", "CROUCHING"],
    )

    st.divider()

    # Start / Stop
    col_a, col_b = st.columns(2)
    with col_a:
        start_btn = st.button("▶ Start", type="primary", use_container_width=True)
    with col_b:
        stop_btn  = st.button("⏹ Stop", use_container_width=True)

    if start_btn:
        st.session_state.running = True

    if stop_btn:
        st.session_state.running = False
        if st.session_state.camera:
            st.session_state.camera.stop()
            st.session_state.camera = None

    st.divider()
    st.caption("Campus Surveillance System v1.0")


# ─────────────────────────────────────────────────────────────────────────── #
#  Main layout                                                                #
# ─────────────────────────────────────────────────────────────────────────── #

st.title("🏫 Campus CCTV Surveillance")
st.caption("Real-time person detection · Pose estimation · Behaviour analysis")

main_col, alert_col = st.columns([3, 1])

with main_col:
    status_placeholder = st.empty()
    video_placeholder  = st.empty()
    metrics_placeholder = st.empty()

with alert_col:
    st.subheader("🚨 Alert Log")
    alert_placeholder = st.empty()
    st.divider()
    st.subheader("📊 Live Stats")
    stats_placeholder = st.empty()


# ─────────────────────────────────────────────────────────────────────────── #
#  Initialise subsystems                                                      #
# ─────────────────────────────────────────────────────────────────────────── #

def initialise_systems(yolo_model: str, conf: float):
    """Create and start all subsystems. Returns True on success."""
    try:
        # Detector
        if st.session_state.detector is None or st.session_state.detector.model_name != yolo_model:
            with st.spinner(f"Loading {yolo_model} model …"):
                det = PoseDetector(model_name=yolo_model, conf_threshold=conf)
                det.load()
                st.session_state.detector = det

        st.session_state.detector.conf_threshold = conf

        # Re-ID memory
        if st.session_state.reid_memory is None:
            st.session_state.reid_memory = ReIDMemory()

        # Action classifier
        if st.session_state.classifier is None:
            st.session_state.classifier = ActionClassifier()

        # Alert manager
        if st.session_state.alert_manager is None:
            st.session_state.alert_manager = AlertManager()

        # Camera
        cam = CameraStream(camera_source)
        if not cam.start():
            st.error(f"❌ Cannot connect to camera: {camera_source}")
            return False
        st.session_state.camera = cam

        return True

    except Exception as e:
        st.error(f"Initialisation error: {e}")
        logger.exception("Init failed")
        return False


# ─────────────────────────────────────────────────────────────────────────── #
#  Main processing loop                                                       #
# ─────────────────────────────────────────────────────────────────────────── #

def _render_alerts(alert_mgr: AlertManager, filters: list[str]):
    """Build HTML for the alert panel."""
    alerts = alert_mgr.get_recent(40)
    if not alerts:
        return "<p style='color:grey;font-size:13px'>No alerts yet.</p>"

    rows = []
    for a in alerts:
        if a.behavior not in filters:
            continue
        rows.append(
            f"<div style='padding:4px 0;border-bottom:1px solid #333;font-size:13px'>"
            f"{a.emoji} <b>{a.time_str}</b>  ID:{a.global_id}  "
            f"<span style='color:#f90'>{a.behavior}</span>"
            f"<span style='color:#888;font-size:11px'> ({int(a.duration)}s)</span>"
            f"</div>"
        )
    if not rows:
        return "<p style='color:grey;font-size:13px'>No alerts for selected filters.</p>"
    return "".join(rows)


def _render_stats(behavior_counts: dict, fps: float, person_count: int) -> str:
    lines = [
        f"<div style='font-size:13px'>",
        f"<b>FPS:</b> {fps:.1f}<br>",
        f"<b>Persons:</b> {person_count}<br><br>",
        f"<b>Behaviours:</b><br>",
    ]
    color_map = {
        "WALKING": "#32CD32", "RUNNING": "#FF8C00",
        "STANDING": "#AAAAAA", "CROUCHING": "#FFD700",
        "LOITERING": "#FF6600", "FIGHTING": "#FF2222",
        "UNKNOWN": "#888888",
    }
    for beh, cnt in sorted(behavior_counts.items(), key=lambda x: -x[1]):
        c = color_map.get(beh, "#fff")
        lines.append(f"<span style='color:{c}'>■</span> {beh}: {cnt}<br>")
    lines.append("</div>")
    return "".join(lines)


if st.session_state.running:
    # Initialise on first run
    if st.session_state.camera is None:
        ok = initialise_systems(yolo_model, conf_thresh)
        if not ok:
            st.session_state.running = False
            st.stop()

    cam        = st.session_state.camera
    detector   = st.session_state.detector
    reid_mem   = st.session_state.reid_memory
    classifier = st.session_state.classifier
    alert_mgr  = st.session_state.alert_manager

    status_placeholder.success("🟢 Camera connected — streaming…")

    fps_counter    = []
    frame_proc_idx = 0

    while st.session_state.running:
        t0 = time.perf_counter()

        fid, frame = cam.read()
        if frame is None:
            time.sleep(0.03)
            continue

        frame_proc_idx += 1

        # ── Detection (every N frames) ─────────────────────────────── #
        if frame_proc_idx % frame_skip == 0:
            persons = detector.detect(frame, fid)
        else:
            persons = []   # use previous frame's persons for display speed

        behaviors  = {}
        durations  = {}
        all_bboxes = [p.bbox for p in persons]

        for person in persons:
            # Re-ID
            emb = compute_embedding(frame, person.bbox)
            beh_prev = "UNKNOWN"
            gid = reid_mem.assign(person.track_id, emb, beh_prev, person.bbox)
            person.global_id = gid

            # Classify
            beh = classifier.update(gid, person.bbox, person.keypoints, all_bboxes)
            dur = classifier.get_behavior_duration(gid)

            behaviors[gid] = beh
            durations[gid] = dur

            # Alert check
            if beh in filter_behaviors:
                alert_mgr.check(gid, beh, dur)

        # Periodic cleanup
        reid_mem.cleanup()

        # ── Render ────────────────────────────────────────────────── #
        annotated = draw_frame(frame, persons, behaviors, durations,
                               show_skeleton=show_skeleton,
                               show_ids=show_ids)
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # ── FPS ───────────────────────────────────────────────────── #
        elapsed = time.perf_counter() - t0
        fps_counter.append(elapsed)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        fps = 1.0 / (sum(fps_counter) / len(fps_counter) + 1e-6)

        # ── Behavior stats ────────────────────────────────────────── #
        beh_counts = Counter(behaviors.values())

        # ── Update Streamlit UI ───────────────────────────────────── #
        video_placeholder.image(rgb, channels="RGB", use_container_width=True)

        alert_placeholder.markdown(
            _render_alerts(alert_mgr, filter_behaviors), unsafe_allow_html=True
        )
        stats_placeholder.markdown(
            _render_stats(dict(beh_counts), fps, len(persons)),
            unsafe_allow_html=True
        )

else:
    # Idle state
    status_placeholder.info("⚪ System idle. Configure camera and press ▶ Start.")

    # Show placeholder graphic
    placeholder_img = np.zeros((480, 854, 3), dtype=np.uint8)
    cv2.putText(placeholder_img, "CCTV FEED", (280, 220),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, (60, 60, 60), 2)
    cv2.putText(placeholder_img, "Press Start to begin streaming",
                (220, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 50), 1)
    video_placeholder.image(placeholder_img, channels="BGR", use_container_width=True)

    alert_placeholder.markdown(
        "<p style='color:grey;font-size:13px'>Start camera to see alerts.</p>",
        unsafe_allow_html=True
    )
