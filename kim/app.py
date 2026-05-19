import streamlit as st
import threading
import queue
import time
import numpy as np
from collections import deque
from datetime import datetime

from camera import RTSPStream
from detector import PoseDetector
from tracker_memory import PersonMemory
from behavior import BehaviorAnalyzer
from renderer import draw_frame
from config import *

st.set_page_config(page_title="Campus CCTV Surveillance", layout="wide")

# ── Session State ──
if 'running' not in st.session_state:
    st.session_state.running = False
if 'frame_queue' not in st.session_state:
    st.session_state.frame_queue = queue.Queue(maxsize=3)
if 'alert_log' not in st.session_state:
    st.session_state.alert_log = deque(maxlen=50)


# ═══════════════════════════════════════════════════════════
# UI LAYOUT
# ═══════════════════════════════════════════════════════════
st.title("Campus CCTV AI Surveillance")
st.caption("Detects: Standing | Walking | Running | Crouching | Loitering | Fighting")

with st.sidebar:
    st.header("Controls")
    rtsp_url = st.text_input(
        "Hikvision RTSP URL",
        value="rtsp://admin:Mahi%237078@192.168.1.64:554/Streaming/Channels/102",
        help="101 = main stream (clear). 102 = sub-stream (faster)."
    )
    yolo_choice = st.selectbox(
        "YOLO Model",
        ["yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt", "yolo11x-pose.pt"],
        index=0,
        help="n = fastest, x = most accurate. Start with n for real-time."
    )
    conf_slider = st.slider("Detection Confidence", 0.1, 1.0, 0.5, 0.05)

    st.subheader("Behavior Sensitivity")
    loiter_time = st.slider("Loitering Time (sec)", 60, 900, 300, 30)
    loiter_radius = st.slider("Loitering Radius (px)", 20, 150, 50, 5)
    fight_dist = st.slider("Fight Proximity (px)", 30, 200, 80, 5)

    c1, c2 = st.columns(2)
    with c1:
        start_btn = st.button("Start", type="primary", use_container_width=True)
    with c2:
        stop_btn = st.button("Stop", type="secondary", use_container_width=True)

    st.divider()
    st.subheader("Live Metrics")
    fps_box = st.empty()
    count_box = st.empty()
    beh_box = st.empty()

main_col, alert_col = st.columns([3, 1])
with main_col:
    frame_display = st.empty()
    status_info = st.empty()

with alert_col:
    st.subheader("Alert Log")
    alert_display = st.empty()


# ═══════════════════════════════════════════════════════════
# INFERENCE WORKER (runs in background thread)
# ═══════════════════════════════════════════════════════════
def inference_worker(url, model_name, conf, l_time, l_rad, f_dist, frame_q, stop_event):
    cam = RTSPStream(url).start()
    detector = PoseDetector(model_name=model_name, conf=conf)
    memory = PersonMemory()
    behavior = BehaviorAnalyzer(loiter_time=l_time, loiter_radius=l_rad, fight_dist=f_dist)

    prev_time = time.time()
    fps = 0.0

    while not stop_event.is_set():
        try:
            frame = cam.read()
        except Exception:
            time.sleep(0.1)
            continue

        result = detector.detect(frame)
        persons = []
        current_track_ids = set()
        now = time.time()

        # ── Parse YOLO output ──
        if result and result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id
            if track_ids is not None:
                track_ids = track_ids.cpu().numpy().astype(int)
            else:
                track_ids = [-1] * len(boxes)

            # Keypoints: shape [N, 17, 3] (x, y, conf) or [N, 17, 2]
            kpts_all = None
            if result.keypoints is not None:
                if hasattr(result.keypoints, 'data'):
                    kpts_all = result.keypoints.data.cpu().numpy()
                elif hasattr(result.keypoints, 'xy') and hasattr(result.keypoints, 'conf'):
                    xy = result.keypoints.xy.cpu().numpy()
                    confs = result.keypoints.conf.cpu().numpy()
                    if xy.ndim == 2:
                        xy = xy[None, ...]
                        confs = confs[None, ...] if confs.ndim > 0 else np.ones((1, 17)) * 0.5
                    kpts_all = np.concatenate([xy, confs[..., None]], axis=-1)

            for i, (box, tid) in enumerate(zip(boxes, track_ids)):
                if tid == -1:
                    continue
                current_track_ids.add(tid)

                x1, y1, x2, y2 = box
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
                if x2 <= x1 or y2 <= y1:
                    continue

                person_crop = frame[y1:y2, x1:x2]

                # Build keypoint array [17, 3]
                kpts = np.zeros((17, 3), dtype=np.float32)
                if kpts_all is not None and i < len(kpts_all):
                    pk = kpts_all[i]
                    if pk.shape[-1] == 3:
                        kpts = pk
                    elif pk.shape[-1] == 2:
                        kpts[:, :2] = pk
                        kpts[:, 2] = 0.5

                gid = memory.register_or_update(tid, [x1, y1, x2, y2], person_crop, "UNKNOWN")
                beh, conf_sc, vel, ang, hr = behavior.analyze(gid, [x1, y1, x2, y2], kpts, now)

                persons.append({
                    'global_id': gid,
                    'bbox': [x1, y1, x2, y2],
                    'keypoints': kpts,
                    'behavior': beh,
                    'confidence': conf_sc,
                    'velocity': vel,
                    'track_id': tid,
                })

        # ── Mark lost tracks ──
        for lost_tid in (set(memory.get_active_ids()) - current_track_ids):
            memory.mark_lost(lost_tid)

        # ── Fighting detection ──
        fighters = behavior.detect_fighting(persons)
        if fighters:
            for p in persons:
                for a, b in fighters:
                    if p['global_id'] in (a, b):
                        p['behavior'] = "FIGHTING"
                        p['confidence'] = 0.92

        # ── Render ──
        annotated = draw_frame(frame, persons, fighters)

        # ── FPS ──
        curr_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / (curr_time - prev_time + 1e-6))
        prev_time = curr_time

        if not frame_q.full():
            frame_q.put((annotated, persons, fighters, fps))

    cam.stop()


# ═══════════════════════════════════════════════════════════
# BUTTON HANDLERS
# ═══════════════════════════════════════════════════════════
if start_btn and not st.session_state.running:
    st.session_state.running = True
    st.session_state.stop_event = threading.Event()
    t = threading.Thread(
        target=inference_worker,
        args=(
            rtsp_url, yolo_choice, conf_slider,
            loiter_time, loiter_radius, fight_dist,
            st.session_state.frame_queue,
            st.session_state.stop_event,
        ),
        daemon=True,
    )
    t.start()
    st.rerun()

if stop_btn and st.session_state.running:
    st.session_state.running = False
    st.session_state.stop_event.set()
    # Drain queue so next start is clean
    st.session_state.frame_queue = queue.Queue(maxsize=3)
    st.rerun()


# ═══════════════════════════════════════════════════════════
# DISPLAY LOOP
# ═══════════════════════════════════════════════════════════
if st.session_state.running:
    try:
        annotated, persons, fighters, fps = st.session_state.frame_queue.get(timeout=0.15)
        frame_display.image(annotated, channels="BGR", use_column_width=True)

        # Metrics
        fps_box.metric("FPS", f"{fps:.1f}")
        count_box.metric("Active Persons", len(persons))
        beh_counts = {}
        for p in persons:
            b = p['behavior']
            beh_counts[b] = beh_counts.get(b, 0) + 1
        beh_box.json(beh_counts)

        # Alert logging
        if fighters:
            for a, b in fighters:
                st.session_state.alert_log.appendleft({
                    'time': datetime.now().strftime("%H:%M:%S"),
                    'event': f"FIGHTING (ID{a} vs ID{b})"
                })
        for p in persons:
            if p['behavior'] in ['CROUCHING', 'LOITERING'] and p['confidence'] > 0.8:
                st.session_state.alert_log.appendleft({
                    'time': datetime.now().strftime("%H:%M:%S"),
                    'event': f"{p['behavior']} (ID{p['global_id']})"
                })

        # Render alert panel
        alert_md = ""
        for alert in list(st.session_state.alert_log)[:12]:
            color = "red" if "FIGHT" in alert['event'] else "orange"
            alert_md += f"<span style='color:{color}; font-size:0.9em;'>{alert['time']} — {alert['event']}</span><br>"
        alert_display.markdown(alert_md, unsafe_allow_html=True)

    except queue.Empty:
        status_info.info("Waiting for video frames...")

else:
    frame_display.info("Press **Start** to begin live surveillance.")