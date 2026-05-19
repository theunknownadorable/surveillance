# 🎥 Campus CCTV Surveillance System

Real-time person detection, pose estimation, and behaviour analysis for Hikvision cameras.

---

## Features
- **YOLOv8x-pose** — person detection + 17-point skeleton in one model
- **ByteTrack** — stable person tracking across frames
- **Re-ID memory** — persons keep their ID for 1 hour after leaving frame
- **Rule-based behaviour classifier** — Walking, Running, Standing, Crouching, Loitering, Fighting
- **Alert log** — timestamped alerts for suspicious behaviours
- **Streamlit UI** — live feed, sidebar controls, alert panel

---

## Project Structure

```
surveillance_app/
├── app.py                  # Streamlit UI + main loop
├── camera.py               # Threaded RTSP / webcam capture
├── detector.py             # YOLOv8x-pose + ByteTrack
├── reid.py                 # Re-ID memory (OSNet or histogram fallback)
├── action_classifier.py    # Keypoint-based behaviour rules
├── renderer.py             # Overlay drawing (box, skeleton, label)
├── alert_manager.py        # Alert deduplication + log
└── requirements.txt
```

---

## Setup

### 1. Install Python dependencies

```bash
cd surveillance_app
pip install -r requirements.txt
```

> **GPU (recommended):** Replace the torch line in requirements.txt with:
> ```
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 2. torchreid (Re-ID — optional but better accuracy)

```bash
pip install torchreid
```

If torchreid installation fails, the app automatically falls back to a
colour-histogram + HOG embedding which works well for a single fixed camera.

### 3. FFMPEG (needed for RTSP)

```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html and add to PATH
```

---

## Connecting Hikvision Camera

1. Connect the camera to your laptop via Ethernet cable.
2. Set your laptop's Ethernet adapter to a **static IP** in the camera's subnet.
   - Camera default IP is usually `192.168.1.64`
   - Set your laptop to e.g. `192.168.1.100`, subnet `255.255.255.0`
3. Test connectivity: `ping 192.168.1.64`
4. Default credentials: `admin / admin123` (change in camera web UI)
5. In the app sidebar, enter the IP, username, and password.

The RTSP URL format used is:
```
rtsp://admin:password@192.168.1.64/Streaming/Channels/101   ← main stream
rtsp://admin:password@192.168.1.64/Streaming/Channels/102   ← sub stream (faster)
```

Use **Sub Stream** for better real-time performance on CPU.

---

## Running the App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Performance Tips

| Scenario | Setting |
|---|---|
| GPU available | model runs at 20–30 FPS automatically |
| CPU only | Use Sub Stream + set "Process every N frames" to 3 or 4 |
| Many persons | Reduce confidence threshold to 0.35 |
| False fight alerts | Increase `FIGHT_PROXIMITY_PX` in action_classifier.py |
| Loitering too sensitive | Increase `LOITER_SECONDS` in action_classifier.py |

---

## Tuning Behaviour Thresholds

All thresholds are at the top of `action_classifier.py`:

```python
VELOCITY_WALK_MIN   = 2.5   # px/frame — below this = standing
VELOCITY_WALK_MAX   = 12.0  # px/frame — above this = running
LOITER_SECONDS      = 25    # seconds before loitering alert
LOITER_RADIUS_PX    = 80    # pixel radius = "same zone"
CROUCH_HEIGHT_RATIO = 0.62  # body height drop ratio to call crouching
FIGHT_PROXIMITY_PX  = 120   # max px between persons to consider fighting
FIGHT_LIMB_SPEED    = 8.0   # limb movement speed to call fighting
```

Adjust these after observing your specific camera angle and scene.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot open camera" | Check IP, ping camera, verify RTSP URL format |
| Very slow / low FPS | Use sub stream, increase frame_skip, check GPU |
| IDs changing constantly | Lower Re-ID similarity threshold in reid.py |
| Fighting false positives | Increase `FIGHT_PROXIMITY_PX` or `FIGHT_LIMB_SPEED` |
| torchreid install fails | Ignore — histogram fallback is used automatically |
