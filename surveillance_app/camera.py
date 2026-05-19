"""
camera.py — Threaded RTSP / webcam capture for Hikvision cameras.
Runs capture in a background thread so the main loop never blocks waiting for frames.
"""

import cv2
import threading
import time
import logging

logger = logging.getLogger(__name__)


class CameraStream:
    """
    Thread-safe camera capture.
    Supports:
      - Hikvision RTSP  rtsp://user:pass@ip/Streaming/Channels/101
      - Local webcam    0, 1, 2 …
      - Video file      /path/to/file.mp4  (for testing)
    """

    def __init__(self, source: str | int, reconnect_delay: float = 5.0):
        self.source = source
        self.reconnect_delay = reconnect_delay

        self._cap: cv2.VideoCapture | None = None
        self._frame = None
        self._frame_id = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def start(self) -> bool:
        """Open capture and launch background thread. Returns True on success."""
        if not self._open():
            return False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(f"Camera started: {self.source}")
        return True

    def stop(self):
        """Signal the background thread to stop and release resources."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._cap:
            self._cap.release()
        self._connected = False
        logger.info("Camera stopped.")

    def read(self):
        """
        Return (frame_id, frame) or (None, None) if no frame available yet.
        Frame is a BGR numpy array.
        """
        with self._lock:
            if self._frame is None:
                return None, None
            return self._frame_id, self._frame.copy()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def get_resolution(self):
        """Return (width, height) or (0, 0) if not connected."""
        if self._cap and self._cap.isOpened():
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return w, h
        return 0, 0

    def get_fps(self) -> float:
        if self._cap and self._cap.isOpened():
            fps = self._cap.get(cv2.CAP_PROP_FPS)
            return fps if fps > 0 else 25.0
        return 25.0

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #

    def _open(self) -> bool:
        if self._cap:
            self._cap.release()

        # For RTSP streams use FFMPEG backend for lower latency
        if isinstance(self.source, str) and self.source.startswith("rtsp"):
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            # Reduce internal buffer to 1 frame → always get latest frame
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self._cap = cv2.VideoCapture(self.source)

        if not self._cap.isOpened():
            logger.error(f"Cannot open camera source: {self.source}")
            self._connected = False
            return False

        self._connected = True
        return True

    def _capture_loop(self):
        """Continuously grab frames; reconnect on failure."""
        consecutive_failures = 0

        while not self._stop_event.is_set():
            ret, frame = self._cap.read()

            if not ret or frame is None:
                consecutive_failures += 1
                logger.warning(f"Frame read failed ({consecutive_failures}x). Reconnecting…")
                self._connected = False

                if consecutive_failures >= 5:
                    time.sleep(self.reconnect_delay)
                    if not self._open():
                        continue
                    consecutive_failures = 0
                continue

            consecutive_failures = 0
            self._connected = True

            with self._lock:
                self._frame = frame
                self._frame_id += 1

        self._connected = False


# ------------------------------------------------------------------ #
#  Helper: build Hikvision RTSP URL from parts                        #
# ------------------------------------------------------------------ #

def build_hikvision_rtsp(ip: str, user: str, password: str,
                          channel: int = 1, stream: int = 1) -> str:
    """
    stream=1 → main stream (high res)
    stream=2 → sub stream  (lower res, faster)
    """
    return f"rtsp://{user}:{password}@{ip}/Streaming/Channels/{channel}0{stream}"
