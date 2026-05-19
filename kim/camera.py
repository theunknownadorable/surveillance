import cv2
import threading
import queue
import time
from config import MAX_QUEUE_SIZE


class RTSPStream:
    """Threaded RTSP capture with a ring buffer to minimize latency."""

    def __init__(self, src: str):
        self.src = src
        self.cap = cv2.VideoCapture(src)
        # Reduce internal buffer to cut delay
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.q = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.stopped = False
        self.thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera stream: {self.src}")
        self.thread.start()
        return self

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            # If full, drop oldest frame (keeps stream real-time)
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        """Blocking read of latest frame."""
        return self.q.get()

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=1.0)
        self.cap.release()