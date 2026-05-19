from ultralytics import YOLO
from config import DEVICE, TRACKER


class PoseDetector:
    """YOLO11-pose wrapper: detection + 17-keypoint skeleton in one forward pass."""

    def __init__(self, model_name: str = None, conf: float = None, iou: float = None):
        import config
        self.model = YOLO(model_name or config.YOLO_MODEL)
        self.model.to(DEVICE)
        self.conf = conf if conf is not None else config.YOLO_CONF
        self.iou = iou if iou is not None else config.YOLO_IOU

    def detect(self, frame):
        results = self.model.track(
            source=frame,
            persist=True,               # maintain ByteTrack state across calls
            conf=self.conf,
            iou=self.iou,
            tracker=TRACKER,
            verbose=False,
            device=DEVICE,
        )
        if not results or len(results) == 0:
            return None
        return results[0]