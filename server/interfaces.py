"""Replaceable inference contracts; adapters keep the existing dictionary schema."""
from typing import Protocol, Any

class TextDetector(Protocol):
    def detect(self, frame: Any) -> list[dict]: ...

class ObjectDetector(Protocol):
    def detect(self, frame: Any) -> tuple[list[dict], list[dict]]: ...

class LocalTextDetector:
    def detect(self, frame):
        from .text_pipeline import detect_text
        self.trace = {}         # read by the caller while it still holds the text lock
        return detect_text(frame, self.trace)

class LocalObjectDetector:
    def detect(self, frame):
        from . import perception
        from .detector import detect_objects
        out = detect_objects(frame)
        self.trace = perception.trace()     # read under the inference lock
        if not any(p["status"] == "active" for p in self.trace):
            # A provider that failed to load returns [], which looks exactly like an empty room.
            raise RuntimeError("no object detection provider is active")
        return out
