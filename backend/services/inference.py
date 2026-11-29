# services/inference.py
import io
import time
from pathlib import Path
import asyncio

from PIL import Image

# Refuse "decompression bomb" images (tiny file, enormous pixel count).
Image.MAX_IMAGE_PIXELS = 40_000_000
from ultralytics import YOLO

from schemas.detection import BoundingBox, Detection, DetectionResponse

MODEL_PATH = Path(__file__).parent.parent / "models" / "helmax_ppe.pt"

VIOLATION_CLASSES = {"no-helmet", "no-vest", "no-boots"}
COMPLIANT_CLASSES = {"helmet", "vest", "boots"}

TRACKED_CLASSES = VIOLATION_CLASSES | COMPLIANT_CLASSES

CONFIDENCE_THRESHOLD = 0.35


class PPEInferenceService:
	def __init__(self):
		self._model: YOLO | None = None
		self._lock = asyncio.Lock()

	def load(self):
		if self._model is None:
			self._model = YOLO(str(MODEL_PATH))
			self._tracked_ids = [
				i for i, name in self._model.names.items() if name in TRACKED_CLASSES
			]

	def run(self, image_bytes: bytes) -> DetectionResponse:
		if self._model is None:
			raise RuntimeError("Model not loaded. Call load() first.")

		image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

		start = time.perf_counter()
		results = self._model.predict(
			source=image,
			conf=CONFIDENCE_THRESHOLD,
			classes=self._tracked_ids,
			verbose=False,
		)
		inference_time_ms = (time.perf_counter() - start) * 1000

		detections: list[Detection] = []

		for result in results:
			boxes = result.boxes
			if boxes is None:
				continue

			for box in boxes:
				class_index = int(box.cls[0])
				class_name = result.names[class_index]
				confidence = float(box.conf[0])

				x1, y1, x2, y2 = box.xyxyn[0].tolist()

				detections.append(
					Detection(
						class_index=class_index,
						class_name=class_name,
						confidence=confidence,
						bounding_box=BoundingBox(
							x=x1,
							y=y1,
							width=x2 - x1,
							height=y2 - y1,
						),
					)
				)

		violation_count = sum(1 for d in detections if d.class_name in VIOLATION_CLASSES)
		compliant_count = sum(1 for d in detections if d.class_name in COMPLIANT_CLASSES)

		return DetectionResponse(
			detections=detections,
			inference_time_ms=inference_time_ms,
			violation_count=violation_count,
			compliant_count=compliant_count,
		)


ppe_service = PPEInferenceService()
