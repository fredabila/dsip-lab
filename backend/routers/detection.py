# routers/detection.py
import logging
import os

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import UnidentifiedImageError

from schemas.detection import DetectionResponse
from services.inference import ppe_service

router = APIRouter(prefix="/api", tags=["detection"])
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)


@router.post("/detect", response_model=DetectionResponse)
async def detect(frame: UploadFile = File(...)) -> DetectionResponse:
	if not frame.content_type or not frame.content_type.startswith("image/"):
		raise HTTPException(status_code=400, detail="File must be an image")

	# Read one byte past the limit so oversized uploads are rejected without
	# loading an unbounded file into memory.
	image_bytes = await frame.read(MAX_UPLOAD_BYTES + 1)
	if len(image_bytes) > MAX_UPLOAD_BYTES:
		raise HTTPException(status_code=413, detail="Image too large")

	try:
		async with ppe_service._lock:
			return ppe_service.run(image_bytes)
	except (UnidentifiedImageError, OSError):
		raise HTTPException(status_code=400, detail="Could not read image")
	except Exception:
		# Log the details server-side; don't leak internals to clients.
		logger.exception("Inference failed")
		raise HTTPException(status_code=500, detail="Inference failed")
