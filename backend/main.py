# main.py
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers.detection import router
from services.inference import ppe_service


@asynccontextmanager
async def lifespan(app: FastAPI):
	ppe_service.load()
	yield


app = FastAPI(title="Helmax PPE Detection API", lifespan=lifespan)

# Set ALLOWED_ORIGINS="https://your-site.example" in production; "*" is for local dev only.
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

app.add_middleware(
	CORSMiddleware,
	allow_origins=ALLOWED_ORIGINS,
	allow_methods=["GET", "POST"],
	allow_headers=["*"],
)

app.include_router(router)


@app.get("/health")
def health():
	return {"status": "ok"}
