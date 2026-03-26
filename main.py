from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from inference import HeartSoundInferenceService
from media_tools import convert_to_wav
from secret_loader import load_secrets_file
from spectrogram import generate_spectrogram_image


BASE_DIR = Path(__file__).resolve().parent
SECRETS_FILE = load_secrets_file(BASE_DIR)
STATIC_DIR = BASE_DIR / "static"
DEFAULT_GENERATED_DIR = "/tmp/heart_generated" if os.getenv("VERCEL") == "1" else str(STATIC_DIR / "generated")
generated_dir_raw = os.getenv("HEART_GENERATED_DIR", DEFAULT_GENERATED_DIR)
GENERATED_DIR = Path(generated_dir_raw)
if not GENERATED_DIR.is_absolute():
    GENERATED_DIR = BASE_DIR / GENERATED_DIR

model_dir_raw = os.getenv("HEART_MODEL_DIR", "models")
MODEL_DIR = Path(model_dir_raw)
if not MODEL_DIR.is_absolute():
    MODEL_DIR = BASE_DIR / MODEL_DIR

app = FastAPI(title="心音AI应用", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

service = HeartSoundInferenceService(model_dir=MODEL_DIR)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


class AssistantChatRequest(BaseModel):
    message: str
    context: str | None = ""


@app.get("/")
def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/generated/{file_name}")
def generated_image(file_name: str) -> FileResponse:
    safe_name = Path(file_name).name
    if safe_name != file_name:
        raise HTTPException(status_code=400, detail="文件名非法")
    path = GENERATED_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="频谱图不存在")
    return FileResponse(path)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model_dir": str(service.model_dir),
        "scaler_loaded": service.scaler_loaded,
        "backend_mode": service.backend_mode,
        "torch_available": service.torch_available,
        "torch_models_loaded": len(service.torch_models),
        "torch_model_source": service.torch_model_source,
        "torch_load_error": service.torch_load_error,
        "feature_strategy": service.feature_strategy,
        "llm_model": service.llm_model,
        "llm_base_url": service.llm_base_url,
        "llm_timeout_sec": service.llm_timeout_sec,
        "secrets_file": str(SECRETS_FILE),
        "bailian_remote_enabled": service.llm_remote_enabled,
        "bailian_key_loaded": bool(service.llm_api_key),
        "llm_fusion_enabled": service.llm_fusion_enabled,
    }


@app.post("/api/assistant/chat")
def assistant_chat(req: AssistantChatRequest) -> dict[str, Any]:
    text = (req.message or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="消息不能为空")
    return service.generate_chat_reply(message=text, context=req.context or "")


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...), mode: str = Form("normal")) -> dict[str, Any]:
    suffix = Path(audio.filename or "input.wav").suffix or ".wav"
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="上传文件为空")
        tmp.write(data)
        tmp_path = Path(tmp.name)
    converted_audio_path: Path | None = None
    try:
        converted_audio_path = convert_to_wav(tmp_path, GENERATED_DIR)
        result = service.predict_from_file(converted_audio_path, include_ai_summary=False, mode=mode)
        image_name = f"{uuid.uuid4().hex}.png"
        image_path = GENERATED_DIR / image_name
        with ThreadPoolExecutor(max_workers=3) as executor:
            spec_future = executor.submit(generate_spectrogram_image, converted_audio_path, image_path)
            ai_future = executor.submit(service.generate_ai_summary, result.copy())
            assist_future = executor.submit(service.generate_llm_assist, result.copy())
            spec_future.result()
            result["ai_summary"] = ai_future.result()
            result["llm_assist"] = assist_future.result()
            result = service.apply_llm_fusion(result, result["llm_assist"])
        result["spectrogram_url"] = f"/generated/{image_name}"
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"分析失败: {exc}") from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if converted_audio_path and converted_audio_path != tmp_path and converted_audio_path.exists():
            converted_audio_path.unlink(missing_ok=True)
