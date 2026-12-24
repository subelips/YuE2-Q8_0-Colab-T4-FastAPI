import asyncio
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import websockets
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

COMFY_DIR = Path("/content/ComfyUI")
COMFY_INPUT = COMFY_DIR / "input"
COMFY_OUTPUT = COMFY_DIR / "output" / "audio"
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY_WS = os.environ.get("COMFY_WS", "ws://127.0.0.1:8188/ws")
UI_DIR = Path("/content/yue2_webui")

CKPT_NAME = os.environ.get("YUE2_CKPT", "yue2_3b_fp16.safetensors")
ENCODER_NAME = os.environ.get("YUE2_ENCODER", "sheetsage2_bf16.safetensors")

for d in (COMFY_INPUT, COMFY_OUTPUT, UI_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="YuE2 Studio (ComfyUI + FastAPI)")
app.mount("/audio", StaticFiles(directory=str(COMFY_OUTPUT)), name="audio")

HISTORY_FILE = COMFY_OUTPUT / "history.json"
JOBS: Dict[str, Dict[str, Any]] = {}


def load_history() -> List[Dict[str, Any]]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(items: List[Dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def build_workflow(
    *,
    style: str,
    lyrics: str,
    mode: str,
    max_duration: int,
    seed: int,
    steps: int,
    sampler_name: str,
    scheduler: str,
    temperature: float,
    cfg_scale: float,
    audio_format: str,
    filename_prefix: str,
    abc_text: str = "",
    reference_filename: Optional[str] = None,
) -> Dict[str, Any]:
    # Tao workflow ComfyUI tuy theo che do: Cover (SheetSage2), ABC thu cong, hoac Text-to-Music
    wf: Dict[str, Any] = {
        "33:15": {
            "inputs": {"ckpt_name": CKPT_NAME},
            "class_type": "CheckpointLoaderSimple",
        },
        "33:34": {
            "inputs": {"seed": seed},
            "class_type": "SeedNode",
        },
        "33:18": {
            "inputs": {"conditioning": ["33:25", 0]},
            "class_type": "ConditioningZeroOut",
        },
        "33:5": {
            "inputs": {"seconds": ["33:25", 1], "batch_size": 1},
            "class_type": "EmptyYuE2LatentAudio",
        },
        "33:8": {
            "inputs": {
                "seed": ["33:34", 0],
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 1.0,
                "model": ["33:15", 0],
                "positive": ["33:25", 0],
                "negative": ["33:18", 0],
                "latent_image": ["33:5", 0],
            },
            "class_type": "KSampler",
        },
        "33:9": {
            "inputs": {"samples": ["33:8", 0], "vae": ["33:15", 2]},
            "class_type": "VAEDecodeAudio",
        },
        "10": (
            {
                "inputs": {
                    "filename_prefix": filename_prefix,
                    "quality": "320k",
                    "audio": ["33:9", 0],
                },
                "class_type": "SaveAudioMP3",
            }
            if audio_format == "mp3"
            else {
                "inputs": {
                    "filename_prefix": filename_prefix,
                    "audio": ["33:9", 0],
                },
                "class_type": "SaveAudio",
            }
        ),
    }

    if reference_filename:
        # Cover Mode: LoadAudio -> SheetSage2AudioToABC -> PreviewAny -> YuE2GenerateMusic
        effective_mode = mode if mode in {"full", "melody"} else "melody"
        wf["45"] = {
            "inputs": {"audio": reference_filename},
            "class_type": "LoadAudio",
        }
        wf["33:43"] = {
            "inputs": {"audio_encoder_name": ENCODER_NAME},
            "class_type": "AudioEncoderLoader",
        }
        wf["33:41"] = {
            "inputs": {
                "mode": effective_mode,
                "audio_encoder": ["33:43", 0],
                "audio": ["45", 0],
            },
            "class_type": "SheetSage2AudioToABC",
        }
        wf["33:44"] = {
            "inputs": {"source": ["33:41", 0]},
            "class_type": "PreviewAny",
        }
        abc_input: Any = ["33:44", 0]
    else:
        # Text-to-Music hoac ABC thu cong
        effective_mode = mode if mode in {"full", "melody", "off"} else "off"
        abc_input = abc_text.strip()
        if not abc_input:
            effective_mode = "off"

    wf["33:25"] = {
        "inputs": {
            "style": style,
            "lyrics": lyrics,
            "abc": abc_input,
            "seed": ["33:34", 0],
            "mode": effective_mode,
            "max_duration": max_duration,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 100,
            "repetition_penalty": 1.2,
            "cfg_scale": cfg_scale,
            "clip": ["33:15", 1],
        },
        "class_type": "YuE2GenerateMusic",
    }
    return wf


NODE_LABELS = {
    "45": "LoadAudio (Đọc file nhạc gốc)",
    "33:43": "AudioEncoderLoader (Nạp SheetSage2)",
    "33:41": "SheetSage2AudioToABC (Trích xuất giai điệu ABC)",
    "33:44": "PreviewAny (Hoàn tất ABC, giải phóng SheetSage2)",
    "33:15": "CheckpointLoaderSimple (Nạp YuE2 FP16)",
    "33:25": "YuE2GenerateMusic (Tạo semantic conditioning)",
    "33:5": "EmptyYuE2LatentAudio (Cấp phát latent)",
    "33:8": "KSampler (Flow matching)",
    "33:9": "VAEDecodeAudio (Giải mã audio 48 kHz)",
    "10": "SaveAudioAdvanced (Xuất file nhạc)",
}


async def run_comfy_job(job_id: str, workflow: Dict[str, Any], meta: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    client_id = str(uuid.uuid4())
    started = time.time()

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{COMFY_URL}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
            if resp.status_code >= 400:
                job["status"] = "error"
                job["error"] = resp.text
                return
            prompt_id = resp.json()["prompt_id"]
            job["prompt_id"] = prompt_id

        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] Đã gửi task {prompt_id} (seed={meta['seed']})")

        ws_closed_early = False
        try:
            async with websockets.connect(
                f"{COMFY_WS}?clientId={client_id}",
                max_size=None,
                ping_interval=None,
                ping_timeout=None,
                close_timeout=10,
            ) as ws:
                while True:
                    raw = await ws.recv()
                    if not isinstance(raw, str):
                        continue
                    ev = json.loads(raw)
                    etype = ev.get("type")
                    edata = ev.get("data", {})

                    if etype == "execution_error" and edata.get("prompt_id") == prompt_id:
                        msg = edata.get("exception_message", "Unknown ComfyUI error")
                        job["status"] = "error"
                        job["error"] = msg
                        job["logs"].append(f"❌ Lỗi tại node {edata.get('node_id')}: {msg}")
                        return

                    if etype == "progress" and edata.get("prompt_id") == prompt_id:
                        val = edata.get("value", 0)
                        mx = max(1, edata.get("max", 1))
                        job["step_progress"] = f"{val}/{mx}"
                        job["progress"] = round(val / mx * 100)

                    if etype == "executing" and edata.get("prompt_id") == prompt_id:
                        node_id = edata.get("node")
                        if node_id is None:
                            break
                        label = NODE_LABELS.get(str(node_id), f"Node {node_id}")
                        job["stage"] = label
                        job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] {label}")

                        # Giai phong SheetSage2 khoi RAM/VRAM ngay sau khi trich xuat xong ABC
                        if str(node_id) == "33:44":
                            try:
                                async with httpx.AsyncClient(timeout=15.0) as c2:
                                    await c2.post(f"{COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
                                job["logs"].append("🧹 Đã giải phóng bộ nhớ SheetSage2")
                            except Exception:
                                pass
        except websockets.ConnectionClosed as ws_err:
            ws_closed_early = True
            job["logs"].append(f"⚠️ WebSocket ngắt kết nối ({ws_err}); đang kiểm tra ComfyUI...")

        if ws_closed_early:
            # Fallback: neu ComfyUI van song, poll /history cho den khi xong
            alive_checks = 0
            while True:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    try:
                        await client.get(f"{COMFY_URL}/system_stats")
                    except Exception:
                        job["status"] = "error"
                        job["error"] = "ComfyUI đã dừng đột ngột (thường do hết RAM/VRAM trên T4). Hãy giảm max_duration xuống 90–120s hoặc steps 12–16 rồi chạy lại."
                        job["logs"].append(f"❌ {job['error']}")
                        return
                    hcheck = await client.get(f"{COMFY_URL}/history/{prompt_id}")
                    if prompt_id in hcheck.json():
                        break
                alive_checks += 1
                if alive_checks > 360:  # ~18 phut
                    job["status"] = "error"
                    job["error"] = "Quá thời gian chờ ComfyUI hoàn tất."
                    job["logs"].append(f"❌ {job['error']}")
                    return
                await asyncio.sleep(3)

        # Lay thong tin file output + ABC score tu /history/{prompt_id}
        async with httpx.AsyncClient(timeout=30.0) as client:
            hresp = await client.get(f"{COMFY_URL}/history/{prompt_id}")
            hdata = hresp.json().get(prompt_id, {})

        outputs = hdata.get("outputs", {})
        saved_files: List[Dict[str, Any]] = []
        abc_out = meta.get("abc", "")

        # Lay ABC tu node PreviewAny (33:44) neu co
        p_out = outputs.get("33:44", {})
        if "text" in p_out and p_out["text"]:
            abc_out = p_out["text"][0] if isinstance(p_out["text"], list) else str(p_out["text"])

        audio_out = outputs.get("10", {}).get("audio", [])
        for a in audio_out:
            fname = a.get("filename", "")
            sub = a.get("subfolder", "")
            src = (COMFY_DIR / "output" / sub / fname) if sub else (COMFY_OUTPUT / fname)
            dst = COMFY_OUTPUT / fname
            if src.exists() and src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            if dst.exists():
                saved_files.append({"filename": fname, "url": f"/audio/{fname}"})

        if not saved_files:
            # Fallback tim theo filename_prefix
            prefix = meta["filename_prefix"].split("/")[-1]
            for f in sorted(COMFY_OUTPUT.glob(f"{prefix}*"), key=lambda p: p.stat().st_mtime, reverse=True):
                saved_files.append({"filename": f.name, "url": f"/audio/{f.name}"})

        elapsed = round(time.time() - started, 1)
        history = load_history()
        tracks = []
        for idx, sf_item in enumerate(saved_files):
            item = {
                "id": f"{int(time.time() * 1000)}_{idx}",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "filename": sf_item["filename"],
                "url": sf_item["url"],
                "style": meta["style"],
                "lyrics": meta["lyrics"],
                "mode": meta["mode"],
                "seed": meta["seed"],
                "abc": abc_out,
                "reference": meta.get("reference") or "",
                "elapsed": elapsed,
            }
            history.insert(0, item)
            tracks.append(item)

        save_history(history[:100])
        job["status"] = "done"
        job["tracks"] = tracks
        job["abc"] = abc_out
        job["elapsed"] = elapsed
        job["logs"].append(f"✅ Hoàn tất trong {elapsed}s!")

    except asyncio.CancelledError:
        job["status"] = "cancelled"
        job["logs"].append("⏹ Đã hủy job.")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Ngoại lệ: {e}")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.get(f"{COMFY_URL}/system_stats")
        if r.status_code == 200:
            return {"status": "ok", "comfy": r.json()}
        return JSONResponse(status_code=503, content={"status": "error"})
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "offline", "error": str(e)})


@app.post("/api/free")
async def free_memory():
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(f"{COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/upload")
async def upload_reference(file: UploadFile = File(...)):
    ext = Path(file.filename or "ref.mp3").suffix or ".mp3"
    safe_name = f"ref_{int(time.time() * 1000)}{ext}"
    dst = COMFY_INPUT / safe_name
    with dst.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"filename": safe_name, "original": file.filename}


@app.post("/api/generate")
async def generate(
    style: str = Form(...),
    lyrics: str = Form(...),
    mode: str = Form("melody"),
    max_duration: int = Form(120),
    seed: int = Form(-1),
    steps: int = Form(20),
    sampler_name: str = Form("euler"),
    scheduler: str = Form("simple"),
    temperature: float = Form(1.0),
    cfg_scale: float = Form(1.0),
    audio_format: str = Form("mp3"),
    abc_text: str = Form(""),
    reference_filename: str = Form(""),
):
    if not style.strip() or not lyrics.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập đủ Style và Lyrics.")

    active_seed = random.randint(1, 2**31 - 1) if seed is None or int(seed) < 0 else int(seed)
    prefix = f"audio/yue2_{int(time.time())}_{active_seed}"

    wf = build_workflow(
        style=style.strip(),
        lyrics=lyrics.strip(),
        mode=mode.strip(),
        max_duration=int(max_duration),
        seed=active_seed,
        steps=int(steps),
        sampler_name=sampler_name.strip(),
        scheduler=scheduler.strip(),
        temperature=float(temperature),
        cfg_scale=float(cfg_scale),
        audio_format=audio_format.strip().lower(),
        filename_prefix=prefix,
        abc_text=abc_text,
        reference_filename=reference_filename.strip() or None,
    )

    job_id = uuid.uuid4().hex[:10]
    meta = {
        "style": style.strip(),
        "lyrics": lyrics.strip(),
        "mode": mode.strip(),
        "seed": active_seed,
        "abc": abc_text.strip(),
        "reference": reference_filename.strip(),
        "filename_prefix": prefix,
    }
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang khởi tạo workflow...",
        "progress": 0,
        "step_progress": "",
        "logs": [],
        "tracks": [],
        "error": "",
    }
    asyncio.create_task(run_comfy_job(job_id, wf, meta))
    return {"job_id": job_id, "seed": active_seed}


@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Không tìm thấy job.")
    return JOBS[job_id]


@app.post("/api/interrupt")
async def interrupt():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(f"{COMFY_URL}/interrupt")
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/library")
async def get_library():
    return {"items": load_history()}


@app.delete("/api/library/{track_id}")
async def delete_track(track_id: str):
    items = load_history()
    kept = []
    for it in items:
        if it.get("id") == track_id:
            p = COMFY_OUTPUT / it.get("filename", "")
            if p.exists():
                p.unlink()
        else:
            kept.append(it)
    save_history(kept)
    return {"ok": True}
