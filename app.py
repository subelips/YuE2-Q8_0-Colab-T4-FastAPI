import asyncio
import json
import os
import random
import re
import shutil
import time
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any, Dict, List

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path("/content/yue2.cpp")
BUILD = ROOT / "build"
MODELS = ROOT / "models"
ADAPTERS_DIR = ROOT / "adapters"
OUT_DIR = Path("/content/outputs")
TMP_DIR = Path("/content/yue2_webui/tmp")
UI_DIR = Path("/content/yue2_webui")

for d in (OUT_DIR, TMP_DIR, ADAPTERS_DIR):
    d.mkdir(parents=True, exist_ok=True)

YUE_SERVER_URL = os.environ.get("YUE_SERVER_URL", "http://127.0.0.1:8087")
BACKBONE_GGUF = MODELS / "YuE2-3B-Q8_0.gguf"
TRANSCRIBER_GGUF = MODELS / "SheetSage2-Q8_0.gguf"
TOKENIZER_GGUF = MODELS / "yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0.gguf"

app = FastAPI(title="YuE2-Q8_0 Studio (FastAPI)")
app.mount("/outputs", StaticFiles(directory=str(OUT_DIR)), name="outputs")

HISTORY_FILE = OUT_DIR / "history.json"
JOB_CACHE: Dict[str, Dict[str, Any]] = {}


def load_history() -> List[Dict[str, Any]]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(items: List[Dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_multipart_mixed(content_type: str, body: bytes) -> List[Dict[str, Any]]:
    # Tach cac cap (JSON replay request, audio bytes) tu response multipart/mixed cua yue-server
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw)
    tracks: List[Dict[str, Any]] = []
    if not msg.is_multipart():
        return tracks

    current_meta: Dict[str, Any] = {}
    for part in msg.iter_parts():
        ctype = part.get_content_type()
        payload = part.get_payload(decode=True) or b""
        if "json" in ctype:
            try:
                current_meta = json.loads(payload.decode("utf-8", errors="replace"))
            except Exception:
                current_meta = {}
        elif ctype.startswith("audio/") or "octet-stream" in ctype:
            ext = "wav" if "wav" in ctype else "mp3"
            tracks.append({"meta": current_meta, "audio": payload, "ext": ext, "ctype": ctype})
            current_meta = {}
    return tracks


@app.get("/", response_class=HTMLResponse)
async def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{YUE_SERVER_URL}/health")
            props = await client.get(f"{YUE_SERVER_URL}/props")
        return {
            "status": "ok",
            "yue_server": r.json() if r.status_code == 200 else {"status": "error"},
            "props": props.json() if props.status_code == 200 else {},
        }
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "offline", "error": str(e)})


@app.get("/api/adapters")
async def list_adapters():
    items = []
    if ADAPTERS_DIR.exists():
        for p in sorted(ADAPTERS_DIR.iterdir()):
            if p.name.startswith("."):
                continue
            if p.is_file() and p.suffix in {".safetensors", ".gguf", ".pt", ".bin"}:
                items.append(p.name)
            elif p.is_dir() and (p / "adapter_config.json").exists():
                items.append(p.name)
    return {"adapters": items}


@app.get("/api/library")
async def get_library():
    return {"items": load_history()}


@app.delete("/api/library/{track_id}")
async def delete_track(track_id: str):
    items = load_history()
    kept = []
    for it in items:
        if it.get("id") == track_id:
            audio_file = OUT_DIR / it.get("filename", "")
            if audio_file.exists():
                audio_file.unlink()
            meta_file = OUT_DIR / it.get("meta_filename", "")
            if meta_file.exists():
                meta_file.unlink()
        else:
            kept.append(it)
    save_history(kept)
    return {"ok": True}


@app.post("/api/synth")
async def submit_synth(payload: Dict[str, Any]):
    if payload.get("seed") is None or int(payload.get("seed", -1)) < 0:
        payload["seed"] = random.randint(1, 2**31 - 1)
    if not payload.get("output_format"):
        payload["output_format"] = "mp3"

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(f"{YUE_SERVER_URL}/synth", json=payload)
        if r.status_code >= 400:
            raise HTTPException(status_code=r.status_code, detail=r.text)
        data = r.json()
        return {"job_id": data.get("id") or data.get("job_id"), "raw": data, "request": payload}
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Không kết nối được yue-server: {e}")


@app.get("/api/job/{job_id}")
async def poll_job(job_id: str):
    if job_id in JOB_CACHE:
        return JOB_CACHE[job_id]

    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.get(f"{YUE_SERVER_URL}/job", params={"id": job_id})
        if r.status_code >= 400:
            raise HTTPException(status_code=r.status_code, detail=r.text)
        status_data = r.json()

        state = str(status_data.get("status", "")).lower()
        if state in {"done", "completed", "finished", "ok"}:
            res = await client.get(f"{YUE_SERVER_URL}/job", params={"id": job_id, "result": "1"}, timeout=300.0)
            if res.status_code >= 400:
                raise HTTPException(status_code=res.status_code, detail=res.text)

            ctype = res.headers.get("content-type", "")
            tracks = parse_multipart_mixed(ctype, res.content)
            saved_tracks = []
            history = load_history()

            for idx, tr in enumerate(tracks):
                ts = int(time.time() * 1000)
                track_id = f"{ts}_{job_id}_{idx}"
                ext = tr["ext"]
                filename = f"yue2_{track_id}.{ext}"
                meta_filename = f"yue2_{track_id}.json"

                (OUT_DIR / filename).write_bytes(tr["audio"])
                (OUT_DIR / meta_filename).write_text(
                    json.dumps(tr["meta"], ensure_ascii=False, indent=2), encoding="utf-8"
                )

                item = {
                    "id": track_id,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "filename": filename,
                    "meta_filename": meta_filename,
                    "url": f"/outputs/{filename}",
                    "style": tr["meta"].get("style", ""),
                    "lyrics": tr["meta"].get("lyrics", ""),
                    "abc": tr["meta"].get("abc", ""),
                    "seed": tr["meta"].get("seed", ""),
                    "cot": tr["meta"].get("cot", ""),
                    "has_semantic": bool(tr["meta"].get("semantic_tokens")),
                    "replay_json": tr["meta"],
                }
                history.insert(0, item)
                saved_tracks.append(item)

            save_history(history[:100])
            result_payload = {"status": "done", "tracks": saved_tracks, "raw": status_data}
            JOB_CACHE[job_id] = result_payload
            return result_payload

        return {"status": state or "running", "raw": status_data}


@app.post("/api/job/{job_id}/cancel")
async def cancel_job(job_id: str):
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.post(f"{YUE_SERVER_URL}/job", params={"id": job_id, "cancel": "1"})
    return {"ok": r.status_code < 400, "detail": r.text}


@app.get("/api/logs")
async def stream_logs():
    async def event_gen():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("GET", f"{YUE_SERVER_URL}/logs") as r:
                    async for chunk in r.aiter_text():
                        yield chunk
        except Exception as e:
            yield f"data: [Log stream disconnected: {e}]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/plan")
async def plan_abc(payload: Dict[str, Any]):
    # Chay rieng ./build/yue-plan de tao ABC score truoc khi render audio
    ts = int(time.time() * 1000)
    req_path = TMP_DIR / f"plan_{ts}.json"
    out_abc = TMP_DIR / f"plan_{ts}.abc"
    req_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    cmd = [
        str(BUILD / "yue-plan"),
        "--model", str(BACKBONE_GGUF),
        "--request", str(req_path),
        "--out", str(out_abc),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0 or not out_abc.exists():
        raise HTTPException(status_code=500, detail=(stderr or stdout).decode("utf-8", errors="replace")[-1500:])

    abc_text = out_abc.read_text(encoding="utf-8", errors="replace")
    req_path.unlink(missing_ok=True)
    out_abc.unlink(missing_ok=True)
    return {"abc": abc_text}


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    melody_only: bool = Form(True),
):
    # Chuyen MP3/WAV thanh ban nhac ABC bang SheetSage2-Q8_0 (ho tro Cover)
    if not TRANSCRIBER_GGUF.exists():
        raise HTTPException(status_code=400, detail="Chưa có file SheetSage2-Q8_0.gguf trong models/")

    ts = int(time.time() * 1000)
    suffix = Path(file.filename or "audio.mp3").suffix or ".mp3"
    in_path = TMP_DIR / f"tr_{ts}{suffix}"
    out_abc = TMP_DIR / f"tr_{ts}.abc"
    with in_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    cmd = [
        str(BUILD / "yue-transcribe"),
        "--model", str(TRANSCRIBER_GGUF),
        "--audio", str(in_path),
        "--out", str(out_abc),
    ]
    if melody_only:
        cmd.append("--melody-only")

    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()
    in_path.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_abc.exists():
        raise HTTPException(status_code=500, detail=(stderr or stdout).decode("utf-8", errors="replace")[-1500:])

    abc_text = out_abc.read_text(encoding="utf-8", errors="replace")
    out_abc.unlink(missing_ok=True)
    return {"abc": abc_text, "cot": "melody" if melody_only else "full"}


@app.post("/api/tokenize")
async def tokenize_audio(file: UploadFile = File(...)):
    # Trich xuat semantic_tokens (25 token/giay) bang Mothersuperior v9 tokenizer
    if not TOKENIZER_GGUF.exists():
        raise HTTPException(status_code=400, detail="Chưa có file yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0.gguf trong models/")

    ts = int(time.time() * 1000)
    suffix = Path(file.filename or "audio.mp3").suffix or ".mp3"
    in_path = TMP_DIR / f"tok_{ts}{suffix}"
    out_csv = TMP_DIR / f"tok_{ts}.csv"
    with in_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    cmd = [
        str(BUILD / "yue-tokenize"),
        "--model", str(TOKENIZER_GGUF),
        "--audio", str(in_path),
        "--out", str(out_csv),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()
    in_path.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_csv.exists():
        raise HTTPException(status_code=500, detail=(stderr or stdout).decode("utf-8", errors="replace")[-1500:])

    raw = out_csv.read_text(encoding="utf-8", errors="replace").strip()
    out_csv.unlink(missing_ok=True)
    tokens = [int(x.strip()) for x in re.split(r"[\s,]+", raw) if x.strip().isdigit()]
    return {"semantic_tokens": tokens, "count": len(tokens)}
