import asyncio
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

SEEDVC_DIR = Path("/content/seed-vc")
WORK_DIR = Path("/content/vc_workspace")
UPLOAD_DIR = WORK_DIR / "uploads"
SEP_DIR = WORK_DIR / "separated"
OUT_DIR = WORK_DIR / "outputs"
UI_DIR = Path("/content/seedvc_webui")

for d in (UPLOAD_DIR, SEP_DIR, OUT_DIR, UI_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Cover Studio — Demucs + Seed-VC (Colab T4)")
app.mount("/files/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/files/sep", StaticFiles(directory=str(SEP_DIR)), name="sep")
app.mount("/files/out", StaticFiles(directory=str(OUT_DIR)), name="out")

HISTORY_FILE = OUT_DIR / "history.json"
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


async def run_cmd(job: Dict[str, Any], cmd: List[str], cwd: Optional[str] = None) -> int:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    job["pid"] = proc.pid
    assert proc.stdout is not None
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            job["logs"].append(line)
            if len(job["logs"]) > 200:
                job["logs"] = job["logs"][-200:]
    return await proc.wait()


def trim_ref_if_needed(src: Path, dst: Path, max_sec: int = 25) -> Path:
    # Seed-VC hoat dong tot nhat voi mau giong sach 10-25 giay
    import subprocess
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-t", str(max_sec), "-ac", "1", "-ar", "44100", str(dst)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst if r.returncode == 0 and dst.exists() else src


async def task_separate(job_id: str, input_path: Path, stem_id: str, model_name: str) -> None:
    job = JOBS[job_id]
    try:
        job["stage"] = "Đang tách nhạc nền & vocal gốc (Demucs)..."
        job["progress"] = 15
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] Bắt đầu tách bằng {model_name}...")

        out_root = SEP_DIR / stem_id
        out_root.mkdir(parents=True, exist_ok=True)
        cmd = [
            "python3", "-m", "demucs",
            "--two-stems=vocals",
            "-n", model_name,
            "-o", str(out_root),
            str(input_path),
        ]
        rc = await run_cmd(job, cmd)
        if rc != 0:
            job["status"] = "error"
            job["error"] = f"Demucs lỗi (mã {rc}). Xem log chi tiết."
            return

        # Tim file vocals.wav & no_vocals.wav
        vocals = list(out_root.rglob("vocals.wav"))
        no_vocals = list(out_root.rglob("no_vocals.wav"))
        if not vocals or not no_vocals:
            job["status"] = "error"
            job["error"] = "Không tìm thấy file vocals.wav / no_vocals.wav sau khi tách."
            return

        rel_v = vocals[0].relative_to(SEP_DIR).as_posix()
        rel_b = no_vocals[0].relative_to(SEP_DIR).as_posix()

        job["result"] = {
            "stem_id": stem_id,
            "vocals_path": str(vocals[0]),
            "beat_path": str(no_vocals[0]),
            "vocals_url": f"/files/sep/{rel_v}",
            "beat_url": f"/files/sep/{rel_b}",
        }
        job["progress"] = 100
        job["stage"] = "✅ Đã tách xong!"
        job["status"] = "done"
        job["logs"].append(f"✅ Hoàn tất! Beat & Vocal gốc đã sẵn sàng.")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Ngoại lệ: {e}")


async def task_convert_and_mix(
    job_id: str,
    vi_vocal_path: Path,
    ref_voice_path: Path,
    beat_path: Optional[Path],
    diffusion_steps: int,
    cfg_rate: float,
    semi_tone_shift: int,
    auto_f0_adjust: bool,
    vocal_gain_db: float,
    beat_gain_db: float,
    audio_format: str,
) -> None:
    job = JOBS[job_id]
    started = time.time()
    try:
        # 1. Cat gon file ref voice <= 25s mono 44.1kHz de dat chat luong Seed-VC tot nhat
        job["stage"] = "Chuẩn bị mẫu giọng (Reference Voice)..."
        job["progress"] = 10
        ref_trimmed = UPLOAD_DIR / f"ref_trim_{job_id}.wav"
        ref_used = trim_ref_if_needed(ref_voice_path, ref_trimmed, max_sec=25)

        # 2. Chuyen doi vocal tieng Viet sang giong muc tieu bang Seed-VC (f0-condition True cho hat)
        vc_out_dir = OUT_DIR / f"vc_{job_id}"
        vc_out_dir.mkdir(parents=True, exist_ok=True)
        job["stage"] = f"Đang chuyển đổi giọng hát (Seed-VC, {diffusion_steps} steps)..."
        job["progress"] = 25
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] Chạy Seed-VC (f0-condition=True, shift={semi_tone_shift}, cfg={cfg_rate})...")

        cmd = [
            "python3", str(SEEDVC_DIR / "inference.py"),
            "--source", str(vi_vocal_path),
            "--target", str(ref_used),
            "--output", str(vc_out_dir),
            "--diffusion-steps", str(diffusion_steps),
            "--length-adjust", "1.0",
            "--inference-cfg-rate", str(cfg_rate),
            "--f0-condition", "True",
            "--auto-f0-adjust", "True" if auto_f0_adjust else "False",
            "--semi-tone-shift", str(semi_tone_shift),
            "--fp16", "True",
        ]
        rc = await run_cmd(job, cmd, cwd=str(SEEDVC_DIR))
        if rc != 0:
            job["status"] = "error"
            job["error"] = f"Seed-VC lỗi (mã {rc}). Kiểm tra log chi tiết."
            return

        wavs = sorted(vc_out_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not wavs:
            job["status"] = "error"
            job["error"] = "Không tìm thấy file vocal đầu ra từ Seed-VC."
            return
        converted_vocal = wavs[0]
        rel_vc = converted_vocal.relative_to(OUT_DIR).as_posix()
        job["logs"].append(f"✅ Chuyển giọng xong: {converted_vocal.name}")

        # 3. Auto-mix voi beat goc (neu co)
        ext = "mp3" if audio_format.lower() == "mp3" else "wav"
        final_name = f"cover_{int(time.time())}_{job_id}.{ext}"
        final_path = OUT_DIR / final_name

        if beat_path and beat_path.exists():
            job["stage"] = "Đang trộn Vocal + Beat gốc (ffmpeg)..."
            job["progress"] = 85
            filter_complex = (
                f"[0:a]volume={vocal_gain_db}dB[v];"
                f"[1:a]volume={beat_gain_db}dB[b];"
                f"[v][b]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[out]"
            )
            mix_cmd = [
                "ffmpeg", "-y",
                "-i", str(converted_vocal),
                "-i", str(beat_path),
                "-filter_complex", filter_complex,
                "-map", "[out]",
            ]
            if ext == "mp3":
                mix_cmd += ["-codec:a", "libmp3lame", "-b:a", "320k"]
            mix_cmd.append(str(final_path))
            rc_mix = await run_cmd(job, mix_cmd)
            if rc_mix != 0 or not final_path.exists():
                job["status"] = "error"
                job["error"] = "Trộn nhạc bằng ffmpeg thất bại."
                return
        else:
            # Khong co beat -> xuat thang vocal da doi giong
            if ext == "mp3":
                await run_cmd(job, ["ffmpeg", "-y", "-i", str(converted_vocal), "-b:a", "320k", str(final_path)])
            else:
                shutil.copy2(converted_vocal, final_path)

        elapsed = round(time.time() - started, 1)
        item = {
            "id": job_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "filename": final_name,
            "url": f"/files/out/{final_name}",
            "vocal_url": f"/files/out/{rel_vc}",
            "has_beat": bool(beat_path and beat_path.exists()),
            "steps": diffusion_steps,
            "cfg": cfg_rate,
            "shift": semi_tone_shift,
            "elapsed": elapsed,
        }
        history = load_history()
        history.insert(0, item)
        save_history(history[:100])

        job["result"] = item
        job["progress"] = 100
        job["stage"] = "✅ Hoàn tất!"
        job["elapsed"] = elapsed
        job["status"] = "done"
        job["logs"].append(f"🎉 Xong toàn bộ trong {elapsed}s!")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Ngoại lệ: {e}")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "seedvc_ready": (SEEDVC_DIR / "inference.py").exists(),
    }


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), role: str = Form("audio")):
    ext = Path(file.filename or "audio.mp3").suffix or ".mp3"
    safe = f"{role}_{int(time.time() * 1000)}{ext}"
    dst = UPLOAD_DIR / safe
    with dst.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {
        "filename": safe,
        "path": str(dst),
        "original": file.filename,
        "url": f"/files/uploads/{safe}",
    }


@app.post("/api/separate")
async def start_separate(
    song_path: str = Form(...),
    model_name: str = Form("htdemucs"),
):
    inp = Path(song_path)
    if not inp.exists():
        raise HTTPException(status_code=400, detail="Chưa tìm thấy file nhạc gốc.")
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "id": job_id,
        "kind": "separate",
        "status": "running",
        "stage": "Đang khởi tạo Demucs...",
        "progress": 5,
        "logs": [],
        "result": None,
        "error": "",
    }
    asyncio.create_task(task_separate(job_id, inp, f"stem_{int(time.time())}", model_name))
    return {"job_id": job_id}


@app.post("/api/convert")
async def start_convert(
    vi_vocal_path: str = Form(...),
    ref_voice_path: str = Form(...),
    beat_path: str = Form(""),
    diffusion_steps: int = Form(30),
    cfg_rate: float = Form(0.7),
    semi_tone_shift: int = Form(0),
    auto_f0_adjust: str = Form("false"),
    vocal_gain_db: float = Form(1.5),
    beat_gain_db: float = Form(-1.5),
    audio_format: str = Form("mp3"),
):
    vp = Path(vi_vocal_path)
    rp = Path(ref_voice_path)
    bp = Path(beat_path) if beat_path.strip() else None
    if not vp.exists():
        raise HTTPException(status_code=400, detail="Chưa upload vocal tiếng Việt.")
    if not rp.exists():
        raise HTTPException(status_code=400, detail="Chưa chọn hoặc upload giọng mẫu (Target Voice).")

    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "id": job_id,
        "kind": "convert",
        "status": "running",
        "stage": "Đang chuẩn bị Seed-VC...",
        "progress": 5,
        "logs": [],
        "result": None,
        "error": "",
    }
    asyncio.create_task(
        task_convert_and_mix(
            job_id,
            vp,
            rp,
            bp,
            int(diffusion_steps),
            float(cfg_rate),
            int(semi_tone_shift),
            auto_f0_adjust.lower() == "true",
            float(vocal_gain_db),
            float(beat_gain_db),
            audio_format,
        )
    )
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Không tìm thấy job.")
    return JOBS[job_id]


@app.get("/api/library")
async def get_library():
    return {"items": load_history()}


@app.delete("/api/library/{track_id}")
async def delete_track(track_id: str):
    items = load_history()
    kept = []
    for it in items:
        if it.get("id") == track_id:
            p = OUT_DIR / it.get("filename", "")
            if p.exists():
                p.unlink()
        else:
            kept.append(it)
    save_history(kept)
    return {"ok": True}
