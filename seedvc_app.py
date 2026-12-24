import asyncio
import json
import os
import random
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import websockets
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

SEEDVC_DIR = Path("/content/seed-vc")
COMFY_DIR = Path("/content/ComfyUI")
COMFY_INPUT = COMFY_DIR / "input"
COMFY_OUTPUT = COMFY_DIR / "output" / "audio"
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY_WS = os.environ.get("COMFY_WS", "ws://127.0.0.1:8188/ws")
CKPT_NAME = os.environ.get("YUE2_CKPT", "yue2_3b_fp16.safetensors")
ENCODER_NAME = os.environ.get("YUE2_ENCODER", "sheetsage2_bf16.safetensors")

WORK_DIR = Path("/content/vc_workspace")
UPLOAD_DIR = WORK_DIR / "uploads"
SEP_DIR = WORK_DIR / "separated"
OUT_DIR = WORK_DIR / "outputs"
UI_DIR = Path("/content/seedvc_webui")

for d in (UPLOAD_DIR, SEP_DIR, OUT_DIR, UI_DIR, COMFY_INPUT, COMFY_OUTPUT):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Cover VN — YuE2 + Demucs + Seed-VC")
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
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-t", str(max_sec), "-ac", "1", "-ar", "44100", str(dst)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst if r.returncode == 0 and dst.exists() else src


async def free_comfy_memory(job: Optional[Dict[str, Any]] = None) -> None:
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(f"{COMFY_URL}/free", json={"unload_models": True, "free_memory": True})
        if job is not None:
            job["logs"].append("🧹 Đã xả VRAM/RAM của ComfyUI")
    except Exception:
        pass


def build_yue2_workflow(
    *,
    style: str,
    lyrics: str,
    max_duration: int,
    seed: int,
    steps: int,
    cfg_scale: float,
    temperature: float,
    filename_prefix: str,
    reference_comfy_name: Optional[str] = None,
) -> Dict[str, Any]:
    wf: Dict[str, Any] = {
        "33:15": {"inputs": {"ckpt_name": CKPT_NAME}, "class_type": "CheckpointLoaderSimple"},
        "33:34": {"inputs": {"seed": seed}, "class_type": "SeedNode"},
        "33:18": {"inputs": {"conditioning": ["33:25", 0]}, "class_type": "ConditioningZeroOut"},
        "33:5": {"inputs": {"seconds": ["33:25", 1], "batch_size": 1}, "class_type": "EmptyYuE2LatentAudio"},
        "33:8": {
            "inputs": {
                "seed": ["33:34", 0],
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["33:15", 0],
                "positive": ["33:25", 0],
                "negative": ["33:18", 0],
                "latent_image": ["33:5", 0],
            },
            "class_type": "KSampler",
        },
        "33:9": {"inputs": {"samples": ["33:8", 0], "vae": ["33:15", 2]}, "class_type": "VAEDecodeAudio"},
        "10": {
            "inputs": {
                "filename_prefix": filename_prefix,
                "audio": ["33:9", 0],
            },
            "class_type": "SaveAudio",
        },
    }

    if reference_comfy_name:
        wf["45"] = {"inputs": {"audio": reference_comfy_name}, "class_type": "LoadAudio"}
        wf["33:43"] = {"inputs": {"audio_encoder_name": ENCODER_NAME}, "class_type": "AudioEncoderLoader"}
        wf["33:41"] = {
            "inputs": {"mode": "melody", "audio_encoder": ["33:43", 0], "audio": ["45", 0]},
            "class_type": "SheetSage2AudioToABC",
        }
        wf["33:44"] = {"inputs": {"source": ["33:41", 0]}, "class_type": "PreviewAny"}
        abc_input: Any = ["33:44", 0]
        mode_val = "melody"
    else:
        abc_input = ""
        mode_val = "off"

    wf["33:25"] = {
        "inputs": {
            "style": style,
            "lyrics": lyrics,
            "abc": abc_input,
            "seed": ["33:34", 0],
            "mode": mode_val,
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
    "45": "LoadAudio (Đọc bài gốc)",
    "33:43": "AudioEncoderLoader (SheetSage2)",
    "33:41": "SheetSage2AudioToABC (Chép giai điệu)",
    "33:44": "PreviewAny (Xong ABC → giải phóng SheetSage2)",
    "33:15": "CheckpointLoaderSimple (YuE2 FP16)",
    "33:25": "YuE2GenerateMusic (Sinh lời hát tiếng Việt)",
    "33:5": "EmptyYuE2LatentAudio",
    "33:8": "KSampler (Flow matching)",
    "33:9": "VAEDecodeAudio",
    "10": "SaveAudioAdvanced",
}


async def task_separate(job_id: str, input_path: Path, stem_id: str, model_name: str) -> None:
    job = JOBS[job_id]
    try:
        await free_comfy_memory(job)
        job["stage"] = "Đang tách Beat & Vocal gốc (Demucs)..."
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

        vocals = list(out_root.rglob("vocals.wav"))
        no_vocals = list(out_root.rglob("no_vocals.wav"))
        if not vocals or not no_vocals:
            job["status"] = "error"
            job["error"] = "Không tìm thấy vocals.wav / no_vocals.wav."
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
        job["stage"] = "✅ Đã tách xong Beat & Vocal gốc!"
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Ngoại lệ: {e}")


async def task_yue_generate_vocal(
    job_id: str,
    style: str,
    lyrics: str,
    max_duration: int,
    steps: int,
    cfg_scale: float,
    temperature: float,
    seed: int,
    song_path: Optional[Path],
    follow_melody: bool,
) -> None:
    job = JOBS[job_id]
    try:
        ref_comfy_name: Optional[str] = None
        if follow_melody and song_path and song_path.exists():
            ref_comfy_name = f"yue_ref_{job_id}{song_path.suffix or '.mp3'}"
            shutil.copy2(song_path, COMFY_INPUT / ref_comfy_name)

        prefix = f"audio/yue_vi_{int(time.time())}_{seed}"
        wf = build_yue2_workflow(
            style=style,
            lyrics=lyrics,
            max_duration=max_duration,
            seed=seed,
            steps=steps,
            cfg_scale=cfg_scale,
            temperature=temperature,
            filename_prefix=prefix,
            reference_comfy_name=ref_comfy_name,
        )

        job["stage"] = "Đang gửi yêu cầu sinh vocal tới YuE2..."
        job["progress"] = 10
        client_id = str(uuid.uuid4())
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{COMFY_URL}/prompt", json={"prompt": wf, "client_id": client_id})
            if resp.status_code >= 400:
                job["status"] = "error"
                job["error"] = resp.text
                return
            prompt_id = resp.json()["prompt_id"]

        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] YuE2 Task ID: {prompt_id} (seed={seed})")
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
                        job["status"] = "error"
                        job["error"] = edata.get("exception_message", "ComfyUI error")
                        job["logs"].append(f"❌ {job['error']}")
                        return
                    if etype == "progress" and edata.get("prompt_id") == prompt_id:
                        val = edata.get("value", 0)
                        mx = max(1, edata.get("max", 1))
                        job["progress"] = min(70, 15 + round(val / mx * 55))
                    if etype == "executing" and edata.get("prompt_id") == prompt_id:
                        nid = edata.get("node")
                        if nid is None:
                            break
                        label = NODE_LABELS.get(str(nid), f"Node {nid}")
                        job["stage"] = f"YuE2: {label}"
                        job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] {label}")
                        if str(nid) == "33:44":
                            await free_comfy_memory(job)
        except websockets.ConnectionClosed as ws_err:
            ws_closed_early = True
            job["logs"].append(f"⚠️ WS ngắt ({ws_err}), đang kiểm tra ComfyUI...")

        if ws_closed_early:
            for _ in range(300):
                async with httpx.AsyncClient(timeout=10.0) as client:
                    try:
                        await client.get(f"{COMFY_URL}/system_stats")
                    except Exception:
                        job["status"] = "error"
                        job["error"] = "ComfyUI bị dừng đột ngột (thường do hết RAM/VRAM). Hãy giảm thời lượng xuống 60–90s."
                        job["logs"].append(f"❌ {job['error']}")
                        return
                    hc = await client.get(f"{COMFY_URL}/history/{prompt_id}")
                    if prompt_id in hc.json():
                        break
                await asyncio.sleep(3)

        # Lay file audio YuE2 vua tao
        async with httpx.AsyncClient(timeout=30.0) as client:
            hdata = (await client.get(f"{COMFY_URL}/history/{prompt_id}")).json().get(prompt_id, {})

        audio_out = hdata.get("outputs", {}).get("10", {}).get("audio", [])
        yue_wav: Optional[Path] = None
        for a in audio_out:
            fname = a.get("filename", "")
            sub = a.get("subfolder", "")
            cand = (COMFY_DIR / "output" / sub / fname) if sub else (COMFY_OUTPUT / fname)
            if cand.exists():
                yue_wav = cand
                break

        if not yue_wav:
            p_short = prefix.split("/")[-1]
            cands = sorted(COMFY_OUTPUT.glob(f"{p_short}*"), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                yue_wav = cands[0]

        if not yue_wav or not yue_wav.exists():
            job["status"] = "error"
            job["error"] = "Không tìm thấy file audio đầu ra từ YuE2."
            return

        # Luon giai phong YuE2 khoi VRAM/RAM truoc khi tach vocal & chay Seed-VC
        await free_comfy_memory(job)

        # Copy vao OUT_DIR de nghe lai ban YuE2 tho
        raw_copy_name = f"yue_raw_{job_id}{yue_wav.suffix or '.flac'}"
        raw_copy_path = OUT_DIR / raw_copy_name
        shutil.copy2(yue_wav, raw_copy_path)

        # Tu dong tach rieng vocal tieng Viet sach bang Demucs
        job["stage"] = "Đang tách riêng vocal tiếng Việt từ bản YuE2 (Demucs)..."
        job["progress"] = 80
        vi_sep_root = SEP_DIR / f"yue_vi_{job_id}"
        vi_sep_root.mkdir(parents=True, exist_ok=True)
        rc = await run_cmd(job, [
            "python3", "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
            "-o", str(vi_sep_root), str(raw_copy_path),
        ])
        vi_vocals = list(vi_sep_root.rglob("vocals.wav"))
        if rc != 0 or not vi_vocals:
            # Fallback dung thang file YuE2 neu Demucs loi
            vi_vocal_path = raw_copy_path
            vi_vocal_url = f"/files/out/{raw_copy_name}"
        else:
            vi_vocal_path = vi_vocals[0]
            rel_v = vi_vocal_path.relative_to(SEP_DIR).as_posix()
            vi_vocal_url = f"/files/sep/{rel_v}"

        job["result"] = {
            "vi_vocal_path": str(vi_vocal_path),
            "vi_vocal_url": vi_vocal_url,
            "yue_raw_url": f"/files/out/{raw_copy_name}",
            "seed": seed,
        }
        job["progress"] = 100
        job["stage"] = "✅ Đã tạo xong vocal tiếng Việt bằng YuE2!"
        job["status"] = "done"
        job["logs"].append("✅ Sẵn sàng đưa sang Bước 3 (Seed-VC đổi giọng & trộn beat gốc).")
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
    vocal_gain_db: float,
    beat_gain_db: float,
    audio_format: str,
) -> None:
    job = JOBS[job_id]
    started = time.time()
    try:
        # Giai phong VRAM ComfyUI truoc khi chay Seed-VC
        await free_comfy_memory(job)

        job["stage"] = "Chuẩn bị mẫu giọng (Reference Voice)..."
        job["progress"] = 10
        ref_trimmed = UPLOAD_DIR / f"ref_trim_{job_id}.wav"
        ref_used = trim_ref_if_needed(ref_voice_path, ref_trimmed, max_sec=25)

        vc_out_dir = OUT_DIR / f"vc_{job_id}"
        vc_out_dir.mkdir(parents=True, exist_ok=True)
        job["stage"] = f"Đang đổi giọng hát (Seed-VC, {diffusion_steps} steps)..."
        job["progress"] = 25
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] Seed-VC (f0-condition=True, shift={semi_tone_shift}, cfg={cfg_rate})...")

        # Patch tu dong cho huggingface_hub >= 1.0 (bo proxies / resume_download khoi from_pretrained)
        bigvgan_py = SEEDVC_DIR / "modules" / "bigvgan" / "bigvgan.py"
        if bigvgan_py.exists():
            txt = bigvgan_py.read_text(encoding="utf-8")
            patched = txt.replace(
                "proxies: Optional[Dict],", "proxies: Optional[Dict] = None,"
            ).replace(
                "resume_download: bool,", "resume_download: bool = False,"
            )
            if patched != txt:
                bigvgan_py.write_text(patched, encoding="utf-8")
                job["logs"].append("🩹 Đã vá BigVGAN._from_pretrained cho huggingface_hub mới")

        cmd = [
            "python3", str(SEEDVC_DIR / "inference.py"),
            "--source", str(vi_vocal_path),
            "--target", str(ref_used),
            "--output", str(vc_out_dir),
            "--diffusion-steps", str(diffusion_steps),
            "--length-adjust", "1.0",
            "--inference-cfg-rate", str(cfg_rate),
            "--f0-condition", "True",
            "--auto-f0-adjust", "False",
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
            job["error"] = "Không tìm thấy file đầu ra từ Seed-VC."
            return
        converted_vocal = wavs[0]
        rel_vc = converted_vocal.relative_to(OUT_DIR).as_posix()

        ext = "mp3" if audio_format.lower() == "mp3" else "wav"
        final_name = f"cover_{int(time.time())}_{job_id}.{ext}"
        final_path = OUT_DIR / final_name

        if beat_path and beat_path.exists():
            job["stage"] = "Đang trộn Vocal + Beat gốc (ffmpeg)..."
            job["progress"] = 85
            fc = (
                f"[0:a]volume={vocal_gain_db}dB[v];"
                f"[1:a]volume={beat_gain_db}dB[b];"
                f"[v][b]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[out]"
            )
            mix_cmd = ["ffmpeg", "-y", "-i", str(converted_vocal), "-i", str(beat_path), "-filter_complex", fc, "-map", "[out]"]
            if ext == "mp3":
                mix_cmd += ["-codec:a", "libmp3lame", "-b:a", "320k"]
            mix_cmd.append(str(final_path))
            rc_mix = await run_cmd(job, mix_cmd)
            if rc_mix != 0 or not final_path.exists():
                job["status"] = "error"
                job["error"] = "Trộn nhạc bằng ffmpeg thất bại."
                return
        else:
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
        job["logs"].append(f"🎉 Hoàn tất trong {elapsed}s!")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Ngoại lệ: {e}")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    comfy_ok = False
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            comfy_ok = (await client.get(f"{COMFY_URL}/system_stats")).status_code == 200
    except Exception:
        comfy_ok = False
    return {
        "status": "ok",
        "comfy_ready": comfy_ok,
        "seedvc_ready": (SEEDVC_DIR / "inference.py").exists(),
    }


@app.post("/api/free")
async def api_free():
    await free_comfy_memory()
    return {"ok": True}


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), role: str = Form("audio")):
    ext = Path(file.filename or "audio.mp3").suffix or ".mp3"
    safe = f"{role}_{int(time.time() * 1000)}{ext}"
    dst = UPLOAD_DIR / safe
    with dst.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"filename": safe, "path": str(dst), "original": file.filename, "url": f"/files/uploads/{safe}"}


@app.post("/api/separate")
async def start_separate(song_path: str = Form(...), model_name: str = Form("htdemucs")):
    inp = Path(song_path)
    if not inp.exists():
        raise HTTPException(status_code=400, detail="Chưa tìm thấy file nhạc gốc.")
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"id": job_id, "kind": "separate", "status": "running", "stage": "Đang khởi tạo Demucs...", "progress": 5, "logs": [], "result": None, "error": ""}
    asyncio.create_task(task_separate(job_id, inp, f"stem_{int(time.time())}", model_name))
    return {"job_id": job_id}


@app.post("/api/yue_generate")
async def start_yue_generate(
    lyrics: str = Form(...),
    style: str = Form("sung in Vietnamese, clear Vietnamese pronunciation, accurate Vietnamese lyrics, emotional pop ballad vocal"),
    max_duration: int = Form(90),
    steps: int = Form(16),
    cfg_scale: float = Form(1.2),
    temperature: float = Form(0.8),
    seed: int = Form(-1),
    song_path: str = Form(""),
    follow_melody: str = Form("true"),
):
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập lời bài hát tiếng Việt.")
    active_seed = random.randint(1, 2**31 - 1) if seed is None or int(seed) < 0 else int(seed)
    sp = Path(song_path) if song_path.strip() else None
    fm = follow_melody.lower() == "true"
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"id": job_id, "kind": "yue", "status": "running", "stage": "Đang chuẩn bị YuE2...", "progress": 5, "logs": [], "result": None, "error": ""}
    asyncio.create_task(
        task_yue_generate_vocal(
            job_id, style.strip(), lyrics.strip(), int(max_duration),
            int(steps), float(cfg_scale), float(temperature), active_seed, sp, fm
        )
    )
    return {"job_id": job_id, "seed": active_seed}


@app.post("/api/convert")
async def start_convert(
    vi_vocal_path: str = Form(...),
    ref_voice_path: str = Form(...),
    beat_path: str = Form(""),
    diffusion_steps: int = Form(30),
    cfg_rate: float = Form(0.7),
    semi_tone_shift: int = Form(0),
    vocal_gain_db: float = Form(1.5),
    beat_gain_db: float = Form(-1.5),
    audio_format: str = Form("mp3"),
):
    vp = Path(vi_vocal_path)
    rp = Path(ref_voice_path)
    bp = Path(beat_path) if beat_path.strip() else None
    if not vp.exists():
        raise HTTPException(status_code=400, detail="Chưa có vocal tiếng Việt (tạo bằng YuE2 hoặc upload).")
    if not rp.exists():
        raise HTTPException(status_code=400, detail="Chưa chọn giọng mẫu (dùng vocal gốc hoặc upload).")

    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"id": job_id, "kind": "convert", "status": "running", "stage": "Đang chuẩn bị Seed-VC...", "progress": 5, "logs": [], "result": None, "error": ""}
    asyncio.create_task(
        task_convert_and_mix(
            job_id, vp, rp, bp, int(diffusion_steps), float(cfg_rate),
            int(semi_tone_shift), float(vocal_gain_db), float(beat_gain_db), audio_format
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
