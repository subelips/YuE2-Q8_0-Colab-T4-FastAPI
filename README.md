# YuE2 Studio (ComfyUI FP16 + FastAPI) — Google Colab T4

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subelips/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/YuE2_Q8_0_Colab_T4_FastAPI.ipynb)

Chạy **YuE2-3B** trên **GPU Tesla T4** miễn phí của Google Colab qua backend **ComfyUI headless** (tối ưu từ [`YuE2 Cover Music Studio`](https://github.com/AICHUCKY/Ai-with-Chucky-Colab-Notebooks/blob/main/YuE2%20Cover%20Music%20Studio.ipynb)), **không cần biên dịch C++/CUDA** nên cài đặt rất nhanh, kèm **Web UI xây bằng FastAPI** và **Pinggy Tunnel**.

## Tính năng
- **Text-to-Music / Lyrics-to-Song** (48 kHz stereo, xuất MP3 320k / WAV / FLAC)
- **AI Music Cover** (Upload MP3/WAV/FLAC → `SheetSage2AudioToABC` → `YuE2GenerateMusic`)
- **Preset thể loại & giọng hát** (`Acoustic Folk`, `Synthwave`, `Jazz Lounge`, `Deep Male Baritone`, `Airy Dream-Pop Female Soprano`...)
- **Chỉnh sửa ABC Score thủ công** & **nạp lại cấu hình** từ thư viện bài hát
- **Tối ưu RAM/VRAM cho Colab Free T4:**
  - `MALLOC_TRIM_THRESHOLD_=65536`
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  - Cờ ComfyUI: `--force-fp16 --reserve-vram 1.0 --dont-upcast-attention`
  - Tự gọi `POST /free` giải phóng `SheetSage2` ngay sau khi trích xuất ABC xong
- **Public URL bằng Pinggy:** `ssh -p 443 -R0:localhost:8000 free.pinggy.io`

## Cách sử dụng
1. Nhấn nút **Open In Colab** ở trên.
2. Vào **Runtime → Change runtime type → T4 GPU**.
3. Chạy lần lượt từ **Cell 1** đến **Cell 4** (tất cả đều hiện log realtime).
4. Nhấn vào đường link `https://....a.free.pinggy.link` hiện ra ở Cell 4 để mở giao diện Web UI.

## Cấu trúc mã nguồn
- `YuE2_Q8_0_Colab_T4_FastAPI.ipynb` — Notebook Google Colab hoàn chỉnh (4 cell)
- `app.py` — Backend FastAPI điều khiển ComfyUI qua HTTP + WebSocket
- `index.html` — Giao diện Web UI (Cover, Text-to-Music, Preset thể loại/giọng, Progress bar, Log & Thư viện)
