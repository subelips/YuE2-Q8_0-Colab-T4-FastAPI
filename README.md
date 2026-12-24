# YuE2-Q8_0 Studio (FastAPI + `yue2.cpp`) — Google Colab T4

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subelips/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/YuE2_Q8_0_Colab_T4_FastAPI.ipynb)

Chạy **YuE2-3B** bản **GGUF `Q8_0`** (`ServeurpersoCom/yue2.cpp`) mượt mà trên **GPU Tesla T4** miễn phí của Google Colab (không bị OOM ở bước VAE Decode như bản PyTorch FP16), kèm **Web UI xây bằng FastAPI** và **Pinggy Tunnel**.

## Tính năng
- **Text-to-Music / Lyrics-to-Song** (48 kHz stereo, xuất MP3 hoặc WAV)
- **Chế độ lập kế hoạch (CoT):** `off`, `melody`, `full` + chỉnh sửa trực tiếp bản nhạc **ABC Score** (`yue-plan`)
- **Cover / Transcribe:** trích xuất giai điệu/hợp âm ABC từ file MP3/WAV bằng `SheetSage2-Q8_0` + `MERT-v2-FullSong-Q8_0` (`yue-transcribe`)
- **Audio Tokenizer / Replay:** trích xuất `semantic_tokens` bằng `yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0` (`yue-tokenize`) để re-render nhanh
- **LoRA gắn sẵn:** `nar_lora_joint_v4.bf16.safetensors` trong thư mục `adapters/`
- **Ổn định trên GPU T4:** gắn sẵn `--max-seq 8192 --no-fa --clamp-fp16`
- **Public URL bằng Pinggy:** `ssh -p 443 -R0:localhost:8000 free.pinggy.io`

## Cách sử dụng
1. Nhấn nút **Open In Colab** ở trên.
2. Vào **Runtime → Change runtime type → T4 GPU**.
3. Chạy lần lượt từ **Cell 1** đến **Cell 4**.
4. Nhấn vào đường link `https://....a.free.pinggy.link` hiện ra ở Cell 4 để mở giao diện Web UI.

## Cấu trúc mã nguồn
- `YuE2_Q8_0_Colab_T4_FastAPI.ipynb` — Notebook Google Colab hoàn chỉnh (4 cell)
- `app.py` — Backend FastAPI kết nối `yue-server` và CLI tools (`yue-plan`, `yue-transcribe`, `yue-tokenize`)
- `index.html` — Giao diện Web UI (Preset, ABC Score, Cover, Semantic Tokens, LoRA, Thư viện & Log realtime)
