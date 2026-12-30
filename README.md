# Teacher Lecture Studio (V4.2 Lean — GTX 1650 + Google Colab Free T4)

Automated post-production pipeline for full-length (30–90 min) teacher tablet/iPad explanation lectures (`1920×1080`, `16:9`) with custom per-teacher branding, Zero-Copy CUDA compositing, SNR-gated broadcast audio (`-14 LUFS`, `-2.6 dBTP` pre-AAC headroom), anti-hallucination Batched GPU Whisper, and Gemini micro-chapters.

## Zero-Bandwidth Google Colab Workflow (`$0` GPU, `0 MB` Home Bandwidth)
1. Upload private assets once to Google Drive under `Mutafoq_Lecture_Studio/`:
   - `fonts/thmanyah/fonts/thmanyah-sans/woff2/` & `thmanyah-serif-display/woff2/`
   - `teachers/<slug>/config.json` (using relative `logo_path` and `plate_path`)
   - `outputs/<slug>/` (destination folder for finished videos, QA grids, chapters, and SRTs)
2. Open `colab/Teacher_Lecture_Studio_Colab.ipynb` in Google Colab with **Runtime → T4 GPU**.
3. Optional: add `GEMINI_API_KEY` inside **Colab Secrets** for automatic exam micro-chapters.
4. Paste the raw Google Drive folder URL and click **Run All**. Uses **100% Drive API v3** (zero `drive.mount` FUSE), installs driver-matched BtbN FFmpeg + `google-chrome-stable.deb` + pinned `cuDNN 9`, runs strict fail-loud GPU probes, processes **one FAT32 split group at a time**, verifies MD5 + size before deleting local files, and outputs ready Drive links in `mutafoq_import_links.txt`.

## Hardware Auto-Profile (`scripts/hw_profile.py`)
- **`local_4gb`** (Windows GTX 1650 4 GB): `W=4`, `df_workers=4`, `chrome_workers=4`, Whisper `int8_float16 bsz=10`, H.264 `-bf 2`, HEVC `-bf 0`.
- **`colab_t4`** (Colab Free T4 16 GB, 2 vCPU): `W=2`, `df_workers=2`, `chrome_workers=2`, `cpu_fallback_sem=1`, Whisper `float16 bsz=16`, H.264/HEVC `-bf 2`.

## Local Windows Workflow
```powershell
python scripts/edit_lecture.py \
  --config path/to/teacher.json \
  --tablet path/to/screen.mp4 \
  --cam path/to/camera.MOV \
  --lesson-title "Unit 1: مراجعة الكلمات" \
  --profile fast-h264-gpu \
  --transcribe --gemini-analyze \
  --out output.mp4
```

## License & Privacy Notice
This public repository contains **code only** — no API keys, no teacher recordings, no client logos/plates, and no proprietary fonts. Verify commercial licensing for the Thmanyah font family separately at `https://font.thmanyah.com/licenses`.
