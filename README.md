# Teacher Lecture Studio (V4.1 — Cross-Platform CUDA + Google Colab Free T4)

Automated post-production pipeline for full-length (30–90 min) teacher tablet/iPad explanation lectures (`1920×1080`, `16:9`) with custom per-teacher branding, Zero-Copy CUDA compositing, SNR-gated broadcast audio (`-14 LUFS`, `-2.6 dBTP` pre-AAC headroom), anti-hallucination Batched GPU Whisper, and Gemini micro-chapters.

## Zero-Bandwidth Google Colab Workflow (`$0` GPU, `0 MB` Home Bandwidth)
1. Upload your private assets once to Google Drive under `Mutafoq_Lecture_Studio/`:
   - `fonts/thmanyah/fonts/thmanyah-sans/woff2/` & `thmanyah-serif-display/woff2/`
   - `teachers/<slug>/config.json` (or `teacher_*.json`) using relative `logo_path` and `plate_path`
   - `outputs/<slug>/` (destination folder for finished videos, QA grids, chapters, and SRTs)
2. Open `colab/Teacher_Lecture_Studio_Colab.ipynb` in Google Colab with **Runtime → T4 GPU**.
3. Optional: add `GEMINI_API_KEY` inside **Colab Secrets** for automatic exam micro-chapters.
4. Paste the raw Google Drive folder URL and click **Run All**. Camera chunks are downloaded **one FAT32 split group at a time**, rendered, saved to Drive, and immediately deleted from local SSD.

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

## Environment Variables (Optional Overrides)
- `GEMINI_API_KEY`: Gemini API key for chapter/Reel/context analysis (never commit `.env`!)
- `DEEPFILTER_BIN`: Path to `deep-filter` binary
- `CHROME_BIN`: Path to Chrome/Chromium executable
- `THMANYAH_FONT_ROOT`: Root directory containing Thmanyah `.woff2` fonts
- `WHISPER_PY`: Python interpreter with `faster-whisper` installed

## License & Privacy Notice
This public repository contains **code only** — no API keys, no teacher recordings, no client logos/plates, and no proprietary fonts. Verify commercial licensing for the Thmanyah font family separately at `https://font.thmanyah.com/licenses`.
