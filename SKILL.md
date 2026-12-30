---
name: teacher-lecture-studio
description: Automated end-to-end editing skill (V4.1 Cross-Platform Windows + Linux/Colab) for full-length (30–90 min) teacher tablet/iPad explanation lectures (1920x1080, 16:9). Pure Zero-Copy CUDA compositing (NVDEC cuvid crop → scale_cuda → transpose_cuda → overlay_cuda → masked GPU progress bar → h264_nvenc p2 -bf 2, W=4), SNR-gated 1-pass Broadcast Audio (-14 LUFS / -2.6 dBTP pre-AAC headroom, 4x parallel DFN3 when noisy), constant-fps CUDA motion scan, Phase 1 4-way DAG with anti-hallucination Batched GPU Whisper + Gemini 3.5 Flash-Lite micro-chapters, Thmanyah Serif Display + Sans bidi-safe overlays, polished intro + Lower-Third, Google Colab Free T4 zero-bandwidth streaming batch mode (`colab/colab_batch.py`), and smart folder scanner / auto-batch mode.
---

# Teacher Lecture Studio (V4.1 — Cross-Platform CUDA + Colab T4)

Repeatable, ultra-fast, multi-teacher post-production pipeline for **full 30–90 minute tablet explanation lectures** (`1920×1080`, `16:9`).

> **Thmanyah Font License Note:** Verify commercial license at `https://font.thmanyah.com/licenses` before platform-wide commercial deployment.

## Architecture (3 Confidence Tiers)

- **Tier 0 — Deterministic Auto-Apply (Always On):**
  - **Layout (Single Punch-Out Custom Plate — Zero Overlap, 100% Per-Teacher Brand):**
    - Accepts a single `1920×1080` custom Nano Banana / Figma frame plate (`design_pack.plate_path`) and punches exact transparent rounded cutouts for `cam_box`, `tab_box`, AND `progress_rail` via SVG `<mask>` once per chapter (`frame_ch{i}.png`), with baked 7% warm PDF glaze (`0ms` GPU overhead!).
    - Loads **`Thmanyah Serif Display`** (titles, Lower-Third) & **`Thmanyah Sans`** (body/meta/chapter list), with **`dir="auto"` 2-line wrap** so Arabic stays Arabic and English stays English (NO forced translation).
    - Teacher-owned brand ribbon & logo (**ZERO Mutafoq logo**), plus live mint progress bar sprites (`pbar_fill.png` + sliding `pbar_cover.png`) inside the exact plate groove.
  - **Sync & Clock-Drift Fix (`scripts/audio_pipeline.py`):**
    - Windowed fast dual-gate confidence (**`z >= 8.0` AND primary/sidelobe peak ratio `>= 1.5`** outside `±0.5s` guard band — blocks false-positive sync matches on unrelated recordings!) **FFT Cross-Correlation** (`~1.9s` on 12-min clip) at start (`90s`, widens to `300s`) and end (`45s` up to `0.5s` before EOF).
    - Verified matching sign on **BOTH** cam video and cam audio (`lag < 0` → trim cam; `lag > 0` → delay cam).
    - Clock-drift ratio mirrored to **BOTH** cam video (`setpts=PTS*ratio`) and cam audio (`asetrate=48000/ratio,aresample=48000`).
  - **V4 SNR-Gated 1-Pass Audio Mastering:**
    - Auto-picks cleanest mic via SNR (`cam` vs `tablet`, or explicit `--mic`).
    - **SNR-gated:** skips `DeepFilterNet 3` when `SNR >= 38 dB` (unless `--force-denoise` or `--reverb-rescue`) and folds gentle `afftdn=nr=6:nf=-45:tn=1` into the **single** `asplit=2` align + EQ/De-Esser/Comp/4×Limiter + `loudnorm` measure pass!
    - Noisy mics (`SNR < 38 dB`): runs **`4×` parallel `DeepFilterNet 3`** (`-D -a 15`, adds `--pf` only under `--reverb-rescue`).
    - When linear headroom fits (`TP <= -2.0 dBTP`), folds exact scalar gain directly inside streaming `splice_pcm_edl()` (zero extra WAV pass!).
  - **V4 Pure Zero-Copy CUDA Compositor (`scripts/edit_lecture.py`):**
    - **Phase 1 4-way DAG:** `[SNR-Gated 1-Pass Audio ‖ Constant-FPS CUDA Motion Scan ‖ Intro 1.10× + Lower-Third ‖ Overlapped GPU Whisper]` run concurrently.
    - **Zero-Copy GPU Pipeline (`W=4` parallel workers):** NVDEC `hevc_cuvid -crop` / `h264_cuvid -crop` → `scale_cuda(bgr0→yuv420p)` → `transpose_cuda=clock` (if `rotate_cw=90`) → `overlay_cuda` (punched-out `yuva420p` frame PNG on `yuv420p` `#F3F0E3` CUDA canvas) → sliding GPU progress bar → **`h264_nvenc -preset p2 -cq 28 -bf 2`** (~30% smaller output for streaming/LMS import; NO `-pix_fmt yuv420p` on output!). Auto-falls back per-segment to CPU `YUV420p` if any CUDA filter fails.
    - **Cross-Platform (Windows + Linux/Colab):** OS-aware binary/font resolvers (`DEEPFILTER_BIN`, `CHROME_BIN`, `THMANYAH_FONT_ROOT`, `WHISPER_PY`) + relative teacher config path resolution + Chromium `--no-sandbox` on Linux.
    - **Google Colab Free T4 Cloud Factory (`colab/`):** `colab/colab_batch.py` + `colab/Teacher_Lecture_Studio_Colab.ipynb` stream raw camera chunks one FAT32 split group at a time directly from Google Drive (0 MB home internet bandwidth), save compact MP4s + QA grids to Drive, delete raw chunks immediately, and emit `mutafoq_import_links.txt`.
    - **Stage 6 overlapped AAC encode + `-vn` loudness QA** run in parallel with video rendering, finishing with a pure `-c:v copy -c:a copy` mux!
    - **Constant-fps CUDA motion scan (`analyze_tablet_motion`):** `-hwaccel cuda` + `scale_cuda=320:180:format=nv12,hwdownload,format=nv12,fps=2.0,format=gray` with proportional NumPy crop (NO variable-GOP `-skip_frame nokey` drift — 100% exact timestamps!).
    - **Full-screen intro video:** default **`--intro-rotate-cw 0`**, `1.10×` crop + subtle contrast grade + 6s `intro_lower_third.png` (`Thmanyah Serif Display`).
    - **Multi-part Canon DSLR lossless concat** (`--cam part1.MOV part2.MOV`), **folder scanner** (`--scan-folder`), and **unattended auto-batch** (`--auto-batch`).
- **Tier 1 — Non-Destructive Metadata (Auto-Apply):**
  - **Anti-hallucination Batched GPU Whisper:** `large-v3-turbo` (`cuda`, `int8_float16`, `batch_size=10`, `beam_size=1`) with `condition_on_previous_text=False`, `repetition_penalty=1.15`, `no_repeat_ngram_size=3`, `hallucination_silence_threshold=1.5` + degenerate loop filter (`0` runaway loops!).
  - **Parallel Gemini `3.5-flash-lite` micro-chapters:** `thinkingBudget=0`, `timeout=120s`, integer `[t=XXXs]` transcript tags + strict `[0, total_end - 15s]` timestamp validation, `4–8` concise exam-searchable chapters (`<=28 chars`, no forced translation, `min_gap_sec=35s` for `<25m`).
- **Tier 2 — Flag-Only Review (`<stem>_review_edl.html`, Never Auto-Deletes!):**
  - Flags retake/slip cue phrases, repeated sentence openings, remapped frozen tablet spans, low-confidence sync, and low-SNR audio with tablet keyframe thumbnails.
  - Optional `--gemini-analyze` loads `GEMINI_API_KEY` from env or `C:\Users\moham\.config\teacher-lecture-studio\.env` (strictly via `x-goog-api-key` header — never logged or placed in URLs!).

## Real-World Camera Note (Canon DSLR FAT32 Splits)
Canon DSLR cameras split recordings above 4 GB into sequential `.MOV` chunks (`MVI_0117.MOV`, `MVI_0118.MOV`, `MVI_0119.MOV`...) and often have a short standalone intro clip (e.g. `MVI_0116.MOV`). Always verify duration/sync match via Dual-Gate sync before batching; `folder_batch.py` detects standalone intros automatically.

## Encoding Profiles (`--profile`)
- **`fast-h264-gpu` *(DEFAULT)*:** Pure Zero-Copy CUDA + `h264_nvenc -preset p1 -cq 28 -bf 0` (auto-falls back to `fast-h264-qsv` → `compat-cpu` via 2-frame preflight probe; requires NVIDIA driver `610.00+` on FFmpeg 9.1).
- **`upload-gpu`:** Pure Zero-Copy CUDA + `hevc_nvenc -tag:v hvc1` (smaller archive/upload size; falls back to `upload-qsv` → `tiny-archive`).
- **`fast-h264-qsv`:** `h264_qsv` (Intel UHD hardware H.264, `nv12`, `-global_quality 25`).
- **`upload-qsv`:** `hevc_qsv -tag:v hvc1` (Intel UHD hardware HEVC, `-global_quality 31`).
- **`compat-cpu`:** `libx264 -crf 23 -preset medium -pix_fmt yuv420p`.
- **`tiny-archive`:** `libx265 -crf 26 -preset medium -tag:v hvc1 -pix_fmt yuv420p`.

## Quick Start
```powershell
D:\gemini\venvs\teacher-studio\Scripts\python.exe D:\gemini\skills\teacher-lecture-studio\scripts\edit_lecture.py `
  --config "path\to\teacher.json" `
  --intro-video "path\to\intro.MOV" `
  --tablet "path\to\tablet.mp4" `
  --cam "path\to\cam.mp4" `
  --lesson-title "Unit 1: مراجعة الكلمات" `
  --lesson-meta "الصف الثالث الإعدادي" `
  --profile fast-h264-gpu `
  --transcribe --gemini-analyze `
  --temp-dir "D:\gemini\cache\tmp_lecture" `
  --out "D:\path\to\output.mp4"
```

### Key Flags
- `--preview 30` — quick first-30s preview render
- `--detect-crop` — scans 5 frames of `--tablet` and prints suggested JSON crop box
- `--intro-video` / `--intro-rotate-cw 0` — full-screen intro video with 1.10× crop + 6s Lower-Third
- `--tablet-only` / `--mic mic.wav` / `--pdf-warm`
- `--no-silence-trim` / `--no-motion-aware` / `--drawing-speed 2.0`
- `--no-intro` / `--no-outro` / `--reverb-rescue` / `--skip-denoise` / `--force-denoise`
- `--transcribe` / `--gemini-analyze` (optional `GEMINI_API_KEY`)
- `--scan-folder` / `--auto-batch` / `--out-dir`
- `--temp-dir` (always keep on `D:\` if `C:\` is low!) / `--keep-temp`

## QA Gates (Full Lecture `[5, 22, 40, 58, 76, 94%]`)
Outputs `_qa_grid.jpg`, `_qa_report.json` (with `timings_sec` + `cuda_fallbacks`), and `_qa_report.md` with post-AAC measured gates:
- `lufs_pass`: `|final_lufs - (-14.0)| <= 1.2`
- `tp_pass`: `final_tp <= -0.8 dBTP`
- `sync_pass`: `sync_confident == true`
- `freeze_free`: zero `>=60s` frozen tablet spans

## References
- [TEACHER_RECORDING_CHECKLIST.md](references/TEACHER_RECORDING_CHECKLIST.md)
- [AUDIO_SPEC.md](references/AUDIO_SPEC.md)
- [teacher_config.example.json](templates/teacher_config.example.json)
