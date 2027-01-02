---
name: teacher-lecture-studio
description: Automated end-to-end editing skill (V4.4 — GTX 1650 + Google Colab T4 Standard) for full-length (30–90 min) teacher tablet/iPad explanation lectures (1920x1080, 16:9). Hybrid Zero-Flash CUDA compositing (NVDEC cuvid crop → scale_cuda=W:H:format=nv12 → hwdownload,format=nv12,format=yuv420p → fps=25 YUV420p overlay → h264_nvenc p2 -bf 2, 0 CUDA fallbacks on FFmpeg n8.1.4), YuNet auto-face framing, upfront extract_dual_wav, SNR-gated bypass + 192k fast AAC Broadcast Audio (-14 LUFS / -2.8 dBTP measured), automated flash & audio-hole QA gates, cuDNN 9 + float16 Whisper on T4, 100% Drive API v3 Colab batching (T4 Standard 1.32 CU/hr default, AUTO_DISCONNECT=True, runs_history.csv/md, DONE.txt, live_last.log), and adaptive auto-re-scheduling unattended monitoring.
---

# Teacher Lecture Studio (V4.4 — GTX 1650 + Colab T4 Standard)

> [!IMPORTANT]
> **MANDATORY BEFORE CODING OR LAUNCHING COLAB:** Read [LESSONS_LEARNED_AND_GUARDRAILS.md](references/LESSONS_LEARNED_AND_GUARDRAILS.md) (all 33 real bugs, exact root causes, verified fixes, and non-negotiable guardrails). Whenever a new bug is hit and resolved, append it there in the same commit as the fix.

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
    - **SNR-gated:** skips `DeepFilterNet 3` AND `afftdn` when `SNR >= 38 dB` (`snr-gated-bypass`, unless `--force-denoise` or `--reverb-rescue`) and inserts **`aformat=sample_fmts=s16:channel_layouts=mono`** before `deesser` + `acompressor` (eliminates `afftdn` floating-point anomalies that caused `-∞ dB` mute holes!).
    - Noisy mics (`SNR < 38 dB`): runs **`4×` parallel `DeepFilterNet 3`** (`-D -a 15`, adds `--pf` only under `--reverb-rescue`).
    - When linear headroom fits (`TP <= -2.0 dBTP`), folds exact scalar gain directly inside streaming `splice_pcm_edl()` (zero extra WAV pass!).
  - **V4 Pure Zero-Copy CUDA Compositor (`scripts/edit_lecture.py`):**
    - **Phase 1 4-way DAG:** `[SNR-Gated 1-Pass Audio ‖ Constant-FPS CUDA Motion Scan ‖ Intro 1.10× + Lower-Third ‖ Overlapped GPU Whisper]` run concurrently.
    - **Hybrid Zero-Flash CUDA Pipeline (`V4.4`, `hw_profile.py` auto-tunes `W=4` local / `W=2` Colab T4):** NVDEC `hevc_cuvid -crop` / `h264_cuvid -crop` → 1-pass `scale_cuda=W:H:format=nv12` → `hwdownload,format=nv12,format=yuv420p` (ONLY compact pre-scaled tablet/cam streams; avoids FFmpeg `n8.1.4` `semiplanar8 -> bgr0` error and achieves `0` CUDA fallbacks!) → clean `YUV420p` `fps={fps}` `pad` + `transpose` + Single Punch-Out `overlay` + `drawbox` progress bar → unified TV-range BT.709 **`h264_nvenc -preset p2 -cq 28 -bf 2`** (faster AND eliminates `overlay_cuda` async surface-pool flashing!). Auto-falls back per-segment to CPU decode (semaphore-capped to `1` on 2-vCPU Colab!).
    - **YuNet Auto-Face Framing & Upfront Dual-WAV (`V4.4`):** Runs OpenCV YuNet (`assets/models/face_detection_yunet_2023mar.onnx`) across sampled frames for automatic cam framing (aspect-ratio-agnostic, top-anchored portrait clamp, `lock_manual_crop` opt-out) so the teacher's face is never cropped. Extracts dual audio WAVs once upfront (`extract_dual_wav`) to avoid duplicate `.MOV` demux passes, and encodes final audio with **`-c:a aac -aac_coder fast -b:a 192k`** (eliminating FFmpeg `n8.1.4` `twoloop` peak overshoot while preserving `-14 LUFS` / `-2.8 dBTP` headroom).
    - **Google Colab T4 Standard Cloud Factory (`colab/`):** 100% Drive API v3 (NO `drive.mount` FUSE!) on **`T4 Standard (1.32 CU/hr)`** by default (`T4 High-RAM` is `2.17 CU/hr`), with single OAuth prompt, driver-matched pinned BtbN FFmpeg (`n7.1`/`n8.0`/`master`), `google-chrome-stable.deb` (no Ubuntu 22.04 Snap stub), pinned `cuDNN 9 + LD_LIBRARY_PATH + float16 bsz=16` Whisper, fail-loud Cell 1 preflight gate, verified MD5+size resumable uploads, `pair_map.json` `[ZERO-DL SKIP]`, `AUTO_DISCONNECT=True`, `runs_history.csv/md` telemetry, `DONE.txt` / `DONE_WITH_ERRORS.txt` completion markers, `live_last.log` progress log, and instant `mutafoq_import_links.txt`.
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
- **`fast-h264-gpu` *(DEFAULT)*:** Pure Zero-Copy CUDA + `h264_nvenc -preset p2 -cq 28 -bf 2` (auto-falls back to `fast-h264-qsv` → `compat-cpu` via 2-frame preflight probe; driver-matched BtbN FFmpeg recommended on Colab `535`/`550` drivers).
- **`upload-gpu`:** Pure Zero-Copy CUDA + `hevc_nvenc -preset p3 -cq 27 -tag:v hvc1` (`-bf 0` on Volta GTX 1650 TU117, `-bf 2` on Turing Colab T4 via `hw_profile.py`).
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

## Unattended Colab Monitoring Loop (Adaptive Auto-Re-Schedule)
When monitoring a running Colab batch unattended, keep checking in a self-re-scheduling loop until completion or a real crash — **never stop early and wait for the user to ask again**:

1. **Initial timer:** Immediately after launching a Colab run, call `schedule` with a one-shot timer sized to the expected run duration (e.g., `15 min` for a single ~30-min part; `25–30 min` for a full multi-part batch).
2. **Drive-first check on wakeup:** Check the teacher output folder on Drive via `gdrive readonly ls` (and read `live_last.log` if present) for `DONE.txt` or `DONE_WITH_ERRORS.txt` newer than the run start timestamp.
3. **Self-looping adaptive re-schedule (never stop early):** If neither completion marker is present yet, do **not** stop or hand back to wait for the user. Estimate the next wait from observed progress and immediately call `schedule` again:
   - **`5–8 min`** (or **`10 min`** for multi-part batches) while still downloading/rendering and the target `.mp4` has not appeared yet.
   - **`2–3 min`** if the rendered `.mp4` just appeared on Drive and only sidecars, `_FULL_LECTURE.mp4` merge, or `DONE.txt` remain.
   - **Always embed this same self-re-scheduling rule inside the new `schedule` `Prompt`** so each wakeup repeats the loop automatically until finished.
4. **Overdue / stall guard:** Only if elapsed wall time exceeds `1.75×–2×` expected duration (or `live_last.log` shows no progress for `>15 min`), inspect the Colab tab using the `browser` subagent (`Model: "flash"`).
   - If still actively progressing, compute a fresh adaptive wait from the visible log and re-schedule automatically.
   - If crashed, disconnected, or blocked on an interactive prompt, stop re-scheduling and report the exact error and last log lines to the user.
5. **Completion handoff:** Once `DONE.txt` or `DONE_WITH_ERRORS.txt` appears, download `_qa_report.json`, `_qa_grid.jpg`, and `runs_history.csv/md`, confirm `0 active sessions` when applicable, and present the full report/audit automatically.

## References
- [LESSONS_LEARNED_AND_GUARDRAILS.md](references/LESSONS_LEARNED_AND_GUARDRAILS.md) — **Living failure-modes & guardrails registry (MANDATORY)**
- [TEACHER_RECORDING_CHECKLIST.md](references/TEACHER_RECORDING_CHECKLIST.md)
- [AUDIO_SPEC.md](references/AUDIO_SPEC.md)
- [teacher_config.example.json](templates/teacher_config.example.json)
