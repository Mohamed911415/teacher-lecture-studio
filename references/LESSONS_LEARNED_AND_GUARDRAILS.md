# Lessons Learned & Non-Negotiable Guardrails (`teacher-lecture-studio`)

> **Living Master Registry — MANDATORY reading before modifying pipeline code or launching any Colab run.**
> **Standing Maintenance Rule:** Every time a new bug, hang, regression, or quality flaw is hit and resolved, append a new row to this file **in the same commit as the fix**.

---

## 1. Video, CUDA & FFmpeg Traps (`V-01` .. `V-07`)

| ID | Symptom | Exact Root Cause | Verified Fix | Never-Repeat Guardrail |
|---|---|---|---|---|
| **V-01** | `70/70` CUDA fallbacks (`rc=218`) on Colab FFmpeg `n8.1.4` | `scale_cuda` `Unsupported conversion: semiplanar8 -> bgr0` | 1-pass `scale_cuda=W:H:format=nv12,hwdownload,format=nv12,format=yuv420p` (`0` fallbacks) | Never ask `scale_cuda` for `bgr0` directly; always output `format=nv12` then `hwdownload`. |
| **V-02** | Flashing webcam frames with `overlay_cuda` (FFmpeg 9.1) | Async CUDA surface-pool race in `overlay_cuda` | Hybrid Zero-Flash CUDA: NVDEC + `scale_cuda` → compact `hwdownload` → CPU YUV420p `overlay` → `h264_nvenc` | Never use `overlay_cuda`; always keep `cam_flashes == 0` QA gate enabled. |
| **V-03** | Stage 6 regressed `+465s` (`2.37×` slower) on V4.4 Part 3 | `drawbox=x=0:y=0:w=iw:h=ih:color=0xEBDCAF@0.07:t=fill` (`edit_lecture.py:740`) runs unvectorized scalar-C alpha blend over `39.6B` pixels | Keep Idea A disabled until `drawbox@0.07` is replaced with `lutyuv` (`V4.4.1`) | Never force Idea A ON while `drawbox@0.07` is still present; verify with a 3s A/B probe before enabling. |
| **V-04** | Part 5 hung indefinitely on `seg 13: speedup_segment` | `edit_lecture.py:694-695` kicked `spd > 1.01` out of CUDA into CPU fallback (`fps` before `setpts` = **`50 fps`**, `tpad` + `overlay=eof_action=repeat` on virtual `.txt` concat) with **no `timeout=`** in `run_cmd` | Handle `speed > 1.01` directly inside `_render_segment_cuda_v4()` (`cf326a8`), add `timeout=` to `run_cmd()`, and print `[6/7] seg X/N ok (cuda)` | Never bail out of CUDA just for speedup; **every** `subprocess`/FFmpeg call must have a finite `timeout=` and progress print. |
| **V-05** | `batch 3/4` `frame_mismatch` (`4677_vs_7455`, `5950_vs_8836`) → 111s A/V drift risk | Input `-ss` + `select='between(n,...)'` on `GOP=250` MP4 & `-copyts -to` quirk on concatenated MP4 | Use `-copyts -ss {seek_s} -t {seek_dur+3s}` + `select='between(t,...)'` + per-batch `ffprobe` frame check + exact `per_seg` fallback (`-ss -i -frames:v`) (`66d9b0f`) | Always verify actual encoded frame count after every trim batch; fail loud or fall back if `|actual - expected| > 2`. |
| **V-06** | Single trim batch took `8–9 min` on Colab 2-vCPU VM | `cpu_cmd` and `per_seg_exact` fallback used software `libx264` instead of GPU encoder | Switch both fallback paths to **CPU decode + `h264_nvenc` GPU encode** (`50×` faster); keep `libx264` only if `h264_nvenc` errors (`b268573`) | Never default any fallback encode path on Colab T4 to `libx264` — always encode via `h264_nvenc`. |
| **V-07** | Subtle browser/iOS color shift or concat timebase mismatch & file bloat | Missing BT.709 VUI tags, mismatched timescales between CUDA/CPU batches, and uncapped `-cq 24` re-encode | Add `setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709`, `-r 25 -fps_mode cfr -video_track_timescale 90000 -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709`, and `-cq 27 -b:v 0 -maxrate 4M -bufsize 8M` | Always lock BT.709 TV tags + CFR `90000` timescale + `-maxrate` cap on every re-encoded batch. |

---

## 2. Audio Mastering, Loudness & Naturalness (`A-01` .. `A-05`)

| ID | Symptom | Exact Root Cause | Verified Fix | Never-Repeat Guardrail |
|---|---|---|---|---|
| **A-01** | Harsh/sharp teacher voice (user feedback: "الصوت حاد") | Stacked `-2dB@300Hz` warmth cut + `+2dB@3.2kHz` boost (`+4 dB` harsh tilt) + `deesser` + aggressive `3.5:1` comp | Natural warm chain (`0f22430`): `aformat=sample_fmts=s16:channel_layouts=mono,highpass=f=80,acompressor=threshold=-24dB:ratio=1.8:attack=25:release=300:makeup=3dB` + `loudnorm LRA=9.0`, `deesser_used=False` | Never boost `2.5–4 kHz` or cut `300 Hz` by default on clean teacher mics (`SNR >= 38 dB`). |
| **A-02** | `-∞ dB` audio mute holes | `afftdn` + `deesser` floating-point NaN anomalies | `SNR >= 38 dB` bypass + `aformat=sample_fmts=s16:channel_layouts=mono` clamp + 3-window `audio_mute_holes == 0` QA gate | Always keep `s16 mono` clamp before dynamics and run 3-window mute-hole check on final MP4. |
| **A-03** | AAC peak blowup (`-0.56` to `+3.52 dBTP`) | FFmpeg `n8.1.4` native `aac` (`twoloop` at `96k/128k` mono) overshot speech impulses by `+2.4–6.1 dB` | `-c:a aac -aac_coder fast -b:a 192k` + `TP=-3.0 dBTP` pre-AAC headroom → measured `-2.7 to -2.9 dBTP` | Never revert to `96k/128k` default `twoloop` AAC on FFmpeg `n8.1.4`; always keep `192k fast` + `TP=-3.0`. |
| **A-04** | Extra `post_adj_ran` brickwall pass (`+30s` + harshness) | `makeup=0dB` dropped `input_lufs` to `-24.1 LUFS` (below linear headroom window) | Keep `makeup=3dB` (or `6dB`) and drop redundant pre-`loudnorm` `alimiter` | Watch `post_adj_ran` in QA JSONs; never use `makeup=0dB` without measuring `input_lufs`. |
| **A-05** | Slow `333s` audio + `170s` Whisper on `9.63 GB` `.MOV` | Duplicate full `.MOV` demux reads | Upfront 1-pass `extract_dual_wav` (`0` duplicate `.MOV` reads; Whisper `68s`) | Never demux multi-GB `.MOV` files twice when both audio & Whisper need WAVs. |

---

## 3. Silence Cutting & Editorial Understanding (`S-01` .. `S-04`)

| ID | Symptom | Exact Root Cause | Verified Fix | Never-Repeat Guardrail |
|---|---|---|---|---|
| **S-01** | `118` silences left uncut (`drawing_kept`, only `3.4%` saved across `108.6m`) | `motion_thresh=0.35` (`0.13%` pixel shimmer / page flips) + `drawing_speedup_min_sec=6.0s` left every `1.25–6.0s` pause at `1.0×` | Strict VAD-first cutting (`smart_editorial_cut.py`): `min_silence=0.70s`, `keep_pad=0.15s`, zero `drawing_kept` loophole | Never let tiny screen motion keep dead air `>1.5s` untouched at `1.0×`. |
| **S-02** | `30.0s` silence (Part 4) and `13.5s` silence (Part 2) left uncut | Dumb `-36 dB` `silencedetect` reset its timer on 50ms pen taps, breaths, or chair creaks | Silero VAD (`faster_whisper.vad`) + word-level Whisper (drop `<0.25s` 0-word blips) + secondary `-32 dB` pass + hard `remaining_silences_ge_2s == 0` QA gate | Never rely solely on raw `-36 dB` `silencedetect` for teacher lectures. |
| **S-03** | Double-padding made `min_silence=0.70s` behave like `~1.28s` | `vad_speech_pad_ms=140` + `keep_pad_sec=0.15` + `gap_tol=0.70` stacked together | Set `vad_speech_pad_ms=0` (single source of truth = `keep_pad_sec`) and `gap_tol = max(0.0, min_silence_sec - 2.0 * keep_pad_sec)` | Always calculate `gap_tol` *after* subtracting `2 × keep_pad_sec` and never double-pad inside VAD. |
| **S-04** | Spoken teacher directives ignored (`"هنقص اللي أنا بقلبه ده"`, `"هنعيد تاني"`, `"سنعيد 34 تاني"`) | Pipeline never used LLM semantic understanding to remove editor directives/retakes | Parallel 5-min chunked Gemini semantic editorial cut (`60s` overlap, `250` words per `>=6s` seg, `15%` cap, word-boundary snap) → caught `36` real cuts (`9.8 min`) | Always run semantic editorial cut detection when `GEMINI_API_KEY` is present and verify directive excerpts in `smart_cut_report.md`. |

---

## 4. Gemini API & Whisper Traps (`G-01` .. `G-05`)

| ID | Symptom | Exact Root Cause | Verified Fix | Never-Repeat Guardrail |
|---|---|---|---|---|
| **G-01** | All 26 Gemini chunks failed in `4.21s` (`errors=26`) | `gemini-2.5-flash`, `2.5-flash-lite`, and `2.0-flash` returned **`HTTP 404`** (unavailable to new users) | Live fallback chain: `gemini-flash-latest` → `gemini-3.8-flash` → `gemini-3.5-flash-lite` (`66d9b0f`) | Verify model endpoint returns `HTTP 200` on a 1-word probe before long batch jobs; never silently swallow `errors == chunks`. |
| **G-02** | Malformed JSON / broken text extraction on Gemini thinking models | `parts[0]` can be `{"thought": true}` before the actual JSON part | Extract first part where `"text" in p and not p.get("thought")`, plus `_parse_json_lenient` + 1 retry | Never hard-index `parts[0]["text"]` on Gemini thinking-capable models. |
| **G-03** | Cell 2 printed `No GEMINI_API_KEY secret set` silently | User saved key under Colab's default secret name `key1` instead of `GEMINI_API_KEY` | Explicit check + clear warning in Cell 2 (`GEMINI_API_KEY loaded: Yes/No`) | Never assume Colab Secrets are named right; always assert presence before launching long renders. |
| **G-04** | Gemini 26 chunks took `395s` (`6.6 min`) | `max_workers=5` + `thinkingBudget=1024` + no cache on rerun | `max_workers=10`, `thinkingBudget=256`, and auto-cached `_gemini_cuts.json` (`b268573`) | Cache LLM cut results keyed by input duration so video-trim retries take `0s` for Gemini. |
| **G-05** | Risk of Whisper timeout on 106-min `word_timestamps=True` fallback | Sequential DTW fallback takes longer than `900s` if `BatchedInferencePipeline` falls back | Raise timeout to `1800s`, keep anti-hallucination flags, and auto-cache `_vad_whisper.json` | Always cache `_vad_whisper.json` on SSD and use `timeout >= 1800s` for >90-min lectures. |

---

## 5. Layout, Framing & Config Traps (`L-01` .. `L-04`)

| ID | Symptom | Exact Root Cause | Verified Fix | Never-Repeat Guardrail |
|---|---|---|---|---|
| **L-01** | Teacher's chin/face cut off in Part 3 | Manual hardcoded `cam_crop` (`y=350, h=684`) on portrait `1080×1920` DSLR | `lock_manual_crop: false` + YuNet `auto_face` (`aspect-ratio-agnostic`, `edge_clipped=false`) | Default to `auto_face` for all teachers; only lock manual crop when explicitly requested. |
| **L-02** | `ValueError: Invalid cam crop (0,0,0x0)` crash on Part 1 V2 Portrait | Omitted `x/y/w/h` in `config.json` while `edit_lecture.py:1019` ran `_validate_crop()` *before* YuNet | Provide full-frame fallback `x:0, y:0, w:1080, h:1920` in `config.json` (and reorder `_auto_detect_cam_face_crop` before `_validate_crop`) | Always include valid fallback `x/y/w/h` in every teacher JSON config. |
| **L-03** | Checklist pill truncated (`Expressions & Prep...`) & progress bar touched gold border | Long English chapter titles + `progress_rail.y` too close to inner bottom gold border | Keep chapter titles `<=22 chars` and place `progress_rail` `>=6px` above inner bottom line (`y=958`) | Inspect rendered `frame_ch*.png` visually before running a full batch. |
| **L-04** | Unaligned plate cutouts / unwanted branding | Guessed pixel coordinates from prompt specs instead of generated image | Measure actual inner gold-border RGB transitions directly on the generated PNG/JPG (`r=24` for portrait); zero Mutafoq logo | Never trust prompt pixel specs; always measure the actual returned image before rendering. |

---

## 6. Google Colab, Drive, Auth, Bandwidth & Billing (`C-01` .. `C-08`)

| ID | Symptom | Exact Root Cause | Verified Fix | Never-Repeat Guardrail |
|---|---|---|---|---|
| **C-01** | `T4 High-RAM` burned `+64.4%` more CCUs | Colab bills strictly `allocated_wall_clock_hr × tier_CU_per_hr` (`T4 High-RAM = 2.17 CU/hr` vs `T4 Std = 1.32 CU/hr`) | Lock `T4 Standard (1.32 CU/hr)` as default | Only switch to High-RAM if measured e2e wall time drops by `>39.2%`. |
| **C-02** | `runtime.unassign()` failed with `'NoneType' object has no attribute 'kernel'` | Called inside `!python3` subprocess instead of the IPython notebook kernel | Run `from google.colab import runtime; runtime.unassign()` directly in the Colab notebook cell | Never rely on `runtime.unassign()` inside a child subprocess for disconnect. |
| **C-03** | Cell 1 reinstalled FFmpeg/Chrome/pip on every new VM | Colab VMs are ephemeral containers; Drive binary caching (`17–25 MB/s`) is **slower** than CDN (`80–200 MB/s`) | Keep 1 live VM open during iteration (`AUTO_DISCONNECT=False` until final run); skip Chrome/DFN for Smart Cut; run `<1.5 GB` post-cuts locally on GTX 1650 | Do NOT build a Drive binary cache; avoid disconnecting VMs between quick debug retries. |
| **C-04** | Service Account uploads fail with `HTTP 403 storageQuotaExceeded` | Google Service Accounts have **0 GB quota** on personal `@gmail.com` My Drive (Workspace Shared Drives only) | Use personal OAuth `refresh_token` in Colab Secrets (`GDRIVE_OAUTH_JSON`) from an **`In Production`** published app (avoids 7-day Testing expiry!) | Never use Service Accounts for personal Gmail Drive uploads. |
| **C-05** | Direct FFmpeg HTTP streaming / `drive.mount` FUSE stalls on `45 Mbps` Canon `.MOV` | `moov` at EOF + interleaved `45 Mbps` streams + 90+ seeks trigger `22–40+ min` re-reads & `403` throttling | Drive API v3 download to local SSD (`6-thread HTTP Range` + Group `i+1` prefetch planned in `V4.4.1`) | Never stream Canon `.MOV` over `drive.mount` or `rclone mount`; download to `/content/work` SSD. |
| **C-06** | `--only-part` downloaded `7.78 GB` Group 2 after Part 1 crashed | `if args.only_part: break` was nested inside `if rc == 0:` | Moved `if args.only_part: break` outside `if rc == 0:` (`cf326a8`) | Always break `--only-part` loops on both success AND error. |
| **C-07** | Risk of destroying working `FULL_LECTURE.mp4` before user review | `run_smart_cut_colab.py` originally overwrote Drive MP4 in-place via `replace_existing=True` | Upload post-cut outputs as separate `*_CLEAN.mp4` & `*_CLEAN.srt` preserving the original untouched | Never overwrite a verified master MP4 in-place until the user approves the new output. |
| **C-08** | Windows `git push` auth failure / secret leakage risk | Sandbox git lacks token; secrets must never enter logs/repo | Push via `gh.cmd api -X PUT`; never print `GH_TOKEN`/`GEMINI_API_KEY`/`GDRIVE_OAUTH_JSON`; keep local caches on `D:\` | Never commit `.env`/keys or write large temp files to `C:\`. |
| **C-09** | Repeated interrupt/restart wasted more time & CCUs than letting a running process finish | Reflexively killing Colab jobs whenever a change or slow batch appears without doing restart math | Compute `remaining_time_if_kept` vs `setup + download + whisper + gemini + re-encode_if_killed` first | Never interrupt/kill a running job unless keeping it is strictly worse (deadlock, fatal crash, or `>1.5×` slower) — and keep the VM alive between retries. |
| **C-10** | Unreviewed risky decisions shipped before catching fatal traps | Making architectural, audio, cut, or interrupt decisions solo without an adversarial check | Mandatory consultation with `v43-devils-advocate` before major decisions, interrupts, pushes, or marking deliverables complete | Always get a Devil's Advocate check BEFORE taking destructive, costly, or architectural actions. |

---

## 7. Mandatory Pre-Flight & Post-Run Checklist

- [ ] Run `py_compile` on every modified Python file before pushing to GitHub `main`.
- [ ] Confirm finite `timeout=` on every subprocess/FFmpeg call and print per-batch/per-segment progress.
- [ ] Confirm `BT.709 / TV` color tags, CFR `-r 25 -video_track_timescale 90000`, and `-maxrate` cap on re-encodes.
- [ ] Confirm `GEMINI_API_KEY` is loaded AND endpoint answers `HTTP 200` (never swallow 100% chunk failures).
- [ ] Confirm non-destructive output naming (`*_CLEAN.mp4`) when post-processing a finished master video.
- [ ] Confirm adaptive auto-re-scheduling monitoring loop is active (`schedule` on every wakeup until `DONE*.txt` or real crash).
- [ ] Verify all post-run QA gates: `silence_ge_2s_free`, `av_sync_pass`, `lufs_pass`, `tp_pass`, `audio_glitch_free`, `flash_free`, `sanity_cap_pass`.
- [ ] Before interrupting/restarting any running job, compare remaining ETA vs full restart cost (**C-09**) and consult `v43-devils-advocate` before major decisions (**C-10**).
- [ ] Verify `0 active sessions` on Colab after completion and run a final independent agent QA audit before delivery.
