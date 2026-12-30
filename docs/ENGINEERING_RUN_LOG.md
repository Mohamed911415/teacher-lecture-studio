# Teacher Lecture Studio — Engineering Run Log & Locked V4.3 Architecture

> **Last Updated:** 2026-12-31 (Devil's Advocate Audited & User-Approved Lock)  
> **Active Test Case:** English Genius — مس مي صلاح (Instructor Mai Salah), Prep 3 English (*Unit 1: Vocabulary Revision*)  
> **Repo:** `https://github.com/Mohamed911415/teacher-lecture-studio` (code-only, zero secrets/client media)  
> **Live Run Status:** Google Colab T4 batch for Ms. Mai is **actively running Parts 4–5 + `--merge-final`** and was NOT touched or interrupted. No pipeline scripts (`edit_lecture.py`, `audio_pipeline.py`, `hw_profile.py`, `colab_batch.py`, `Teacher_Lecture_Studio_Colab.ipynb`) have been modified yet — **Phase 0 diagnostic probe runs first!**

---

## 1. Executive Snapshot & Live Batch Status

- **Colab Environment:**
  - **Plan:** Google AI Pro — **`200 CCU / month`** (monthly renewal; unused credits roll over with a 90-day expiration per monthly grant).
  - **Hardware (`T4 Standard`):** `Tesla T4` (`TU104`, `15.0 GB GDDR6 VRAM`, **`1×` 6th-gen NVENC**, **`2×` 4th-gen NVDEC**), NVIDIA Driver **`580.82.07`** (`NVENC API 13.0`), **`2 vCPUs`**, **`12.7 GB RAM`**, **`235.7 GB SSD`** (`207+ GB` free).
  - **Live Burn Rate:** **`1.32 CCU / hour`** (`0.0003667 CCU / sec`).
  - **FFmpeg Build:** `ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz` (`n8.1.4`, API 13.0).
  - **Drive Outputs Folder (`mohamed911415@gmail.com`):** `https://drive.google.com/drive/folders/1UtmocCPyk5gMIaSmplK_bM1uxJjcwS9p`
  - **Colab Notebook:** `https://colab.research.google.com/drive/1FzU4i9c52DhgxUyPCi4yp0lACDbAw-Dm`
- **Completed & Uploaded (Parts 1–3):**
  - Total Edited Video: **`3,843.02s` (`64m 03s`)** across `543.69 MB`
  - Total Compute Render Time: **`3,351.41s` (`55m 51s`)** ≈ **`~1.23 CCU`** (compute only)
  - Scanned QA Defect Windows: **`0` camera flashes, `0` audio mute holes** inside the sampled QA windows *(note honest coverage: `edit_lecture.py:1130-1163` scans only `30s` video / `60s` audio starting at `intro_sec + 5s` — **`2.3%` video / `4.7%` audio** across Parts 1–3, skipping the intro and FAT32 split boundaries! V4.3 expands this to 3 windows.)*
  - Visual Framing Defect Found (Part 3): On `2026-12-29` camera shifted higher — top **~40–45% is empty white wall/shelf**, and in Tiles 4 & 6 of `part3_qa_grid.jpg` Ms. Mai's chin is right at/clipped by the bottom raw frame edge (`y = 1080`).
  - Major Performance Defect Found: **`70 / 70` segments (`100%`) fell back from CUDA to single-threaded CPU decoding (`cuda_fallbacks`)**, pinning Colab T4 Stage 6 to **`1.43–1.48× RT`** instead of Local GTX 1650's **`7.22× RT`** (**`5.06×` slowdown** on Part 1!).
- **Remaining in Current Live Run:** Parts 4 & 5 + lossless `--merge-final` (`english-genius_FULL_LECTURE.mp4` + merged `.srt`).

---

## 2. Empirical Telemetry Comparison (Local GTX 1650 vs Colab T4 Parts 1–3)

Exact values read directly from `mai_salah_unit1_v4_qa_report.json` and `part1/2/3_qa_report.json`.

| Metric | Local GTX 1650 (`V4.2.1`, FFmpeg `9.1`, `W=4`) — Part 1 | Colab T4 (`V4.2.1`, `n8.1.4`, `W=2`) — Part 1 | Colab T4 — Part 2 | Colab T4 — Part 3 | Colab Parts 1–3 Aggregate |
|---|---:|---:|---:|---:|---:|
| **Source Recording** | `06-51-38-721` | `Screenrecorder-2026-12-25-06-51-38-721` | `Screenrecorder-2026-12-25-07-12-17-168` | `Screenrecorder-2026-12-29-07-37-18-655` | 3 Parts |
| **Output Duration** | `722.64s` (`12m 03s`) | `722.63s` (`12m 03s`) | `1,376.88s` (`22m 57s`) | `1,743.51s` (`29m 04s`) | **`3,843.02s` (`64m 03s`)** |
| **Intro / Body (post-cut)** | `59.28s` / `659.37s` | `59.28s` / `659.37s` | `3.00s` / `1,369.88s` | `3.00s` / `1,736.51s` | `65.28s` / `3,765.76s` |
| **Raw Body / Dead-Air Saved** | `665.28s` / `5.91s` (5 cuts) | `665.28s` / `5.91s` (5 cuts) | `1,430.25s` / `60.37s` (21 cuts) | `1,797.97s` / `61.46s` (37 cuts) | `3,893.50s` / `127.74s` (63 cuts) |
| **Output File Size / Bitrate** | `101.58 MB` / `1,151.6 kbps` | `105.76 MB` / `1,199.0 kbps` | `212.16 MB` / `1,262.3 kbps` | `225.77 MB` / `1,060.8 kbps` | **`543.69 MB`** |
| `stage1_probe` | `0.58s` | `0.97s` | **`72.01s`** | **`70.01s`** | `142.99s` |
| `stage2_sync` (Drift) | `0.94s` (`79.79 ms`) | `1.45s` (`79.79 ms`) | `4.16s` (`114.32 ms`) | `4.07s` (`135.30 ms`) | `9.68s` |
| `stage4_phase1_dag` | `122.75s` | **`133.99s`** | **`151.08s`** | **`256.42s`** | `541.49s` (`8.35 min/60m raw`) |
| `stage4b_gemini_chapters` | `125.63s` | `0.00s` | `0.00s` | `0.27s` | `0.27s` |
| `stage5_overlays` | `4.06s` | `6.77s` | `8.11s` | `8.12s` | `23.00s` |
| **`stage6_cuda_composite_and_mux`** | **`91.35s`** (`8.31 min/60m`) | **`462.22s`** | **`960.67s`** | **`1,175.25s`** | **`2,598.14s` (`43m 18s`)** |
| **Stage 6 Speed (Body)** | **`7.22× RT`** (`0.139 s/body-s`) | **`1.4265× RT`** (`0.701 s/body-s`) | **`1.4260× RT`** (`0.701 s/body-s`) | **`1.4776× RT`** (`0.677 s/body-s`) | **`1.45× RT` avg** |
| `stage7_qa_grid` | `1.53s` | `4.95s` | `3.99s` | `3.79s` | `12.73s` |
| **Total `render_time_sec`** | **`351.58s` (`5m 52s`)** | **`616.64s` (`10m 17s`)** | **`1,208.16s` (`20m 08s`)** | **`1,526.61s` (`25m 27s`)** | **`3,351.41s` (`55m 51s`)** |
| **Est. CCU (Compute @ `1.32/hr`)** | `$0` (local) | `~0.226 CCU` | `~0.443 CCU` | `~0.560 CCU` | **`~1.229 CCU`** |
| **`cuda_fallbacks` / Segments** | **`0 / 6` (0%)** ✅ | **`6 / 6` (100%)** ❌ | **`26 / 26` (100%)** ❌ | **`38 / 38` (100%)** ❌ | **`70 / 70` (100%)** ❌ |
| **Reported `cuda_zero_copy` (BUG!)** | `true` | `true` *(LIE — `edit_lecture.py:1194`!)* | `true` *(LIE)* | `true` *(LIE)* | Hardcoded bug |
| **Whisper Backend** | `cuda` (`int8_float16`) | `cuda` (`float16-batched`) | `cuda` (`float16-batched`) | `cuda` (`float16-batched`) | 100% GPU Whisper |
| **Audio SNR (Cam / Tab) & Denoise** | `50.1 / 29.4 dB` (`bypass`) | `50.1 / 29.4 dB` (`bypass`) | `48.0 / 29.6 dB` (`bypass`) | `47.2 / 29.5 dB` (`bypass`) | All clean mic bypass |
| **Master WAV (`LUFS / TP`)** | `-14.50 / -2.53 dBTP` | `-14.50 / -2.53 dBTP` | `-14.78 / -2.52 dBTP` | `-14.24 / -2.58 dBTP` | `linear_mode: false` on all |
| **Final MP4 (`LUFS / TP`)** | **`-14.50 / -1.94 dBTP`** | `-14.52 /` **`-0.77 dBTP`** ❌ | `-14.81 / -1.76 dBTP` | `-14.27 / -1.21 dBTP` | Part 1 `+1.76 dB`, Part 3 `+1.37 dB` |
| **Scanned QA (`flashes` / `holes`)** | `0 / 0` (`30s`/`60s` window) | `0 / 0` (`30s`/`60s` window) | `0 / 0` (`30s`/`60s` window) | `0 / 0` (`30s`/`60s` window) | `2.3%` vid / `4.7%` aud covered |
| **`frozen_spans`** | `[]` | `[]` | `[]` | `[]` | Clean ✅ |
| **`qa_pass`** | **`true`** ✅ | **`false`** (`tp_pass: false`) | **`true`** ✅ | **`true`** ✅ | 2/3 full pass |

> **Hard Serialization Proof:** Colab Part 1 (`0.701 s/body-s`) and Part 2 (`0.701 s/body-s`) ran Stage 6 at identical throughput to **4 significant digits** (`1.4265×` vs `1.4260×` RT), proving every segment fell back and serialized through `cpu_fb_sem = threading.Semaphore(1)` (`hw_profile.py:69`, instantiated at `edit_lecture.py:1033`). On Part 1, Colab was **`5.06×` slower** than Local GTX 1650 (`462.22s / 91.35s`).

---

## 3. Version Evolution & Verified Incident / Root-Cause Registry

### A. Resolved Incidents (`V4.0 → V4.2 → V4.2.1`)

| # | Incident / Symptom | Root Cause | Fix Applied | Verified Status |
|---|---|---|---|---|
| 1 | 55 bogus `frozen_spans` (`drawing_kept` wiped out) | `-skip_frame nokey` inside `analyze_tablet_motion()` gave wrong `eff_fps` on variable-GOP Android screen recordings. | Constant-fps CUDA scan (`scale_cuda=320:180:format=nv12,hwdownload,format=nv12,fps=2.0,format=gray` + NumPy crop). | Fixed (`frozen_spans: []`) ✅ |
| 2 | Gemini chapters past video end (`10:18–16:18` on `11:43` video) | Gemini stripped colons from `[06:17]` → `617` seconds. | `[t=XXXs]` integer tags + strict `[0, total_end - 15s]` validation/clamping. | Fixed (`<0.4s` precision) ✅ |
| 3 | **CRITICAL V4 Video Bug:** `39` cam + `5` tab flashes in 60s after 01:00 | FFmpeg 9.1 `scale_cuda/transpose_cuda → overlay_cuda` async CUDA surface-pool race. (`pad_cuda → overlay_cuda` also failed with `CUDA_ERROR_INVALID_VALUE`.) | **V4.2.1 Hybrid Zero-Flash CUDA:** `cuvid -crop → scale_cuda → hwdownload` compact streams → CPU `fps=25` YUV420p `pad/transpose/overlay/drawbox` → unified `tv/bt709` `h264_nvenc p2 -bf 2`. | Fixed in scanned windows ✅ |
| 4 | **CRITICAL V4 Audio Bug:** `17` mid-word mute holes (`220–1780ms`) | `afftdn=nr=6:nf=-45:tn=1` after `asetrate` destabilized `deesser → acompressor` gain envelope. | `snr-gated-bypass` (skip `afftdn` when `SNR >= 38 dB`) + `aformat=sample_fmts=s16:channel_layouts=mono` clamp before `highpass/deesser/acompressor`. | Fixed in scanned windows ✅ |
| 5 | Colab Ubuntu 22.04 `chromium-browser` Snap stub crash | Snap wrapper cannot run headless in Colab container. | Installed `google-chrome-stable_current_amd64.deb` + Pillow 2ms progress bar sprites. | Fixed ✅ |
| 6 | Colab `NVENC 2-frame probe` exit `218` | Cell 1 downloaded `BtbN master` (`9.1`, API 13.1, needs driver `610+`) instead of `n8.1` (API 13.0) matching Colab driver `580.82.07`. | Explicit `ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz` URL when `drv_major < 610`. | Fixed (`h264_nvenc` OK) ✅ |
| 7 | `drive.mount` FUSE hangs & Drive seed-pack not found | FUSE drops on 40 GB reads; seed pack was uploaded to `mohamed202116137@gmail.com` while Colab ran under `mohamed911415@gmail.com`. | 100% Drive API v3 (`colab_batch.py`) + uploaded `1.16 MB` seed pack to `mohamed911415@gmail.com`. | Fixed ✅ |
| 8 | Windows `git push` auth error | Plain HTTPS push rejected on local Windows git credentials. | Push code updates cleanly via `gh.cmd api -X PUT repos/.../contents/...`. | Workaround active ✅ |

---

### B. Verified Open V4.2.1 Code & Telemetry Defects (Devil's Advocate Corrected Citations)

| # | Defect | Exact Verified File:Line | Impact & Correction |
|---|---|---|---|
| **1** | **100% `cuda_fallbacks` (`70/70` segs) + Silent `stderr` + Broken Cell 1 Probe** | `edit_lecture.py:488-597` (`_render_segment_cuda_v4`), `554-555` & `573-574` (remnant double `scale_cuda` `bgr0→yuv420p`), `596-597` (discards `res.stderr`), `1066-1067` (generic fallback log); `audio_pipeline.py:822, 839-841` (`stderr=DEVNULL` + silent CPU fallback); `Colab.ipynb:94-100` (tests `lavfi color → h264_nvenc` + text grep only) | **MUST run `colab/phase0_probe.py` on BOTH `$TAB` & Canon `$CAM` with real `-crop` BEFORE coding any CUDA fix!** Also verify `in_range=full:out_range=tv` for Canon `yuvj420p` when removing `bgr0`. |
| **2** | **`stage1_probe: 70–72s` `cam_merged.mov` Multi-GB Copy** | `edit_lecture.py:315-338` (disk check `328`, `-c copy` `334-337`) | Copies 7.5–9.6 GB when `free_bytes >= 2.2 × total_bytes`. `cam_parts_concat.txt` (line `321`, missing `'` escape!) is untested on Canon FAT32 splits — **only enable default virtual concat if Phase 0 test #6 proves `<10ms` drift & clean split decode!** |
| **3** | **`stage4_phase1_dag`: `134s → 151s → 256s` (Unexplained Growth)** | `audio_pipeline.py:822` (unlogged motion backend), `transcript_context.py:282-286` (subprocess Whisper) | **Earlier `T_fixed ≈ 119s` Whisper-load theory was FALSIFIED by Part 3** (`256.42s` vs `159.30s` predicted = **`+61%` error**!). Likely culprit is silent CPU fallback in `analyze_tablet_motion()` or linear Whisper/audio scaling — measure directly in Phase 0 + V4.3 per-task timings. Keep Whisper in its isolated subprocess; add 1-line `HF_HUB_OFFLINE=1` after part 1. |
| **4** | **Audio True-Peak Overshoot (`Part 1: -0.77 dBTP`, `Part 3: +1.37 dB` jump)** | `audio_pipeline.py:549` (`tp=-2.6`), `576-577` (`makeup=6dB`, `alimiter=0.72`), `1067` & `1109` (`ceiling` & hard `np.clip`); `edit_lecture.py:426-439` (`intro_a_real`, docstring `381` wrongly says `-2.0`), `766` (`audio_br` config lookup), `1015-1022` (`_aac_and_loudness_worker`) | `n8.1.4` native `aac 96k` mono overshoots TP even with NO intro (Part 3 jumped `+1.37 dB`!). **Safe fix:** `tp=-3.0`, `alimiter=0.68`, sync `ceiling=-3.0`, bump `audio_br` floor to `128k` (handling `config.json` override), log `intro_loudness`. **Keep `makeup=6dB`** (raising to `8dB` crushes dynamics!) and **NO blind volume-trim retry** (Part 2 at `-14.81 LUFS` would fail `lufs_pass`!). |
| **5** | **Lying Telemetry & Tiny QA Coverage** | `edit_lecture.py:1194` (hardcodes `cuda_zero_copy: true` even at 100% fallback!), `1130-1163` (scans only `30s` video / `60s` audio = `2.3%`/`4.7%`) | Replace `cuda_zero_copy` with `cuda_segments_ok` / `cuda_segments_total`. Expand QA scan to **3 windows** (start, mid/split-boundary, end). |
| **6** | **Colab Hardcodes `2` Workers Even on `8 vCPU` High-RAM** | `hw_profile.py:58-74` (`cuda_workers: 2`, `df_workers: 2`, `chrome_workers: 2`, `cpu_fallback_sem: 1`) | Scale dynamically from `os.cpu_count()` so `T4 High-RAM` (`8 vCPU`) actually uses `W=4`! |
| **7** | **Batch Operational Bugs & Cell 3 Buffering** | `colab_batch.py:688-691` (`finally:` deletes `local_out_dir` even if Drive upload fails!), `359-435` (`_merge_all_outputs_on_drive` re-downloads everything), `628` (`processed += 1` before `[SKIP]`); `Colab.ipynb:178` (`subprocess.run` without streaming stdout) | Keep finished MP4+SRT until `--merge-final` succeeds (never delete on failed upload!), fix `processed += 1` placement, stream stdout via `Popen(stdout=PIPE)` + `flush=True`. |
| **8** | **Part 3 Teacher Cam Framing Shift** | `edit_lecture.py:205-274` (`_raw_nvdec_crop_and_size`, mod-2 alignment); `part3_qa_grid.jpg` | Top `40–45%` empty wall; chin hits bottom raw frame (`y=1080`) in Tiles 4 & 6. Horizontal-only `fill` crop never adjusts vertically. Fix with YuNet auto-framing + `cam_edge_clipped` warning. |

---

## 4. Google Colab Real Billing Model & Cost-vs-Time Pareto Frontier

### How Google Colab Actually Bills the `200 CCU / Month`
- **Formula:** **`allocated_wall_clock_hours × tier_CU_per_hour`** — strictly wall-clock time attached to a runtime.
- **Zero separate charge** for Drive GB downloaded/uploaded, SSD disk I/O, or CPU/GPU utilization.
- **Idle Burn Trap:** An idle connected runtime burns the **exact same CCU/hr** as a 100%-utilized runtime (1 hour idle = `1.32 CCU` = **2–3 full V4.3 lectures wasted!**).
- **90-Day Expiry:** Monthly Pro units renew monthly and unused grants expire after 90 days.

### Cost-vs-Time Pareto Frontier (60-Min Lecture, ~35–40 GB Raw, incl. ~4.5m Drive I/O)
*(V4.3 projections are honest 2-vCPU/8-vCPU engineering bounds — UNVERIFIED until Phase 0 + Part 3 benchmark!)*

| Profile | Tier (`CU/hr`) | Stage 6 | Stage 4 | End-to-End | CCU / 60m | Lectures / `200 CCU` | Quality |
|---|---:|---:|---:|---:|---:|---:|---|
| **Max Cost Savings** (`T4 Std` + Idea A + `--fps 20`) | `1.32` | `5.5–9.5m` | `5–7m` | `15–21m` | **`0.33–0.46`** | `435–606` | Slight cam judder |
| **Sweet Spot A — Safe Fallback** (`T4 Std` + Idea A + `25 fps`) | `1.32` | `7–12m` | `5–7m` | `17–24m` | **`0.37–0.53`** | `377–540` | **100% lossless** |
| **Sweet Spot B — Approved Default*** (`T4 High-RAM 8 vCPU`, `W=4` + Idea A + `25 fps`) | `~1.55–1.67`* | **`4.5–7m`** | **`3.5–5.5m`** | **`13–17m`** | **`0.34–0.47`*** | **`422–588`*** | **100% lossless** |
| **Max Speed** (`L4 12 vCPU`, `2× NVENC`) | `3.0–4.8` | `3–4.5m` | `3–4.5m` | **`10.5–13.5m`** | **`0.53–1.08`** | `185–377` | **100% lossless** |
| **V4.3 Baseline** (`T4 Std`, *no* Idea A, `25 fps`) | `1.32` | `10–17m` | `5–8m` | `20–30m` | `0.44–0.66` | `303–455` | **100% lossless** |
| **V4.2.1 Today** (`T4 Std`, `100%` CPU fallback) | `1.32` | **`40.9m`** | `8.35m` | **`57–61m`** | **`~1.25–1.35`** | `~148–160` | **100% lossless** |

*\*Break-even for Sweet Spot B vs A: High-RAM wins on BOTH speed and cost if wall-time drops `>15%` at `1.55 CU/hr`, `>21%` at `1.67 CU/hr`, or `>34%` at `2.00 CU/hr`. Check live `CU/hr` and `nproc` in Phase 0 before locking!*  
*(Cash comparison: Local GTX 1650 costs `$0` CCU but `~70 EGP (~$1.40)` raw DL quota per 40 GB lecture vs `~0.4–0.5 CCU (~$0.04–$0.05)` on Colab — **Colab is ~25× cheaper**.)*

---

## 5. Run-Evolution Tracking (Option B — Idempotent Rebuild)

Replaces the earlier append-only `runs_log.jsonl` + `scripts/telemetry.py` module with **`~25` lines inside `colab_batch.py`**:
- **Zero corruption / zero duplicates** on crashes, retries, or skips; **auto-backfills Parts 1–3 immediately**.
- At batch end (once, `replace_existing=True` in `Mutafoq_Lecture_Studio/outputs/`), reads all `*_qa_report.json` files on Drive (~3 KB each) and writes:
  1. **`runs_history.csv`** (1-click Google Sheets charting)
  2. **`runs_history.md`** (1-click Drive/GitHub markdown table)
- **3 snapshot fields added to each `*_qa_report.json`** (so future Colab rate changes never corrupt old history): `hw_tier` (`t4_std|t4_highram|l4|local`), `ccu_rate_per_hr`, `git_sha` (7-char), plus `colab_batch_summary.json` for `batch_wall_s` / `ccu_e2e_est` (including Drive I/O!).
- **18 Flat CSV Columns:** `ts, ver, git_sha, teacher_slug, part_id, hw_tier, vcpus, body_sec, segs, s1_probe_s, s4_p1_s, s6_comp_s, s6_rt_ratio, wall_s, ccu_rate_hr, ccu_compute_est, cuda_ok_of_total, motion_backend, tp_final_db, cam_framing_mode, cam_edge_clipped, qa_pass`.

---

## 6. Final Locked V4.3 Specification (Devil's Advocate + User Approved)

### A. Four Locked User Decisions (`/grill-me` Session `2026-12-31`)
1. **Compute Profile:** **Sweet Spot B (`T4 High-RAM` + dynamic `hw_profile.py` `cpu_count` scaling + Idea A opaque static plate + `25 fps` lossless)**, gated on Phase 0 verifying live `T4 High-RAM` `CU/hr` & `nproc` (auto-fallback to `T4 Standard` if `CU/hr` exceeds break-even).
2. **Teacher Cam Auto-Framing:** **Balanced `1.8×` max zoom (`0.55×` height floor)** using **OpenCV `FaceDetectorYN` (`YuNet` `230 KB` ONNX bundled in `assets/`)** — 12–15 frames (`5–95%`), `score >= 0.70`, `p10–p90` envelope, hijab/headroom (`-0.55×` top) + shoulders (`+0.65×` bot), mod-4 NVDEC `-crop`, `cam_framing_mode` + `cam_edge_clipped` QA warnings, safe fallback to center-crop (`<3` detections). **Future-proof requirement:** math must be **aspect-ratio-agnostic** so it works identically for current landscape `cam_box` (`AR >= 1.0`, `382×242`) AND future **vertical/portrait sidebar `cam_box` (`AR < 1.0`, no caption plate underneath)**!
3. **CCUs Safety Policy:** **`AUTO_DISCONNECT=True` ALWAYS (on success OR failure)** — upload `DONE.txt` or `DONE_WITH_ERRORS.txt` + last 300 lines of `live.log` + rebuilt `runs_history.csv` & `runs_history.md` first, sleep `15s` grace, then call `google.colab.runtime.unassign()`.
4. **Rollout & Benchmark Sequence:** Wait for Ms. Mai's live batch to finish → run **`colab/phase0_probe.py`** (~15s on Colab) → implement & push **V4.3** → **re-render & verify Part 3 ONLY** (`V4.2.1` `25m27s` vs `V4.3` head-to-head + fix Ms. Mai's Part 3 framing + lossless re-merge of `english-genius_FULL_LECTURE.mp4`, `~0.18 CCU`).

### B. Execution Phases
- **Phase 0 (Ready Now — [colab/phase0_probe.py](file:///D:/gemini/skills/teacher-lecture-studio/colab/phase0_probe.py)):** System/driver/`libnvcuvid` check, exact CUDA matrix on `$TAB` + Canon `$CAM` with real non-zero `-crop`, `analyze_tablet_motion` CUDA stderr check, warm `WhisperModel` load timer, Part 1 intro-vs-body TP check, 2-chunk Canon `.MOV` virtual concat boundary test (+ check `T4 High-RAM` live `CU/hr` in Colab `View resources`).
- **Phase 1 (V4.3 Code After Phase 0 Results):**
  1. CUDA fix driven by Phase 0 stderr + drop double `scale_cuda(bgr0→yuv420p)` (with verified `in_range=full:out_range=tv` for Canon `yuvj420p` + explicit `format=yuv420p` after `hwdownload,format=nv12`) + real `cuvid → scale_cuda → hwdownload → nvenc` Cell 1 probe. Keep `-preset p2` & `-cq 28`.
  2. **Idea A Opaque Static Plate:** Decode `frame_opaque.png` once (`loop=loop=-1:size=1:start=0,setpts=N/25/TB`), opaque `yuv420` memcpy for tablet when `off_y >= r` & `!pdf_warm`, tiny `382×242` cam corner-ring PNG alpha (`22.4×` fewer alpha-blended pixels than `1920×1080`!).
  3. **Dynamic `hw_profile.py:58-74`:** Scale `cuda_workers`, `df_workers`, `chrome_workers` from `os.cpu_count()` + add optional `--fps 20` toggle.
  4. **Inline Telemetry & Wider QA:** Stop swallowing stderr (`edit_lecture.py:596-597`, `audio_pipeline.py:822`), fix lying `cuda_zero_copy` (`1194`) → `cuda_segments_ok/total`, add `phase1_breakdown_sec`, `motion_backend`, `audio_intro_loudness`, `concat_mode`, `hw_tier`, `ccu_rate_per_hr`, `git_sha`, and expand Stage 7 QA (`1130-1163`) to **3 windows** (start, mid/split, end).
  5. **Safe Audio TP Fix:** `tp=-3.0`, `alimiter=0.68`, sync `ceiling=-3.0` (`1067`), `audio_br` floor `128k` (handling `config.json` override), keep `makeup=6dB`.
  6. **Virtual Concat (`cam_parts_concat.txt` + quote escaping + `duration`)** *only if* Phase 0 test #6 passes (`<10ms` drift, clean split decode).
  7. **1-line `HF_HUB_OFFLINE=1` after part 1** (keep Whisper subprocess isolation).
  8. **Aspect-Ratio-Agnostic YuNet Face-Aware Auto-Framing** (add `opencv-python-headless>=4.8.0` to `requirements-colab.txt` + bundle 230 KB `.onnx`, mod-4 NVDEC `-crop`).
  9. **`colab_batch.py` + `Colab.ipynb` Cell 3 Ops:** Keep MP4+SRT in `done_parts/` until `--merge-final` succeeds (no delete on upload failure!), fix `processed += 1` placement (`628`), stream Cell 3 stdout via `Popen(stdout=PIPE)`, Option B `_rebuild_runs_history()` → `runs_history.csv` + `runs_history.md` + `colab_batch_summary.json`, upload `DONE.txt`/`DONE_WITH_ERRORS.txt` + `live.log` tail, `AUTO_DISCONNECT=True` always (`15s` grace + `runtime.unassign()`).

### C. Explicitly Cut / Deferred Items
- In-process `WhisperModel` singleton (VRAM pinning & crash-isolation risk)
- Separate `scripts/telemetry.py` module & append-only `runs_log.jsonl`
- 60s background `PROGRESS_LIVE.txt` Drive polling thread (unsafe shared `httplib2` `service`)
- Browser `IPython.display.Audio` chime (replaced by `AUTO_DISCONNECT=True`)
- `-preset p1`, `-cq 30`, `W=3` on 2 vCPU, `acompressor` `makeup=8dB`, blind post-AAC volume-trim retry
- Two-phase CPU (`0.07 CU/hr`) + GPU runtime split
- Per-part `.MOV` boundary-splitting slicer (unless virtual concat fails Phase 0 test #6)
- *Deferred to V4.4:* Drive Group `i+1` prefetch overlap (separate `service` instance); `overlay_cuda` on `n8.1.4` only if proven `0` flashes across multi-minute tests.

---

## 7. Phase 0 Verified Empirical Results (`2026-12-31`, `phase0_probe_report.json`)

Executed on the warm Colab `T4` runtime (`n8.1.4`, driver `580.82.07`, `libnvcuvid.so.580.82.07` present) before writing a single line of V4.3 code:

| Phase 0 Check | Result | Proof / Implication |
|---|---|---|
| **`A_exact_v421_dual`** (double `scale_cuda(bgr0→yuv420p)`) | **FAIL (`rc=218`)** | Exact error: `cuModuleGetFunction failed -> CUDA_ERROR_NOT_FOUND / Unsupported conversion: semiplanar8 -> bgr0 / rc=-38`. **100% root cause of all `70/70` CUDA fallbacks!** |
| **`B_single_nv12_dual`** (1-pass `scale_cuda=format=nv12,hwdownload,format=nv12,format=yuv420p`) | **PASS (`1.323s`)** | Dual-input (`hevc_cuvid` + Canon `h264_cuvid` `yuvj420p` with real `-crop`) encodes cleanly to `h264_nvenc`! |
| `C_tab_cuvid_only` / `D_cam_cuvid_only` / `E_hwaccel_no_cuvid` / `motion_cuda` | **ALL PASS (`0.60–1.01s`)** | Both NVDEC decoders, non-zero `-crop`, and `analyze_tablet_motion` CUDA path work cleanly on `n8.1.4`. |
| **`part1_tp_split`** (`intro_0_60s` vs `body_60s_end`) | **PROVEN** | **`intro_0_60s: -0.77 dBTP`** (`-14.29 LUFS`) vs `body_60s_end: -1.35 dBTP` (`-14.55 LUFS`). Intro audio mastering now shares `tp=-3.0` + `alimiter=0.68` + `128k` AAC. |
| **`whisper_load`** (warm cache) | **`8.37s`** (`pipeline: 0.0s`) | Confirms cutting the in-process `WhisperModel` singleton was 100% right. |
| **`concat_boundary`** (`MVI_0134.MOV` + `MVI_0135.MOV`, `d0=766.08s`) | **PASS (`0.927s`)** | `h264_cuvid -crop` decoded cleanly across FAT32 split (`[763.58s, 768.58s]`), zero stderr, `869.36s` total duration. Safe to default to `virtual_txt`! |
| **`T4 High-RAM` live rate & `nproc`** | **`2.17 CU/hr` (`8 vCPU / 51.0 GB`)** | **`+64.4%` pricier** than `T4 Standard` (`1.32 CU/hr`). Break-even requires `>39.2%` shorter end-to-end wall time → **locking `T4 Standard (1.32 CU/hr)` as default**, keeping `hw_profile.py` dynamic so High-RAM can still be A/B tested later. |
| **Ms. Mai Full V4.2.1 Lecture Status** | **ALL 5 PARTS + MERGE DONE** | `english-genius_FULL_LECTURE.mp4` (`106.4m`, `866.6 MB`) verified on Drive; Colab runtime cleanly disconnected (`194.64 / 200 CCU` remaining, `0 CU/hr`). |

