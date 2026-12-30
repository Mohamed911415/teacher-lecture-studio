# Audio Pipeline & Sync Specification (V4 — SNR-Gated 1-Pass)

Verified specification matching `scripts/audio_pipeline.py` and `scripts/edit_lecture.py`.

## 1. SNR-Gated Denoiser & Rescue Flags
- **Clean Mic Gate (`SNR >= 38.0 dB`, default):** Automatically skips both `DeepFilterNet 3` AND `afftdn` (`snr-gated-bypass`, unless `--force-denoise` or `--reverb-rescue`) and clamps audio via **`aformat=sample_fmts=s16:channel_layouts=mono`** directly before the EQ/De-Esser/Comp/Limiter + `loudnorm` measurement pass — eliminating FFmpeg `afftdn` floating-point anomalies that previously caused `deesser` → `acompressor` mute holes!
- **Noisy Mic (`SNR < 38.0 dB` or `--force-denoise`):** Standalone native Windows **`DeepFilterNet 3`** CLI (`D:\gemini\tools\deepfilter\deep-filter.exe` v0.5.6, 48 kHz ERB + deep filtering — non-generative, preserves Egyptian Arabic consonants `ع ح خ ص ض ط ظ ق`).
  - Default flags: **`-D -a 15 -o <dir>`** (`--compensate-delay` prevents lookahead shift; `--atten-lim-db 15` keeps subtle natural room tone to avoid digital dead-silence pumping).
  - For audio `> 120s`, splits into **4 parallel chunks** with `2.0s` overlap head and `5ms` raised-cosine seam crossfade directly via `soundfile`.
  - `--reverb-rescue`: gentle `highpass=f=95,afftdn=nf=-22:tn=1` pre-trim (no harsh `agate`) + `--pf` post-filter on `deep-filter.exe`.
- **Fallback:** `FFmpeg afftdn=nf=-26:tn=1` if `deep-filter.exe` is unavailable.

## 2. Sacred Filter Order
1. **SNR Track Selection:** `cam` vs `tablet` 90th/10th percentile RMS ratio (or explicit `--mic`).
2. **Windowed Dual-Gate Sync & Drift Alignment (Verified Sign Convention):**
   - `ref = tablet`, `tgt = cam`.
   - `lag < 0` → cam started BEFORE tablet → **TRIM `|lag|`** from both cam video & audio.
   - `lag > 0` → cam started AFTER tablet → **DELAY `+lag`** on both cam video & audio.
   - Start anchor `90s` (widens to `300s` if low confidence); end anchor `45s` up to `0.5s` before EOF (`compute_sync_and_drift_fast()`, `~1.9s`); **dual-gated by `MIN_SYNC_CONFIDENCE = 8.0` AND `MIN_SYNC_PEAK_RATIO = 1.5`** (primary peak vs highest sidelobe outside `±0.5s` guard band — prevents false-positive matches on unrelated long clips).
   - Drift (`>25ms` across lecture, ratio clamped `[0.995, 1.005]`): mirrored on **BOTH** cam video (`setpts=PTS*ratio`) and cam audio (`asetrate=48000/ratio,aresample=48000`).
3. **Denoise (SNR-Gated `afftdn` or 4× Parallel `DeepFilterNet 3` `-D -a 15`).**
4. **Fused `asplit=2` `s16` Clamp + EQ + De-Esser + Compression + `loudnorm` Measure:**
   - `aformat=sample_fmts=s16:channel_layouts=mono` (prevents any upstream float anomaly/NaN from blowing up `deesser` → `acompressor`!)
   - `highpass=f=80`
   - `equalizer=f=300:t=q:w=1.2:g=-2.0` (mud cut)
   - `equalizer=f=3200:t=q:w=1.0:g=2.0` (presence/clarity)
   - `deesser=i=0.35:m=0.5:f=0.5:s=o` (native FFmpeg de-esser)
   - `acompressor=threshold=-20dB:ratio=3.5:attack=15:release=220:makeup=6dB`
   - **4× oversampled true-peak safety limiter:** `aresample=192000,alimiter=limit=0.77:attack=3:release=40:level=disabled,aresample=48000`
   - Splits pre-comp `[asil]` (for silence detection) and post-limiter `[aout]` + `[ameas]` (`loudnorm=I=-14.0:TP=-2.6:LRA=7.0:print_format=json`).
5. **EBU R128 Gain / `loudnorm` Pass:**
   - Target **`I=-14.0 LUFS`**, **`TP=-2.6 dBTP`** (`alimiter=limit=0.72` — leaves generous inter-sample headroom so 96k mono AAC MP4 reliably lands `<= -1.2 dBTP` even on sharp lav-mic transients!), **`LRA=7.0`**.
   - When linear headroom fits (`input_tp + needed_gain <= TP + 0.1`), folds exact scalar `linear_gain_db` directly inside `splice_pcm_edl()` (zero extra WAV pass!).
   - Otherwise falls back to dynamic `loudnorm=linear=false` + optional 4× oversampled safety lift if loudness fell `>0.8 LU` below target.
6. **Pre-Compressor Silence Detection & Zero-Click Streaming PCM EDL Splice (`splice_pcm_edl`):**
   - `build_motion_aware_edl()` runs on **pre-compressor `aligned_48k.wav` / `denoised_48k.wav`** (never on post-compressor audio, avoiding missed dead-air cuts).
   - Cuts dead air, keeps short silent drawing (`<=6s`), mutes sped-up long drawing (`>6s`), streams audio via `sf.SoundFile` blocks (`<15 MB` RAM even on 90-min lectures), applies folded `linear_gain_db` (clamped `<= -2.6 dBTP`) and **15ms raised-cosine crossfades** at every edge, pads Intro/Outro silence.
7. **Overlapped Final AAC Encode:**
   - Runs concurrently with Stage 6 Zero-Copy CUDA video rendering: `Mono AAC 96k, 48 kHz` with `-af "aresample=async=1:first_pts=0"` — **zero AAC priming sample clicks/drift**.
8. **Overlapped Post-AAC Verification (`-vn`):**
   - `measure_loudness(final_m4a)` runs with **`-vn`** immediately after AAC encode while GPU video finishes (`lufs_pass`: `±1.2 LU`, `tp_pass`: `<= -0.8 dBTP`), followed by a pure **`-c:v copy -c:a copy`** mux.
