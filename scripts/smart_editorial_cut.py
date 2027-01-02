"""Strict VAD Silence + Word-Level Whisper + Gemini AI Semantic Editorial Cut Engine (V2 — Hardened).

Fast post-cut engine for already-rendered teacher lectures (1080p H.264 MP4):
  1. Single-pass FFmpeg audio extract (48 kHz + 16 kHz mono PCM WAV).
  2. Silero VAD (vad_speech_pad_ms=0; single source of truth = keep_pad_sec=0.15)
     + word-level Whisper (large-v3-turbo, CUDA float16, timeout=1800s).
     Drops phantom VAD blips (<0.25s) containing 0 Whisper words (pen taps, breaths, clicks).
  3. Parallel chunked Gemini AI Semantic Editorial Cut detector (5-min chunks, 60s overlap,
     250 word timestamps per >=6s segment, thought-part-safe parsing, 15% aggregate safety cap):
       - editor_directive ("هنقص اللي أنا بقلبه ده", "قص الحتة دي", "مونتاج"...) -> cuts bad span + directive!
       - retake ("هنعيد تاني", "سنعيد 34 تاني", "معلش هعيد", abandoned sentence) -> keeps clean retake!
       - dead_filler (extended searching/muttering/coughing/off-topic interruption).
  4. Strict frame-aligned Keep-EDL builder (fps=25, gap_tol = max(0, min_silence - 2*keep_pad))
     + secondary -32 dB intra-segment silence pass.
  5. Exact IDR-snapped GPU batch trim (`-noaccurate_seek -ss` + `between(n,...)` + `-frames:v`,
     ZERO `-copyts`/`-t` drift, strict `actual_frames == exp_frames` 0-error check, optional
     single-pass `--overlay-patches-json` PNG overlays) + BT.709 TV-range color tags
     + `-r 25 -fps_mode cfr -video_track_timescale 90000` + `-cq 26 -b:v 0 -maxrate 4M -bufsize 8M`
     + streaming zero-click PCM splice (`audio_pipeline.splice_pcm_edl`) + 192k fast AAC.
  6. Full 7-gate Post-Cut QA (silence>=2s==0, av_sync_dur_diff<=0.08s, edl_dur_diff<=0.08s,
     LUFS, TP, 3-window audio_mute_holes, 3-window cam_flashes, sanity caps) + word-rebuilt zero-leak SRT.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_pipeline import (
    get_duration,
    measure_loudness_fast,
    probe_media,
    run_cmd,
    splice_pcm_edl,
)
from hw_profile import detect_hw_profile
from transcript_context import _fmt_srt, _fmt_ts, _linux_cuda_ld_library_path, _load_gemini_api_key


def _extract_dual_wavs(input_mp4: pathlib.Path, wav48: pathlib.Path, wav16: pathlib.Path) -> float:
    t0 = time.time()
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-vn", "-i", str(input_mp4),
        "-map", "0:a:0", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(wav48),
        "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav16),
    ]
    run_cmd(cmd, check=True, timeout=300.0)
    return round(time.time() - t0, 2)


def _get_stream_start_and_durs(probe: Dict[str, Any]) -> Tuple[float, float, float]:
    """Return (video_start_time, video_dur, audio_dur)."""
    v_start = 0.0
    v_dur = 0.0
    a_dur = 0.0
    fmt_dur = float(probe.get("format", {}).get("duration", 0.0) or 0.0)
    for st in probe.get("streams", []):
        ct = st.get("codec_type")
        if ct == "video" and v_dur == 0.0:
            v_start = float(st.get("start_time") or 0.0)
            v_dur = float(st.get("duration") or fmt_dur)
        elif ct == "audio" and a_dur == 0.0:
            a_dur = float(st.get("duration") or fmt_dur)
    return v_start, (v_dur or fmt_dur), (a_dur or fmt_dur)


def _get_video_nb_frames(probe: Dict[str, Any]) -> int:
    """Return v:0 nb_frames from ffprobe JSON, or 0 if unavailable."""
    for st in probe.get("streams", []):
        if st.get("codec_type") == "video":
            raw = st.get("nb_frames")
            if raw not in (None, "", "N/A"):
                try:
                    n = int(raw)
                    if n > 0:
                        return n
                except (TypeError, ValueError):
                    pass
    return 0


def _clamp_dur_to_video_frames(total_dur: float, nb_frames: int, fps: int, safety_frames: int = 2) -> float:
    """Clamp total_dur <= (nb_frames - safety_frames) / fps so the final batch never seeks past v:0 EOF."""
    if nb_frames > safety_frames + 10 and fps > 0:
        max_v_dur = (nb_frames - safety_frames) / float(fps)
        if total_dur > max_v_dur:
            return max_v_dur
    return total_dur


def _probe_idr_pts(mp4_path: pathlib.Path) -> List[float]:
    """Return sorted PTS (seconds) of all IDR/keyframe packets in v:0 (~1-2s on 106-min MP4)."""
    r = run_cmd([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags",
        "-of", "csv=p=0", str(mp4_path),
    ], check=False, timeout=180.0)
    idrs: List[float] = []
    for line in (r.stdout or "").splitlines():
        parts = line.split(",")
        if len(parts) >= 2 and "K" in parts[1]:
            try:
                idrs.append(float(parts[0].strip()))
            except ValueError:
                pass
    idrs.sort()
    return idrs


def _find_prev_idr(idrs: List[float], target_pts: float) -> float:
    """Largest IDR pts_time <= target_pts + 0.001 (binary search)."""
    import bisect
    if not idrs:
        return 0.0
    idx = bisect.bisect_right(idrs, target_pts + 0.001) - 1
    return idrs[max(0, idx)]


def _count_mp4_frames(mp4_path: pathlib.Path) -> int:
    try:
        r = run_cmd([
            "ffprobe", "-v", "error", "-count_packets",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_packets",
            "-of", "csv=p=0", str(mp4_path),
        ], check=False, timeout=60.0)
        s = (r.stdout or "").strip().splitlines()
        return int(s[0].strip().rstrip(",")) if s and s[0].strip() else -1
    except Exception:
        return -1


def _first_err_line(stderr: str, rc: int) -> str:
    lines = [
        ln.strip() for ln in (stderr or "").splitlines()
        if ln.strip() and not ln.startswith(("ffmpeg version", "  built with", "  configuration:", "  lib"))
    ]
    return (lines[-1] if lines else f"rc={rc}")[:220]


def _merge_intervals(intervals: List[Tuple[float, float]], gap_tol: float = 0.0) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    if not ordered:
        return []
    out: List[Tuple[float, float]] = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = out[-1]
        if a <= pb + gap_tol:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out


def _subtract_intervals(
    keep: List[Tuple[float, float]],
    cuts: List[Tuple[float, float]],
    min_len: float = 0.08,
) -> List[Tuple[float, float]]:
    if not cuts:
        return [(a, b) for a, b in keep if (b - a) >= min_len]
    merged_cuts = _merge_intervals(cuts, gap_tol=0.05)
    out: List[Tuple[float, float]] = []
    for ka, kb in keep:
        cur = ka
        for ca, cb in merged_cuts:
            if cb <= cur or ca >= kb:
                continue
            if ca > cur and (ca - cur) >= min_len:
                out.append((cur, ca))
            cur = max(cur, cb)
            if cur >= kb:
                break
        if cur < kb and (kb - cur) >= min_len:
            out.append((cur, kb))
    return out


def _run_vad_and_word_whisper(
    wav16: pathlib.Path,
    out_dir: pathlib.Path,
    model_name: str = "large-v3-turbo",
    vad_threshold: float = 0.45,
    vad_min_silence_ms: int = 500,
    vad_speech_pad_ms: int = 0,
    vad_min_speech_ms: int = 180,
) -> Dict[str, Any]:
    """Run Silero VAD (speech_pad_ms=0 so keep_pad_sec is single source of truth) + word-level Whisper.
    Auto-selects int8_float16 FIRST on <8 GB VRAM GPUs (prevents GTX 1650 VRAM spill stalls — G-07)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "_vad_whisper.json"
    hw = detect_hw_profile()
    vram_gb = float(hw.get("vram_gb") or 0.0)
    pref_ctype = "int8_float16" if (0.0 < vram_gb < 8.0 or hw.get("whisper_compute_type") == "int8_float16") else "float16"
    pref_bsz = int(hw.get("whisper_batch_size") or (8 if pref_ctype == "int8_float16" else 16))
    if 0.0 < vram_gb < 8.0:
        pref_bsz = min(pref_bsz, 8)

    worker_code = r"""
import inspect, json, os, pathlib, sys, time
if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\gemini\cache\huggingface")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    nvidia_root = pathlib.Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if nvidia_root.exists():
        dll_dirs = [str(p) for p in nvidia_root.glob("*/bin") if p.is_dir()]
        if dll_dirs:
            os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                for d in dll_dirs:
                    try:
                        os.add_dll_directory(d)
                    except Exception:
                        pass

import numpy as np
import soundfile as sf

wav16, out_json, model_name, vad_th_s, vad_msil_s, vad_pad_s, vad_mspd_s, pref_ctype, pref_bsz_s = sys.argv[1:10]
vad_th = float(vad_th_s)
vad_msil = int(vad_msil_s)
vad_pad = int(vad_pad_s)
vad_mspd = int(vad_mspd_s)
pref_bsz = max(1, int(pref_bsz_s))

audio, sr = sf.read(wav16, dtype="float32")
if audio.ndim > 1:
    audio = audio.mean(axis=1)
dur_s = len(audio) / float(sr)

# 1. Silero VAD (vad_speech_pad_ms=0 -> exact raw speech edges; caller applies keep_pad_sec once!)
t0 = time.time()
vad_backend = "silero"
speech_iv = []
try:
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(
        threshold=vad_th,
        min_speech_duration_ms=vad_mspd,
        min_silence_duration_ms=vad_msil,
        speech_pad_ms=vad_pad,
    )
    ts = get_speech_timestamps(audio, vad_options=opts, sampling_rate=sr)
    for item in ts:
        a = max(0.0, float(item["start"]) / float(sr))
        b = min(dur_s, float(item["end"]) / float(sr))
        if b > a + 0.02:
            speech_iv.append([round(a, 3), round(b, 3)])
except Exception as exc:
    vad_backend = f"rms_fallback:{type(exc).__name__}"
    fr = max(1, int(sr * 0.05))
    nf = len(audio) // fr
    rms = np.sqrt(np.mean(audio[: nf * fr].reshape(nf, fr) ** 2, axis=1))
    db = 20.0 * np.log10(rms + 1e-9)
    floor = float(np.percentile(db, 10)) if len(db) >= 20 else -50.0
    thr = max(-34.0, min(-22.0, floor + 10.0))
    on = db >= thr
    cur_s = None
    pad_s = vad_pad / 1000.0
    for i, flag in enumerate(on):
        if flag and cur_s is None:
            cur_s = i * 0.05
        elif (not flag) and cur_s is not None:
            e = i * 0.05
            if (e - cur_s) >= (vad_mspd / 1000.0):
                speech_iv.append([round(max(0.0, cur_s - pad_s), 3), round(min(dur_s, e + pad_s), 3)])
            cur_s = None
    if cur_s is not None:
        speech_iv.append([round(max(0.0, cur_s - pad_s), 3), round(dur_s, 3)])
vad_sec = round(time.time() - t0, 2)

# 2. Word-level Whisper (CUDA float16 -> int8_float16 -> medium -> CPU small)
import ctranslate2
from faster_whisper import WhisperModel

attempts = []
if ctranslate2.get_cuda_device_count() > 0:
    if pref_ctype == "int8_float16":
        attempts.append((model_name, "cuda", "int8_float16"))
        attempts.append(("medium", "cuda", "int8_float16"))
        attempts.append((model_name, "cuda", "float16"))
    else:
        attempts.append((model_name, "cuda", "float16"))
        attempts.append((model_name, "cuda", "int8_float16"))
        attempts.append(("medium", "cuda", "int8_float16"))
attempts.append(("small", "cpu", "int8"))

segments = []
words = []
chosen = None
last_err = None
wh_sec = 0.0
for m_name, dev, ctype in attempts:
    try:
        tw = time.time()
        model = WhisperModel(m_name, device=dev, compute_type=ctype)
        used_batched = False
        anti_loop = {
            "condition_on_previous_text": False,
            "repetition_penalty": 1.15,
            "no_repeat_ngram_size": 3,
            "hallucination_silence_threshold": 1.5,
        }
        try:
            from faster_whisper import BatchedInferencePipeline
            pipe = BatchedInferencePipeline(model=model)
            sig_p = inspect.signature(pipe.transcribe).parameters
            if "word_timestamps" not in sig_p:
                raise RuntimeError("BatchedInferencePipeline lacks word_timestamps")
            kw_p = {k: v for k, v in anti_loop.items() if k in sig_p}
            segs_it, info = pipe.transcribe(
                audio, language="ar", batch_size=(pref_bsz if dev == "cuda" else 4),
                beam_size=1, vad_filter=True, word_timestamps=True, **kw_p,
            )
            used_batched = True
            segs_raw = list(segs_it)
            if segs_raw and not any(getattr(s, "words", None) for s in segs_raw):
                raise RuntimeError("BatchedInferencePipeline produced no word timestamps")
        except Exception:
            sig_m = inspect.signature(model.transcribe).parameters
            kw_m = {k: v for k, v in anti_loop.items() if k in sig_m}
            segs_it, info = model.transcribe(
                audio, language="ar", beam_size=1, vad_filter=True, word_timestamps=True, **kw_m,
            )
            used_batched = False
            segs_raw = list(segs_it)

        for s in segs_raw:
            txt = (s.text or "").strip()
            if not txt:
                continue
            ws = txt.split()
            if len(ws) >= 12 and (len(set(w.lower() for w in ws)) / len(ws)) < 0.22:
                continue
            sw_list = []
            for w in (getattr(s, "words", None) or []):
                wt = (w.word or "").strip()
                if not wt:
                    continue
                item = {"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": wt}
                sw_list.append(item)
                words.append(item)
            segments.append({
                "start": round(float(s.start), 3),
                "end": round(float(s.end), 3),
                "text": txt,
                "words": sw_list,
            })
        wh_sec = round(time.time() - tw, 2)
        chosen = {"model": m_name, "device": dev, "compute_type": ctype + ("-batched" if used_batched else "")}
        break
    except Exception as exc:
        last_err = f"{m_name}/{dev}/{ctype}: {exc}"
        continue

if chosen is None:
    raise RuntimeError(f"All Whisper attempts failed. Last: {last_err}")

with open(out_json, "w", encoding="utf-8") as f:
    json.dump({
        "ok": True,
        "duration_sec": round(dur_s, 3),
        "vad_backend": vad_backend,
        "vad_sec": vad_sec,
        "whisper_sec": wh_sec,
        "whisper": chosen,
        "speech_intervals": speech_iv,
        "segments": segments,
        "words": words,
    }, f, ensure_ascii=False)
print(f"OK vad={vad_backend} iv={len(speech_iv)} segs={len(segments)} words={len(words)} wh={chosen}")
"""
    env = os.environ.copy()
    ld_extra = _linux_cuda_ld_library_path()
    if ld_extra:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{ld_extra}:{prev}" if prev else ld_extra

    py_exe = sys.executable
    if os.name == "nt":
        win_wh = pathlib.Path(r"D:\gemini\venvs\whisper\Scripts\python.exe")
        if win_wh.exists():
            py_exe = str(win_wh)

    r = subprocess.run(
        [
            py_exe, "-c", worker_code,
            str(wav16), str(res_json), model_name,
            str(vad_threshold), str(vad_min_silence_ms), str(vad_speech_pad_ms), str(vad_min_speech_ms),
            pref_ctype, str(pref_bsz),
        ],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
    )
    if r.returncode != 0 or not res_json.exists():
        raise RuntimeError(f"VAD+Whisper worker failed (rc={r.returncode}): {(r.stderr or r.stdout)[-600:]}")
    print(f"      [VAD+WHISPER] {(r.stdout or '').strip()}", flush=True)
    return json.loads(res_json.read_text(encoding="utf-8"))


def _gemini_editorial_post(
    payload_dict: Dict[str, Any],
    api_key: str,
    timeout: int = 120,
    pinned_primary: str = "gemini-flash-latest",
) -> Tuple[Dict[str, Any], str]:
    """POST to Gemini pinning one primary model; fallback ONLY on 429/500/503 (or 404)."""
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    all_models = [
        ("gemini-flash-latest", "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"),
        ("gemini-3.8-flash", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"),
        ("gemini-3.5-flash-lite", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"),
    ]
    models = sorted(all_models, key=lambda x: 0 if x[0] == pinned_primary else 1)
    payload_think = json.dumps(payload_dict).encode("utf-8")
    no_think_dict = json.loads(payload_think.decode("utf-8"))
    if isinstance(no_think_dict.get("generationConfig"), dict):
        no_think_dict["generationConfig"].pop("thinkingConfig", None)
    payload_no_think = json.dumps(no_think_dict).encode("utf-8")

    last_exc: Optional[Exception] = None
    for idx, (m_name, url) in enumerate(models):
        for body_try in (payload_think, payload_no_think):
            req = urllib.request.Request(url, data=body_try, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8")), m_name
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 400 and body_try is payload_think:
                    continue
                if idx < len(models) - 1 and exc.code in (404, 429, 500, 503):
                    break
                raise
    if last_exc:
        raise last_exc
    raise RuntimeError("No Gemini endpoint succeeded")


def _extract_gemini_text(body: Dict[str, Any]) -> str:
    """Safely extract non-thought text part from Gemini 2.5 response."""
    parts = body["candidates"][0]["content"]["parts"]
    for p in parts:
        if isinstance(p, dict) and "text" in p and not p.get("thought"):
            return str(p["text"])
    for p in parts:
        if isinstance(p, dict) and "text" in p:
            return str(p["text"])
    return ""


def _parse_json_lenient(txt: str) -> Dict[str, Any]:
    raw = (txt or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _snap_cut_to_words(
    cs: float,
    ce: float,
    words: List[Dict[str, Any]],
    total_dur: float,
) -> Tuple[float, float]:
    """Snap cut edges between surrounding kept words with 0.06s guard so no kept word is clipped."""
    if not words:
        return max(0.0, cs), min(total_dur, ce)
    prev_word_end = 0.0
    next_word_start = total_dur
    for w in words:
        ws, we = float(w["start"]), float(w["end"])
        if we <= cs + 0.12:
            prev_word_end = max(prev_word_end, we)
        if ws >= ce - 0.12 and ws < next_word_start:
            next_word_start = ws
    snapped_s = max(0.0, cs)
    snapped_e = min(total_dur, ce)
    if prev_word_end > 0.0 and snapped_s < prev_word_end + 0.06 and (prev_word_end + 0.06) < snapped_e:
        snapped_s = prev_word_end + 0.06
    if next_word_start < total_dur and snapped_e > next_word_start - 0.06 and (next_word_start - 0.06) > snapped_s:
        snapped_e = next_word_start - 0.06
    return round(snapped_s, 3), round(snapped_e, 3)


def _build_micro_utterances(words: List[Dict[str, Any]], gap_split_sec: float = 0.40) -> List[Dict[str, Any]]:
    """Pre-split Whisper words[] into micro-utterances at >= gap_split_sec pauses (never 30s blobs!)."""
    if not words:
        return []
    ordered = sorted(words, key=lambda w: float(w["start"]))
    utts: List[Dict[str, Any]] = []
    cur: List[Dict[str, Any]] = [ordered[0]]
    for w in ordered[1:]:
        gap = float(w["start"]) - float(cur[-1]["end"])
        if gap >= gap_split_sec or len(cur) >= 24:
            utts.append({
                "id": len(utts),
                "start": round(float(cur[0]["start"]), 3),
                "end": round(float(cur[-1]["end"]), 3),
                "text": " ".join(str(x["word"]).strip() for x in cur if str(x["word"]).strip()),
            })
            cur = [w]
        else:
            cur.append(w)
    if cur:
        utts.append({
            "id": len(utts),
            "start": round(float(cur[0]["start"]), 3),
            "end": round(float(cur[-1]["end"]), 3),
            "text": " ".join(str(x["word"]).strip() for x in cur if str(x["word"]).strip()),
        })
    return utts


def _group_contiguous_cut_ids(cids: List[int], max_gap: int = 0) -> List[List[int]]:
    """Split sorted unique utterance IDs into contiguous runs (default max_gap=0 => consecutive IDs only)
    so disjoint picks like [10, 11, 45, 46] NEVER delete teaching utterances 12..44."""
    uniq = sorted({int(i) for i in cids})
    if not uniq:
        return []
    runs: List[List[int]] = [[uniq[0]]]
    for cid in uniq[1:]:
        if cid - runs[-1][-1] <= (1 + max_gap):
            runs[-1].append(cid)
        else:
            runs.append([cid])
    return runs


def _snap_to_silence_gap(
    cs: float,
    ce: float,
    words: List[Dict[str, Any]],
    total_dur: float,
    min_gap_sec: float = 0.25,
) -> Tuple[float, float]:
    """Snap cut edges to nearest surrounding >= min_gap_sec silence gap so no word is ever clipped."""
    if not words:
        return max(0.0, cs), min(total_dur, ce)
    ordered = sorted(words, key=lambda w: float(w["start"]))
    gaps: List[Tuple[float, float]] = []
    if float(ordered[0]["start"]) >= min_gap_sec:
        gaps.append((0.0, float(ordered[0]["start"])))
    for a, b in zip(ordered, ordered[1:]):
        gs, ge = float(a["end"]), float(b["start"])
        if ge - gs >= min_gap_sec:
            gaps.append((gs, ge))
    if total_dur - float(ordered[-1]["end"]) >= min_gap_sec:
        gaps.append((float(ordered[-1]["end"]), total_dur))

    snapped_s, snapped_e = max(0.0, cs), min(total_dur, ce)
    left_gaps = [g for g in gaps if g[0] <= cs + 0.35 and g[1] >= cs - 1.20]
    if left_gaps:
        best_l = min(left_gaps, key=lambda g: abs(g[0] - cs))
        snapped_s = max(0.0, best_l[0] + 0.04)
    right_gaps = [g for g in gaps if g[1] >= ce - 0.35 and g[0] <= ce + 1.20]
    if right_gaps:
        best_r = min(right_gaps, key=lambda g: abs(g[1] - ce))
        snapped_e = min(total_dur, best_r[1] - 0.04)
    if snapped_e <= snapped_s + 0.20:
        return _snap_cut_to_words(cs, ce, words, total_dur)
    return round(snapped_s, 3), round(snapped_e, 3)


def detect_semantic_cuts_gemini(
    segments: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    total_dur: float,
    intro_guard_sec: float = 60.0,
    max_total_cut_pct: float = 15.0,
    api_key: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Detect editor directives, retakes, crew banter & dead filler using micro-utterance IDs."""
    key = api_key or _load_gemini_api_key()
    if not key or (not segments and not words):
        return [], {"enabled": bool(key), "chunks": 0, "raw_cuts": 0, "approved_cuts": 0, "model_used": "", "errors": []}

    utts = _build_micro_utterances(words, gap_split_sec=0.40) if words else [
        {"id": i, "start": float(s["start"]), "end": float(s["end"]), "text": str(s.get("text", ""))}
        for i, s in enumerate(segments)
    ]
    if not utts:
        return [], {"enabled": True, "chunks": 0, "raw_cuts": 0, "approved_cuts": 0, "model_used": "", "errors": []}
    utt_by_id = {u["id"]: u for u in utts}

    # Build 5-minute windows (300s) with 60s overlap
    chunks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    win_start = float(utts[0]["start"])
    for u in utts:
        cur.append(u)
        if float(u["end"]) - win_start >= 300.0:
            chunks.append(cur)
            overlap = [x for x in cur if float(x["end"]) >= float(u["end"]) - 60.0]
            cur = list(overlap)
            win_start = float(overlap[0]["start"]) if overlap else float(u["end"])
    if cur:
        chunks.append(cur)

    def _build_chunk_transcript(ch_utts: List[Dict[str, Any]]) -> str:
        lines: List[str] = []
        prev_end: Optional[float] = None
        for u in ch_utts:
            st, en = float(u["start"]), float(u["end"])
            if prev_end is not None and (st - prev_end) >= 1.2:
                lines.append(f"[GAP {st - prev_end:.1f}s from {prev_end:.1f}s to {st:.1f}s]")
            lines.append(f"[u={u['id']} | {st:.1f}-{en:.1f}s] {u['text']}")
            prev_end = en
        return "\n".join(lines)

    models_seen: List[str] = []
    chunk_models: Dict[str, str] = {}
    m_lock = threading.Lock()

    def _run_chunk(item: Tuple[int, List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        ci, ch_utts = item
        valid_ids = {u["id"] for u in ch_utts}
        c_start = float(ch_utts[0]["start"])
        c_end = float(ch_utts[-1]["end"])
        tr_text = _build_chunk_transcript(ch_utts)
        prompt = (
            f"You are a STRICT senior video editor cutting chunk {ci + 1}/{len(chunks)} "
            f"(from {c_start:.1f}s to {c_end:.1f}s) of an Egyptian Arabic teacher lecture.\n"
            "Return the EXACT utterance IDs (`cut_ids`) that MUST be cut — DO NOT guess timestamps!\n\n"
            "Cut ONLY these 3 categories:\n"
            "1. `editor_directive` — Teacher speaks to the editor/production crew OR asks to cut/skip a segment "
            "(examples: 'إحنا هنقص اللي أنا بقلبه ده', 'قص الحتة دي', 'شيل الجزء ده', 'دي هتتقص في المونتاج', 'اقطع هنا').\n"
            "2. `retake` — Teacher stumbles, restarts a sentence/question, or says a retake cue "
            "('هنعيد تاني', 'نعيد 34 تاني', 'معلش هعيد', 'اتلخبطت', 'غلطت', 'لا استنى'). "
            "Include ALL abandoned/wrong attempt utterance IDs AND the retake cue ID — keep ONLY the clean final take!\n"
            "3. `dead_filler` — Crew banter / off-topic studio side-talk "
            "(POSITIVE examples to CUT: 'تعالوا اشربوا شاي', 'شاي', 'قهوة', 'شباب المنصة', 'اضحكوا', phone/door interruptions, "
            "extended muttered page-searching, coughing).\n\n"
            "CRITICAL NEGATIVE EXAMPLES — DO NOT CUT:\n"
            "- NEVER cut Arabic vocabulary synonym explanations like 'لو شلناه وحطينا مكانه / بيجي بدالها / معناها' as `editor_directive`! "
            "Those are English exam explanations, NOT editing instructions.\n"
            "- NEVER cut reading/MCQ example sentences mentioning 'screen time', 'phone', 'focus', 'study', 'social media', 'AI', etc. as `dead_filler`!\n"
            "- NEVER cut real teaching, intentional pedagogical repetition for emphasis, or Q&A.\n"
            "- Return STRICT JSON ONLY (no markdown):\n"
            '{"cuts":[{"cut_ids":[42,43],"category":"editor_directive|retake|dead_filler","confidence":0.95,"text_excerpt":"...","reason":"..."}]}\n\n'
            f"Transcript:\n{tr_text}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
                "thinkingConfig": {"thinkingBudget": 256},
            },
        }
        last_err = None
        for attempt in range(2):
            try:
                body, used_model = _gemini_editorial_post(payload, key, timeout=120, pinned_primary="gemini-flash-latest")
                with m_lock:
                    chunk_models[f"chunk_{ci + 1}"] = used_model
                    if used_model not in models_seen:
                        models_seen.append(used_model)
                txt = _extract_gemini_text(body)
                parsed = _parse_json_lenient(txt)
                raw = parsed.get("cuts") or []
                mapped: List[Dict[str, Any]] = []
                for x in raw:
                    if not isinstance(x, dict):
                        continue
                    cids = [
                        int(i)
                        for i in (x.get("cut_ids") or [])
                        if (not isinstance(i, bool))
                        and isinstance(i, (int, float))
                        and int(i) in valid_ids
                        and int(i) in utt_by_id
                    ]
                    if cids:
                        runs = _group_contiguous_cut_ids(cids, max_gap=0)
                        for run in runs:
                            cs = float(utt_by_id[run[0]]["start"])
                            ce = float(utt_by_id[run[-1]]["end"])
                            run_excerpt = " ".join(utt_by_id[i]["text"] for i in run)[:160]
                            mapped.append({
                                "start_sec": cs,
                                "end_sec": ce,
                                "cut_ids": run,
                                "category": x.get("category", "dead_filler"),
                                "confidence": x.get("confidence", 0.0),
                                "text_excerpt": (x.get("text_excerpt") if len(runs) == 1 else "") or run_excerpt,
                                "reason": x.get("reason", ""),
                            })
                    elif "start_sec" in x and "end_sec" in x:
                        print(f"      [GEMINI] WARN: dropped guessed-timestamp cut without valid cut_ids in chunk {ci + 1}", flush=True)
                return mapped, None
            except Exception as exc:
                last_err = f"chunk{ci + 1}_try{attempt + 1}: {str(exc)[:160]}"
        return [], last_err

    raw_cuts: List[Dict[str, Any]] = []
    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=min(10, max(1, len(chunks)))) as ex:
        for cuts_i, err_i in ex.map(_run_chunk, enumerate(chunks)):
            raw_cuts.extend(cuts_i)
            if err_i:
                errors.append(err_i)

    candidates: List[Dict[str, Any]] = []
    for c in raw_cuts:
        try:
            cs = float(c.get("start_sec", -1))
            ce = float(c.get("end_sec", -1))
            conf = float(c.get("confidence", 0.0))
        except Exception:
            continue
        cat = str(c.get("category", "dead_filler")).strip()
        if cat not in ("editor_directive", "retake", "dead_filler"):
            cat = "dead_filler"
        if cs < 0 or ce <= cs + 0.30 or cs >= total_dur:
            continue
        dur = ce - cs
        max_single = 120.0 if (cat == "editor_directive" and conf >= 0.90) else 60.0
        if dur > max_single:
            continue
        if conf < 0.75:
            continue
        if dur > 25.0 and conf < 0.85:
            continue
        if cs < intro_guard_sec and not (cat == "editor_directive" and conf >= 0.90):
            continue
        ss, se = _snap_to_silence_gap(cs, min(total_dur, ce), words, total_dur, min_gap_sec=0.25)
        if (se - ss) < 0.30:
            continue
        candidates.append({
            "start_sec": ss,
            "end_sec": se,
            "duration_sec": round(se - ss, 2),
            "category": cat,
            "confidence": round(conf, 2),
            "text_excerpt": str(c.get("text_excerpt", ""))[:160],
            "reason": str(c.get("reason", ""))[:180],
        })

    # Merge overlapping approved cuts
    candidates.sort(key=lambda x: (x["start_sec"], -x["confidence"]))
    approved: List[Dict[str, Any]] = []
    for c in candidates:
        if approved and c["start_sec"] <= approved[-1]["end_sec"] + 0.15:
            prev = approved[-1]
            prev["end_sec"] = max(prev["end_sec"], c["end_sec"])
            prev["duration_sec"] = round(prev["end_sec"] - prev["start_sec"], 2)
            prev["confidence"] = max(prev["confidence"], c["confidence"])
            if c["category"] == "editor_directive":
                prev["category"] = "editor_directive"
            if c["text_excerpt"] and c["text_excerpt"] not in prev["text_excerpt"]:
                prev["text_excerpt"] = (prev["text_excerpt"] + " | " + c["text_excerpt"])[:220]
        else:
            approved.append(dict(c))

    # Enforce aggregate safety cap (never delete > max_total_cut_pct of lecture via LLM alone!)
    cap_sec = total_dur * (max_total_cut_pct / 100.0)
    total_sem = sum(x["duration_sec"] for x in approved)
    dropped_by_cap = 0
    if total_sem > cap_sec:
        approved.sort(key=lambda x: (-x["confidence"], -int(x["category"] == "editor_directive"), x["start_sec"]))
        kept: List[Dict[str, Any]] = []
        acc = 0.0
        for x in approved:
            if acc + x["duration_sec"] <= cap_sec:
                kept.append(x)
                acc += x["duration_sec"]
            else:
                dropped_by_cap += 1
        approved = sorted(kept, key=lambda x: x["start_sec"])

    approved_sec = round(sum(x["duration_sec"] for x in approved), 2)
    meta = {
        "enabled": True,
        "model_used": ",".join(models_seen),
        "chunk_models": chunk_models,
        "utterances": len(utts),
        "chunks": len(chunks),
        "raw_cuts": len(raw_cuts),
        "approved_cuts": len(approved),
        "approved_cut_sec": approved_sec,
        "approved_cut_pct": round(100.0 * approved_sec / max(1.0, total_dur), 2),
        "dropped_by_cap": dropped_by_cap,
        "errors": errors,
    }
    return approved, meta


def _filter_vad_with_words(
    speech_iv: List[List[float]],
    words: List[Dict[str, Any]],
    max_zero_word_spike_sec: float = 1.8,
) -> Tuple[List[Tuple[float, float]], int]:
    """Drop VAD micro-blips (<0.25s) AND isolated non-speech spikes (<=max_zero_word_spike_sec,
    default 1.8s — loud coughs, throat clears, desk/mic bangs) that contain ZERO Whisper words.
    Safe guard: if words[] is empty, never drop any VAD interval."""
    kept: List[Tuple[float, float]] = []
    dropped = 0
    for iv in speech_iv:
        a, b = float(iv[0]), float(iv[1])
        dur = b - a
        if words and dur <= max_zero_word_spike_sec:
            pad = 0.05 if dur < 0.25 else 0.08
            has_w = any((float(w["end"]) >= a - pad and float(w["start"]) <= b + pad) for w in words)
            if not has_w:
                dropped += 1
                continue
        kept.append((a, b))
    for w in words:
        wa, wb = float(w["start"]), float(w["end"])
        if wb > wa + 0.02:
            kept.append((wa, wb))
    return _merge_intervals(kept, gap_tol=0.02), dropped


def _parse_blackdetect_spans(
    stderr_text: str,
    total_dur: float,
    intro_guard_sec: float = 60.0,
    outro_guard_sec: float = 15.0,
    pad_sec: float = 0.08,
) -> List[Tuple[float, float]]:
    """Parse FFmpeg blackdetect output into padded interior dark/fade seam spans (V-11).
    Excludes intentional intro/outro fades inside [0, intro_guard_sec] and [total_dur - outro_guard_sec, total_dur]."""
    raw_spans: List[Tuple[float, float]] = []
    for m in re.finditer(r"black_start:\s*([0-9.]+)\s+black_end:\s*([0-9.]+)", stderr_text or ""):
        bs, be = float(m.group(1)), float(m.group(2))
        if be <= bs:
            continue
        if bs < intro_guard_sec or be > max(intro_guard_sec, total_dur - outro_guard_sec):
            continue
        ps = max(intro_guard_sec, bs - pad_sec)
        pe = min(max(intro_guard_sec, total_dur - outro_guard_sec), be + pad_sec)
        if pe > ps + 0.04:
            raw_spans.append((round(ps, 3), round(pe, 3)))
    return _merge_intervals(raw_spans, gap_tol=0.15)


def _detect_black_seam_spans(
    input_mp4: pathlib.Path,
    total_dur: float,
    intro_guard_sec: float = 60.0,
    outro_guard_sec: float = 15.0,
    min_black_sec: float = 0.08,
    pix_th: float = 0.10,
    pic_th: float = 0.92,
) -> List[Tuple[float, float]]:
    """Fail-open FFmpeg blackdetect scanner for interior dark/fade seam frames (>=2 frames @ 25fps)."""
    if total_dur <= (intro_guard_sec + outro_guard_sec + 5.0):
        return []
    vf = f"scale=160:90,blackdetect=d={min_black_sec:.2f}:pic_th={pic_th:.2f}:pix_th={pix_th:.2f}"
    cmds = [
        [
            "ffmpeg", "-hide_banner", "-reinit_filter", "0", "-hwaccel", "cuda",
            "-i", str(input_mp4), "-an", "-vf", vf, "-f", "null", "-",
        ],
        [
            "ffmpeg", "-hide_banner", "-reinit_filter", "0",
            "-i", str(input_mp4), "-an", "-vf", vf, "-f", "null", "-",
        ],
    ]
    for idx, cmd in enumerate(cmds):
        try:
            r = run_cmd(cmd, check=False, timeout=300.0)
            if r.returncode == 0:
                return _parse_blackdetect_spans(
                    r.stderr, total_dur,
                    intro_guard_sec=intro_guard_sec, outro_guard_sec=outro_guard_sec,
                )
            if idx == 1:
                print(f"      [WARN] blackdetect skipped (rc={r.returncode}): {_first_err_line(r.stderr, r.returncode)}", flush=True)
        except Exception as exc:
            if idx == 1:
                print(f"      [WARN] blackdetect skipped ({type(exc).__name__}): {str(exc)[:140]}", flush=True)
    return []


def _secondary_silencedetect_cuts(
    wav48: pathlib.Path,
    keep_iv: List[Tuple[float, float]],
    words: List[Dict[str, Any]],
    noise_db: float = -32.0,
    min_sil_sec: float = 0.85,
    keep_edge_pad: float = 0.15,
) -> List[Tuple[float, float]]:
    """Trim intra-segment quiet pauses (>=0.85s @ -32dB) inside kept spans (>8s) that contain zero words."""
    long_spans = [(a, b) for a, b in keep_iv if (b - a) > 8.0]
    if not long_spans:
        return []
    r = run_cmd([
        "ffmpeg", "-hide_banner", "-i", str(wav48),
        "-af", f"silencedetect=noise={noise_db}dB:d={min_sil_sec}",
        "-f", "null", "-",
    ], check=False, timeout=240.0)
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", r.stderr)]
    extra_cuts: List[Tuple[float, float]] = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else s
        if (e - s) < min_sil_sec:
            continue
        cs = s + keep_edge_pad
        ce = e - keep_edge_pad
        if (ce - cs) < 0.40:
            continue
        if not any(ka <= cs and ce <= kb for ka, kb in long_spans):
            continue
        has_w = any((float(w["end"]) > cs + 0.04 and float(w["start"]) < ce - 0.04) for w in words)
        if not has_w:
            extra_cuts.append((cs, ce))
    return extra_cuts


def build_strict_keep_edl(
    speech_iv: List[List[float]],
    words: List[Dict[str, Any]],
    semantic_cuts: List[Dict[str, Any]],
    wav48: pathlib.Path,
    total_dur: float,
    min_silence_sec: float = 0.70,
    keep_pad_sec: float = 0.15,
    fps: int = 25,
    black_seam_cuts: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build exact frame-aligned Keep-EDL (zero double-padding, V-11 black seams, S-07 0-word spikes!)."""
    filtered, dropped_blips = _filter_vad_with_words(speech_iv, words)
    if not filtered:
        tf = int(round(total_dur * fps))
        return [{"f_start": 0, "f_end": tf, "start": 0.0, "end": round(tf / float(fps), 4), "mode": "normal", "speed": 1.0}], {
            "vad_dropped_blips": dropped_blips,
            "black_seam_cuts": 0,
            "black_seam_cut_sec": 0.0,
            "secondary_cuts": 0,
            "keep_segments": 1,
            "before_sec": round(total_dur, 2),
            "after_sec": round(total_dur, 2),
            "saved_sec": 0.0,
            "saved_pct": 0.0,
        }

    # Single padding step (VAD ran with speech_pad_ms=0!) + exact gap_tol = min_silence - 2*keep_pad
    padded = [(max(0.0, a - keep_pad_sec), min(total_dur, b + keep_pad_sec)) for a, b in filtered]
    effective_gap_tol = max(0.0, min_silence_sec - 2.0 * keep_pad_sec)
    merged = _merge_intervals(padded, gap_tol=effective_gap_tol)

    seam_cuts = list(black_seam_cuts or [])
    sem_tuples = [(float(c["start_sec"]), float(c["end_sec"])) for c in semantic_cuts]
    after_sem = _subtract_intervals(merged, sem_tuples + seam_cuts, min_len=0.12)

    sec_cuts = _secondary_silencedetect_cuts(wav48, after_sem, words, noise_db=-32.0, min_sil_sec=0.85, keep_edge_pad=keep_pad_sec)
    after_sec = _subtract_intervals(after_sem, sec_cuts, min_len=0.12)
    final_iv = _merge_intervals(after_sec, gap_tol=0.04)

    total_frames = int(round(total_dur * fps))
    edl: List[Dict[str, Any]] = []
    for a, b in final_iv:
        fa = max(0, min(total_frames - 1, int(round(a * fps))))
        fb = max(fa, min(total_frames, int(round(b * fps))))
        if (fb - fa) < max(3, int(fps * 0.12)):
            continue
        if edl and fa <= edl[-1]["f_end"]:
            edl[-1]["f_end"] = max(edl[-1]["f_end"], fb)
            edl[-1]["end"] = round(edl[-1]["f_end"] / float(fps), 4)
        else:
            edl.append({
                "f_start": fa,
                "f_end": fb,
                "start": round(fa / float(fps), 4),
                "end": round(fb / float(fps), 4),
                "mode": "normal",
                "speed": 1.0,
            })

    out_dur = sum((s["f_end"] - s["f_start"]) for s in edl) / float(fps)
    return edl, {
        "vad_dropped_blips": dropped_blips,
        "black_seam_cuts": len(seam_cuts),
        "black_seam_cut_sec": round(sum(b - a for a, b in seam_cuts), 2),
        "effective_gap_tol_sec": round(effective_gap_tol, 3),
        "secondary_cuts": len(sec_cuts),
        "secondary_cut_sec": round(sum(b - a for a, b in sec_cuts), 2),
        "keep_segments": len(edl),
        "before_sec": round(total_dur, 2),
        "after_sec": round(out_dur, 2),
        "saved_sec": round(max(0.0, total_dur - out_dur), 2),
        "saved_pct": round(100.0 * max(0.0, total_dur - out_dur) / max(1.0, total_dur), 2),
    }


def _map_patch_enable_expr(
    patch_start_src: float,
    patch_end_src: float,
    batch_segs: List[Dict[str, Any]],
    fps: int = 25,
) -> Optional[str]:
    """Map a source-timeline [start, end] patch interval onto batch-local post-setpts output seconds."""
    terms: List[str] = []
    acc_f = 0
    for s in batch_segs:
        fa, fb = int(s["f_start"]), int(s["f_end"])
        seg_len_f = fb - fa
        sa, sb = fa / float(fps), fb / float(fps)
        oa = max(sa, patch_start_src)
        ob = min(sb, patch_end_src)
        if ob > oa + (0.5 / fps):
            t0 = acc_f / float(fps) + (oa - sa)
            t1 = acc_f / float(fps) + (ob - sa)
            terms.append(f"between(t\\,{t0:.3f}\\,{t1:.3f})")
        acc_f += seg_len_f
    return "+".join(terms) if terms else None


def _render_video_batches(
    input_mp4: pathlib.Path,
    edl: List[Dict[str, Any]],
    work_dir: pathlib.Path,
    v_start_time: float = 0.0,
    total_dur: float = 0.0,
    fps: int = 25,
    batch_size: int = 15,
    max_workers: int = 2,
    overlay_patches: Optional[List[Dict[str, Any]]] = None,
    batch_indices: Optional[List[int]] = None,
) -> Tuple[List[pathlib.Path], Dict[str, Any]]:
    """IDR-snapped zero-frame-error batch trim (`-noaccurate_seek -ss` + `between(n,...)` + `-frames:v`).
    Zero `-copyts`/`-t` drift, strict `actual_frames == exp_frames` (tolerance=0), optional single-pass PNG patches."""
    batch_dir = work_dir / "_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    eff_bs = max(1, min(20, int(batch_size)))  # stay safely under av_expr_parse recursion limit!
    batches: List[List[Dict[str, Any]]] = [edl[i : i + eff_bs] for i in range(0, len(edl), eff_bs)]
    patches = overlay_patches or []

    t_idr = time.time()
    idr_pts_list = _probe_idr_pts(input_mp4)
    print(f"      [TRIM] Probed {len(idr_pts_list)} IDR keyframes in {time.time() - t_idr:.1f}s (batch_size={eff_bs}, patches={len(patches)})", flush=True)

    lock = threading.Lock()
    stats: Dict[str, Any] = {
        "batches": len(batches),
        "cuda_ok": 0,
        "cpu_fallback": 0,
        "max_batch_frame_err": 0,
        "fallback_reasons": {},
    }
    out_paths: List[Optional[pathlib.Path]] = [None] * len(batches)
    color_flags = [
        "-r", str(fps), "-fps_mode", "cfr", "-video_track_timescale", "90000",
        "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    ]
    bt709_sp = "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"

    def _run_batch(bi: int, segs: List[Dict[str, Any]]) -> None:
        b_start_pts = (int(segs[0]["f_start"]) / float(fps)) + v_start_time
        idr_pts = _find_prev_idr(idr_pts_list, b_start_pts)
        idr_f = int(round((idr_pts - v_start_time) * fps))
        while idr_f > int(segs[0]["f_start"]) and idr_pts_list:
            # Step back one IDR if float rounding pushed idr_f past first frame
            prev_pts = _find_prev_idr(idr_pts_list, idr_pts - 0.1)
            if prev_pts >= idr_pts:
                idr_f = 0
                idr_pts = 0.0
                break
            idr_pts = prev_pts
            idr_f = int(round((idr_pts - v_start_time) * fps))
        idr_f = max(0, idr_f)
        ss_arg = (idr_pts + 0.005) if idr_pts > 0.02 else 0.0

        exp_frames = sum(int(s["f_end"]) - int(s["f_start"]) for s in segs)
        terms = [
            f"between(n\\,{int(s['f_start']) - idr_f}\\,{int(s['f_end']) - idr_f - 1})"
            for s in segs
            if int(s["f_end"]) > int(s["f_start"])
        ]
        sel_expr = "+".join(terms)
        out_p = batch_dir / f"trim_b{bi:03d}.mp4"
        out_dur = exp_frames / float(fps)
        fc_file = batch_dir / f"fc_trim_{bi:03d}.txt"

        # Find any PNG overlay patches overlapping this batch
        active_patches: List[Tuple[str, int, int, str]] = []
        for p in patches:
            png_p = pathlib.Path(str(p.get("png", "")))
            if not png_p.exists():
                continue
            en_expr = _map_patch_enable_expr(float(p["start_src_sec"]), float(p["end_src_sec"]), segs, fps=fps)
            if en_expr:
                active_patches.append((str(png_p), int(p.get("x", 0)), int(p.get("y", 0)), en_expr))

        patch_inputs: List[str] = []
        patch_sig_items: List[Any] = []
        for png_str, px, py, en_expr in active_patches:
            patch_inputs.extend(["-i", png_str])
            st_p = pathlib.Path(png_str).stat()
            patch_sig_items.append([png_str, st_p.st_size, st_p.st_mtime_ns, px, py, en_expr])

        in_size = input_mp4.stat().st_size if input_mp4.exists() else 0
        sig_payload = json.dumps({
            "in_size": in_size,
            "fps": fps,
            "v_start": round(v_start_time, 6),
            "segs": [[int(s["f_start"]), int(s["f_end"])] for s in segs],
            "patches": patch_sig_items,
        }, sort_keys=True).encode("utf-8")
        batch_sig = hashlib.sha256(sig_payload).hexdigest()[:20]
        meta_p = batch_dir / f"trim_b{bi:03d}.meta.json"

        def _write_batch_meta(actual_frames: int) -> None:
            try:
                meta_p.write_text(json.dumps({"sig": batch_sig, "frames": actual_frames}), encoding="utf-8")
            except Exception:
                pass

        def _build_fc(cuda_mode: bool) -> str:
            pre = "hwdownload,format=nv12,format=yuv420p," if cuda_mode else ""
            if not active_patches:
                return f"[0:v]{pre}select='{sel_expr}',setpts=N/{fps}/TB,{bt709_sp},format=yuv420p[vout]"
            parts = [f"[0:v]{pre}select='{sel_expr}',setpts=N/{fps}/TB,format=yuv420p[base0]"]
            prev = "base0"
            for pi, (_, px, py, en_expr) in enumerate(active_patches):
                nxt = f"base{pi + 1}"
                parts.append(f"[{prev}][{pi + 1}:v]overlay=x={px}:y={py}:enable='{en_expr}':eof_action=repeat[{nxt}]")
                prev = nxt
            parts.append(f"[{prev}]{bt709_sp},format=yuv420p[vout]")
            return ";".join(parts)

        timeout_s = max(240.0, out_dur * 6.0)
        nvenc_args = [
            "-c:v", "h264_nvenc", "-preset", "p2", "-cq", "26", "-b:v", "0",
            "-maxrate", "4M", "-bufsize", "8M", "-bf", "2",
            "-g", str(fps * 10), "-pix_fmt", "yuv420p", *color_flags,
        ]
        # Instant resume ONLY if exact 0-frame-error match AND matching (input, segs, patches) signature!
        if out_p.exists() and out_p.stat().st_size > 1024 and meta_p.exists() and not batch_indices:
            try:
                prev_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                prev_meta = {}
            if prev_meta.get("sig") == batch_sig:
                pre_f = _count_mp4_frames(out_p)
                if pre_f == exp_frames:
                    with lock:
                        stats["cuda_ok"] += 1
                    print(f"      [TRIM] batch {bi + 1}/{len(batches)} reused ({pre_f}/{exp_frames}f, sig={batch_sig[:8]})", flush=True)
                    out_paths[bi] = out_p
                    return

        fb_reason = ""
        ok = False
        fc_file.write_text(_build_fc(cuda_mode=True), encoding="utf-8")
        cuda_cmd = [
            "ffmpeg", "-y", "-hide_banner",
            "-noaccurate_seek", "-ss", f"{ss_arg:.6f}",
            "-reinit_filter", "0",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-c:v", "h264_cuvid",
            "-i", str(input_mp4), *patch_inputs,
            "-/filter_complex", str(fc_file), "-map", "[vout]",
            "-frames:v", str(exp_frames),
            *nvenc_args, "-an", str(out_p),
        ]
        try:
            r = run_cmd(cuda_cmd, check=False, timeout=timeout_s)
            if r.returncode == 0 and out_p.exists() and out_p.stat().st_size > 1024:
                actual_f = _count_mp4_frames(out_p)
                if actual_f == exp_frames:
                    ok = True
                    _write_batch_meta(actual_f)
                    with lock:
                        stats["cuda_ok"] += 1
                    print(f"      [TRIM] batch {bi + 1}/{len(batches)} ok (cuda, {actual_f}/{exp_frames}f, patches={len(active_patches)})", flush=True)
                else:
                    fb_reason = f"frame_mismatch:{actual_f}_vs_{exp_frames}"
            else:
                fb_reason = _first_err_line(r.stderr, r.returncode)
        except subprocess.TimeoutExpired:
            fb_reason = "cuda_timeout"

        if not ok:
            # FAST CPU-decode + GPU h264_nvenc encode using identical IDR-snapped between(n)
            fc_file.write_text(_build_fc(cuda_mode=False), encoding="utf-8")
            cpu_cmd = [
                "ffmpeg", "-y", "-hide_banner",
                "-noaccurate_seek", "-ss", f"{ss_arg:.6f}",
                "-reinit_filter", "0",
                "-i", str(input_mp4), *patch_inputs,
                "-/filter_complex", str(fc_file), "-map", "[vout]",
                "-frames:v", str(exp_frames),
                *nvenc_args, "-an", str(out_p),
            ]
            r2 = run_cmd(cpu_cmd, check=False, timeout=timeout_s)
            actual_f = _count_mp4_frames(out_p) if (r2.returncode == 0 and out_p.exists()) else -1
            if actual_f != exp_frames:
                # Guaranteed exact per-segment fallback using CPU-decode + h264_nvenc
                seg_files = []
                for si, s in enumerate(segs):
                    ss_i = (int(s["f_start"]) / float(fps)) + v_start_time
                    nf_i = int(s["f_end"]) - int(s["f_start"])
                    sp_i = batch_dir / f"trim_b{bi:03d}_s{si:02d}.mp4"
                    seg_patches: List[Tuple[str, int, int, str]] = []
                    for p in patches:
                        png_p = pathlib.Path(str(p.get("png", "")))
                        if not png_p.exists():
                            continue
                        en_e = _map_patch_enable_expr(float(p["start_src_sec"]), float(p["end_src_sec"]), [s], fps=fps)
                        if en_e:
                            seg_patches.append((str(png_p), int(p.get("x", 0)), int(p.get("y", 0)), en_e))
                    sp_inputs: List[str] = []
                    for png_str, _, _, _ in seg_patches:
                        sp_inputs.extend(["-i", png_str])
                    if not seg_patches:
                        vf_args = ["-vf", f"setpts=N/{fps}/TB,{bt709_sp},format=yuv420p"]
                    else:
                        f_parts = [f"[0:v]setpts=N/{fps}/TB,format=yuv420p[s0]"]
                        pr = "s0"
                        for pi, (_, px, py, en_e) in enumerate(seg_patches):
                            nx = f"s{pi + 1}"
                            f_parts.append(f"[{pr}][{pi + 1}:v]overlay=x={px}:y={py}:enable='{en_e}':eof_action=repeat[{nx}]")
                            pr = nx
                        f_parts.append(f"[{pr}]{bt709_sp},format=yuv420p[svout]")
                        vf_args = ["-filter_complex", ";".join(f_parts), "-map", "[svout]"]
                    rn = run_cmd([
                        "ffmpeg", "-y", "-hide_banner",
                        "-ss", f"{ss_i:.4f}", "-reinit_filter", "0", "-i", str(input_mp4), *sp_inputs,
                        "-frames:v", str(nf_i),
                        *vf_args,
                        *nvenc_args, "-an", str(sp_i),
                    ], check=False, timeout=180.0)
                    if rn.returncode != 0 or not sp_i.exists() or _count_mp4_frames(sp_i) != nf_i:
                        run_cmd([
                            "ffmpeg", "-y", "-hide_banner",
                            "-ss", f"{ss_i:.4f}", "-reinit_filter", "0", "-i", str(input_mp4), *sp_inputs,
                            "-frames:v", str(nf_i),
                            *vf_args,
                            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
                            "-maxrate", "4M", "-bufsize", "8M",
                            "-g", str(fps * 10), "-pix_fmt", "yuv420p", *color_flags, "-an", str(sp_i),
                        ], check=True, timeout=240.0)
                    seg_files.append(sp_i)
                blist = batch_dir / f"trim_b{bi:03d}_list.txt"
                blist.write_text("\n".join("file '" + p.as_posix().replace("'", "'\\''") + "'" for p in seg_files), encoding="utf-8")
                run_cmd([
                    "ffmpeg", "-y", "-hide_banner",
                    "-f", "concat", "-safe", "0", "-i", str(blist),
                    "-c:v", "copy", "-an", str(out_p),
                ], check=True, timeout=120.0)
                actual_f = _count_mp4_frames(out_p)
                fb_reason = f"{fb_reason}|per_seg_nvenc"
            ferr = abs(actual_f - exp_frames) if actual_f > 0 else 999
            if actual_f != exp_frames:
                raise RuntimeError(f"STRICT 0-FRAME-ERROR FAILED on batch {bi + 1}: got {actual_f} vs expected {exp_frames} ({fb_reason})")
            _write_batch_meta(actual_f)
            with lock:
                stats["cpu_fallback"] += 1
                stats["max_batch_frame_err"] = max(stats["max_batch_frame_err"], ferr)
                k = fb_reason[:120] or "unknown"
                stats["fallback_reasons"][k] = stats["fallback_reasons"].get(k, 0) + 1
            print(f"      [TRIM] batch {bi + 1}/{len(batches)} ok (nvenc-fb: {fb_reason}, {actual_f}/{exp_frames}f)", flush=True)
        out_paths[bi] = out_p

    run_list = [(bi, batches[bi]) for bi in (batch_indices if batch_indices is not None else range(len(batches))) if 0 <= bi < len(batches)]
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(run_list)))) as ex:
        for f in [ex.submit(_run_batch, bi, b) for bi, b in run_list]:
            f.result()

    return [p for p in out_paths if p is not None], stats


def _remap_time(t_src: float, edl: List[Dict[str, Any]], fps: int = 25) -> Optional[float]:
    acc = 0.0
    for s in edl:
        a = int(s["f_start"]) / float(fps)
        b = int(s["f_end"]) / float(fps)
        if t_src < a:
            return None
        if a <= t_src <= b:
            return acc + (t_src - a)
        acc += (b - a)
    return None


def _write_remapped_srt(
    segments: List[Dict[str, Any]],
    edl: List[Dict[str, Any]],
    out_srt: pathlib.Path,
    fps: int = 25,
    words: Optional[List[Dict[str, Any]]] = None,
) -> int:
    """Rebuild zero-leak SRT strictly from kept words[] midpoints (falls back to segments if no words)."""
    blocks: List[str] = []
    if words:
        edl_map: List[Tuple[int, float, float, float, float]] = []
        acc_out = 0.0
        for si, s in enumerate(edl):
            sa = int(s["f_start"]) / float(fps)
            sb = int(s["f_end"]) / float(fps)
            dur = max(0.0, sb - sa)
            if dur > 0.0:
                edl_map.append((si, sa, sb, acc_out, acc_out + dur))
                acc_out += dur

        # (out_start, out_end, word, seg_idx, clamped_src_start, clamped_src_end)
        kept_words: List[Tuple[float, float, str, int, float, float]] = []
        for w in words:
            wt = str(w.get("word", "")).strip()
            if not wt:
                continue
            ws, we = float(w["start"]), float(w["end"])
            mid = 0.5 * (ws + we)
            seg_hit = next(((si, sa, sb, oa, ob) for si, sa, sb, oa, ob in edl_map if (sa + 0.03) <= mid <= (sb - 0.03)), None)
            if seg_hit is None:
                continue
            si, sa, sb, oa, ob = seg_hit
            cws = max(sa, ws)
            cwe = min(sb, we)
            ns = oa + (cws - sa)
            ne = min(ob, max(ns + 0.05, oa + (cwe - sa)))
            if ne <= ns:
                continue
            kept_words.append((ns, ne, wt, si, cws, cwe))
        kept_words.sort(key=lambda x: x[0])

        cues: List[Tuple[float, float, str]] = []
        cur: List[Tuple[float, float, str, int, float, float]] = []
        for item in kept_words:
            if not cur:
                cur = [item]
                continue
            prev = cur[-1]
            out_gap = item[0] - prev[1]
            src_gap_across_cut = (item[3] != prev[3]) and ((item[4] - prev[5]) > 0.60)
            cue_dur = item[1] - cur[0][0]
            if out_gap > 0.60 or src_gap_across_cut or len(cur) >= 10 or cue_dur >= 3.5:
                cues.append((cur[0][0], max(cur[0][0] + 0.25, prev[1]), " ".join(x[2] for x in cur)))
                cur = [item]
            else:
                cur.append(item)
        if cur:
            cues.append((cur[0][0], max(cur[0][0] + 0.25, cur[-1][1]), " ".join(x[2] for x in cur)))

        prev_ne = 0.0
        idx = 1
        for ns, ne, txt in cues:
            ns = max(prev_ne, ns)
            if ne <= ns + 0.15:
                ne = ns + 0.35
            blocks.append(f"{idx}\n{_fmt_srt(ns)} --> {_fmt_srt(ne)}\n{txt}\n")
            prev_ne = ne
            idx += 1
        out_srt.write_text("\n".join(blocks), encoding="utf-8")
        return idx - 1

    idx = 1
    prev_ne = 0.0
    for seg in segments:
        st, en = float(seg["start"]), float(seg["end"])
        ns = _remap_time(st, edl, fps)
        ne = _remap_time(en, edl, fps)
        if ns is None and ne is None:
            nm = _remap_time(0.5 * (st + en), edl, fps)
            if nm is None:
                continue
            ns = max(0.0, nm - 0.5 * (en - st))
            ne = nm + 0.5 * (en - st)
        elif ns is None:
            ns = max(0.0, ne - min(en - st, 4.0))
        elif ne is None:
            ne = ns + min(en - st, 4.0)
        ns = max(prev_ne, ns)
        if ne <= ns + 0.15:
            ne = ns + 0.45
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        blocks.append(f"{idx}\n{_fmt_srt(ns)} --> {_fmt_srt(ne)}\n{txt}\n")
        prev_ne = ne
        idx += 1
    out_srt.write_text("\n".join(blocks), encoding="utf-8")
    return idx - 1


def _run_silence_qa(mp4_path: pathlib.Path, noise_db: float = -32.0, min_d: float = 1.0) -> Dict[str, Any]:
    r = run_cmd([
        "ffmpeg", "-hide_banner", "-vn", "-i", str(mp4_path),
        "-af", f"silencedetect=noise={noise_db}dB:d={min_d}",
        "-f", "null", "-",
    ], check=False, timeout=240.0)
    durs = [float(x) for x in re.findall(r"silence_duration:\s*([0-9.]+)", r.stderr)]
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", r.stderr)]
    top = sorted(zip(durs, starts), reverse=True)[:10]
    return {
        "noise_db": noise_db,
        "remaining_silences_ge_1s": len(durs),
        "remaining_silences_ge_1_5s": sum(1 for d in durs if d >= 1.5),
        "remaining_silences_ge_2s": sum(1 for d in durs if d >= 2.0),
        "remaining_silences_ge_3s": sum(1 for d in durs if d >= 3.0),
        "sum_silences_ge_1s_sec": round(sum(durs), 2),
        "max_remaining_silence_sec": round(max(durs, default=0.0), 2),
        "top_remaining": [{"dur_sec": round(d, 2), "at_ts": _fmt_ts(s)} for d, s in top],
    }


def _run_3win_flash_and_mute_qa(mp4_path: pathlib.Path, final_dur: float) -> Tuple[int, int]:
    """3-window cam_flashes + audio_mute_holes QA gates matching edit_lecture.py."""
    cam_flashes = 0
    audio_mute_holes = 0
    if final_dur < 8.0:
        return 0, 0
    win_starts = sorted({
        round(min(max(0.0, final_dur - 18.0), 65.0), 2),
        round(max(0.0, final_dur * 0.50 - 7.5), 2),
        round(max(0.0, final_dur - 20.0), 2),
    })
    for ws in win_starts:
        wd = min(15.0, max(2.0, final_dur - ws - 0.5))
        if wd >= 2.0:
            try:
                fraw = subprocess.check_output([
                    "ffmpeg", "-nostdin", "-ss", f"{ws:.2f}", "-t", f"{wd:.2f}", "-i", str(mp4_path),
                    "-vf", "crop=iw/3:ih:0:0,scale=160:270,format=gray",
                    "-f", "rawvideo", "-",
                ], stderr=subprocess.DEVNULL, timeout=60)
                fw_c, fh_c = 160, 270
                nf_c = len(fraw) // (fw_c * fh_c)
                if nf_c >= 4:
                    farr = np.frombuffer(fraw[: nf_c * fw_c * fh_c], dtype=np.uint8).reshape(nf_c, fh_c, fw_c).astype(np.int16)
                    fdiffs = np.mean(np.abs(farr[1:] - farr[:-1]), axis=(1, 2))
                    for fi in range(len(fdiffs) - 1):
                        if fdiffs[fi] > 5.0 and fdiffs[fi + 1] > 5.0 and float(np.mean(np.abs(farr[fi + 2] - farr[fi]))) < 3.5:
                            cam_flashes += 1
            except Exception:
                pass
        awd = min(25.0, max(3.0, final_dur - ws - 0.5))
        if awd >= 3.0:
            try:
                araw = subprocess.check_output([
                    "ffmpeg", "-nostdin", "-ss", f"{ws:.2f}", "-t", f"{awd:.2f}", "-i", str(mp4_path),
                    "-vn", "-f", "f32le", "-ac", "1", "-ar", "48000", "-",
                ], stderr=subprocess.DEVNULL, timeout=60)
                ya = np.frombuffer(araw, dtype=np.float32)
                blk_a = 960  # 20 ms
                nb_a = len(ya) // blk_a
                if nb_a >= 150:
                    dba = 20.0 * np.log10(np.sqrt(np.mean(ya[: nb_a * blk_a].reshape(nb_a, blk_a) ** 2, axis=1)) + 1e-12)
                    run_st = None
                    for bi in range(nb_a):
                        if dba[bi] < -65.0 and run_st is None:
                            run_st = bi
                        elif dba[bi] >= -65.0 and run_st is not None:
                            if (bi - run_st) >= 5:  # >= 100 ms
                                pre_hi = float(np.max(dba[max(0, run_st - 50) : run_st])) if run_st > 0 else -90.0
                                post_hi = float(np.max(dba[bi : min(nb_a, bi + 50)])) if bi < nb_a else -90.0
                                if pre_hi > -30.0 and post_hi > -30.0:
                                    audio_mute_holes += 1
                            run_st = None
            except Exception:
                pass
    return cam_flashes, audio_mute_holes


def _write_markdown_report(rep: Dict[str, Any], md_path: pathlib.Path) -> None:
    dry = rep.get("dry_run", False)
    lines = [
        f"# Smart Editorial Cut Report {'(DRY RUN)' if dry else '(FINAL)'}",
        "",
        f"- **Input Duration:** `{rep['before_sec']:.1f}s` (`{rep['before_sec']/60:.2f} min`)",
        f"- **Output Duration:** `{rep['after_sec']:.1f}s` (`{rep['after_sec']/60:.2f} min`)",
        f"- **Total Cut:** **`{rep['saved_sec']:.1f}s` (`{rep['saved_sec']/60:.2f} min`, `{rep['saved_pct']:.1f}%`)**",
        f"- **Keep Segments:** `{rep['edl_stats']['keep_segments']}` | **Dropped 0-Word Blips/Spikes:** `{rep['edl_stats']['vad_dropped_blips']}` | **Black Seam Cuts:** `{rep['edl_stats'].get('black_seam_cuts', 0)}` | **Secondary Silence Cuts:** `{rep['edl_stats']['secondary_cuts']}` | **gap_tol:** `{rep['edl_stats'].get('effective_gap_tol_sec')}s`",
        f"- **Gemini Model:** `{rep['gemini_meta'].get('model_used') or 'disabled'}` | **Approved Cuts:** `{len(rep['semantic_cuts'])}` (`{rep['gemini_meta'].get('approved_cut_sec', 0)}s` = `{rep['gemini_meta'].get('approved_cut_pct', 0)}%`) | **Errors:** `{len(rep['gemini_meta'].get('errors', []))}`",
    ]
    if not dry:
        sq = rep["silence_qa"]
        gt = rep["gates"]
        lines.extend([
            f"- **Trim Backend:** `cuda_ok={rep['trim_stats']['cuda_ok']}/{rep['trim_stats']['batches']}`, `cpu_fallback={rep['trim_stats']['cpu_fallback']}`, `max_batch_frame_err={rep['trim_stats']['max_batch_frame_err']}`",
            f"- **Total Runtime:** `{rep['timings_sec']['total_sec']:.1f}s` (`extract={rep['timings_sec']['extract_sec']}s`, `vad_whisper={rep['timings_sec']['vad_whisper_sec']}s`, `gemini={rep['timings_sec']['gemini_sec']}s`, `trim={rep['timings_sec']['trim_sec']}s`, `mux={rep['timings_sec']['mux_sec']}s`)",
            "",
            "## Post-Cut 7-Gate QA",
            f"- `silence_ge_2s_free`: **`{gt['silence_ge_2s_free']}`** (`>=1s`: `{sq['remaining_silences_ge_1s']}` / `{sq['sum_silences_ge_1s_sec']}s`, `>=1.5s`: `{sq['remaining_silences_ge_1_5s']}`, `>=2s`: `{sq['remaining_silences_ge_2s']}`, `max`: `{sq['max_remaining_silence_sec']}s`)",
            f"- `av_sync_pass`: **`{gt['av_sync_pass']}`** (`|v-a|={rep['av_sync_dur_diff_sec']}s`, `|out-edl|={rep['edl_dur_diff_sec']}s`)",
            f"- `lufs_pass`: **`{gt['lufs_pass']}`** (`{rep['loudness']['lufs']} LUFS`) | `tp_pass`: **`{gt['tp_pass']}`** (`{rep['loudness']['tp']} dBTP`)",
            f"- `audio_glitch_free`: **`{gt['audio_glitch_free']}`** (`mute_holes={rep['audio_mute_holes']}`) | `flash_free`: **`{gt['flash_free']}`** (`cam_flashes={rep['cam_flashes']}`)",
            f"- `sanity_cap_pass`: **`{gt['sanity_cap_pass']}`** | **OVERALL `qa_pass`: `{gt['qa_pass']}`**",
        ])
    lines.extend(["", f"## Gemini Semantic Cuts ({len(rep['semantic_cuts'])} approved)"])
    if rep["semantic_cuts"]:
        lines.append("| # | Time | Dur | Category | Conf | Excerpt | Reason |")
        lines.append("|---:|---|---:|---|---:|---|---|")
        for idx, c in enumerate(rep["semantic_cuts"], 1):
            lines.append(
                f"| {idx} | `{_fmt_ts(c['start_sec'])} → {_fmt_ts(c['end_sec'])}` | `{c['duration_sec']}s` "
                f"| `{c['category']}` | `{c['confidence']}` | {c['text_excerpt']} | {c['reason']} |"
            )
    else:
        lines.append("_No semantic cuts approved._")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict VAD Silence + Gemini Semantic Editorial Post-Cut Engine (V2)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--srt-out", default="")
    ap.add_argument("--report-json", default="")
    ap.add_argument("--report-md", default="")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--min-silence", type=float, default=0.70)
    ap.add_argument("--keep-pad", type=float, default=0.15)
    ap.add_argument("--intro-guard", type=float, default=60.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cuts-json", default="")
    ap.add_argument("--overlay-patches-json", default="")
    ap.add_argument("--smoke-batches", default="", help="Optional comma-separated batch indices for smoke testing")
    ap.add_argument("--no-gemini", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    in_mp4 = pathlib.Path(args.input).resolve()
    out_mp4 = pathlib.Path(args.output).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(args.work_dir).resolve() if args.work_dir else pathlib.Path(tempfile.mkdtemp(prefix="smart_cut_"))
    work.mkdir(parents=True, exist_ok=True)

    probe = probe_media(in_mp4)
    raw_total_dur = get_duration(probe)
    v_start_time, v_dur_hdr, a_dur_hdr = _get_stream_start_and_durs(probe)
    v_nb_frames = _get_video_nb_frames(probe)
    if v_nb_frames <= 0:
        v_nb_frames = _count_mp4_frames(in_mp4)
    total_dur = _clamp_dur_to_video_frames(min(raw_total_dur, v_dur_hdr or raw_total_dur), v_nb_frames, args.fps, safety_frames=2)
    eof_clamped = (raw_total_dur - total_dur) > 0.01
    print(
        f"[SMART-CUT] Input: {in_mp4.name} (hdr={raw_total_dur:.2f}s, v_nb_frames={v_nb_frames}, safe_dur={total_dur:.2f}s"
        f"{' [EOF-CLAMPED]' if eof_clamped else ''}, v_start={v_start_time:.4f}s)",
        flush=True,
    )

    # 1. Extract dual WAVs (reuse if already extracted cleanly on warm VM!)
    wav48 = work / "full_48k.wav"
    wav16 = work / "full_16k.wav"
    if wav48.exists() and wav16.exists() and wav48.stat().st_size > 1_000_000:
        t_ext = 0.0
        print("[1/6] Reusing cached 48k+16k WAVs!", flush=True)
    else:
        t_ext = _extract_dual_wavs(in_mp4, wav48, wav16)
        print(f"[1/6] Extracted 48k+16k WAVs in {t_ext}s", flush=True)

    # 2. Silero VAD (speech_pad_ms=0!) + Word-level Whisper (auto-reuse warm cache if duration matches!)
    t_vw0 = time.time()
    vw_cache = work / "_vw" / "_vad_whisper.json"
    vw = None
    if vw_cache.exists() and vw_cache.stat().st_size > 1000:
        try:
            cand = json.loads(vw_cache.read_text(encoding="utf-8"))
            if cand.get("ok") and abs(float(cand.get("duration_sec", 0.0)) - total_dur) <= 3.0 and cand.get("words"):
                vw = cand
                print(f"[2/6] Reusing cached VAD+Whisper! speech_iv={len(vw['speech_intervals'])} segs={len(vw['segments'])} words={len(vw['words'])}", flush=True)
        except Exception:
            vw = None
    if vw is None:
        vw = _run_vad_and_word_whisper(wav16, work / "_vw", vad_speech_pad_ms=0)
    t_vw = round(time.time() - t_vw0, 2)
    speech_iv = vw["speech_intervals"]
    segments = vw["segments"]
    words = vw["words"]
    print(f"[2/6] VAD+Whisper ready in {t_vw}s | speech_iv={len(speech_iv)} | segs={len(segments)} | words={len(words)}", flush=True)

    # 3. Gemini Semantic Editorial Cuts (micro-utterance IDs, or explicit --cuts-json override!)
    t_g0 = time.time()
    sem_cuts: List[Dict[str, Any]] = []
    sem_meta: Dict[str, Any] = {"enabled": False, "model_used": "", "chunks": 0, "raw_cuts": 0, "approved_cuts": 0, "approved_cut_sec": 0.0, "approved_cut_pct": 0.0, "errors": []}
    gem_cache = work / "_gemini_cuts.json"
    if args.cuts_json:
        loaded = json.loads(pathlib.Path(args.cuts_json).read_text(encoding="utf-8-sig"))
        sem_cuts = loaded["cuts"] if isinstance(loaded, dict) and "cuts" in loaded else list(loaded)
        tot_sc = round(sum(float(c.get("duration_sec", float(c["end_sec"]) - float(c["start_sec"]))) for c in sem_cuts), 2)
        sem_meta = {
            "enabled": True, "model_used": "manual_override", "chunks": 0,
            "raw_cuts": len(sem_cuts), "approved_cuts": len(sem_cuts),
            "approved_cut_sec": tot_sc, "approved_cut_pct": round(100.0 * tot_sc / max(1.0, total_dur), 2),
            "errors": [],
        }
        print(f"[3/6] Loaded {len(sem_cuts)} explicit cuts from {args.cuts_json} ({tot_sc}s)", flush=True)
    elif not args.no_gemini:
        if gem_cache.exists() and gem_cache.stat().st_size > 10:
            try:
                gc = json.loads(gem_cache.read_text(encoding="utf-8"))
                if abs(float(gc.get("total_dur", 0.0)) - total_dur) <= 3.0 and gc.get("cuts"):
                    sem_cuts = gc["cuts"]
                    sem_meta = gc["meta"]
                    print(f"[3/6] Reusing cached Gemini cuts ({len(sem_cuts)} approved)!", flush=True)
            except Exception:
                sem_cuts = []
        if not sem_cuts:
            sem_cuts, sem_meta = detect_semantic_cuts_gemini(segments, words, total_dur, intro_guard_sec=args.intro_guard)
            if sem_cuts:
                try:
                    gem_cache.write_text(json.dumps({"total_dur": total_dur, "cuts": sem_cuts, "meta": sem_meta}, ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass
    t_g = round(time.time() - t_g0, 2)
    print(f"[3/6] Gemini ({sem_meta.get('model_used') or 'off'}) in {t_g}s | approved={len(sem_cuts)} ({sem_meta.get('approved_cut_sec', 0)}s = {sem_meta.get('approved_cut_pct', 0)}%) | errors={len(sem_meta.get('errors', []))}", flush=True)

    # 4. Detect interior black/fade seam frames (V-11) + build strict frame-aligned Keep-EDL
    seam_cuts = _detect_black_seam_spans(in_mp4, total_dur, intro_guard_sec=args.intro_guard, outro_guard_sec=15.0)
    if seam_cuts:
        print(f"[4/6] Auto-detected {len(seam_cuts)} interior black/fade seam span(s) ({sum(b - a for a, b in seam_cuts):.2f}s) — excluding!", flush=True)
    edl, edl_stats = build_strict_keep_edl(
        speech_iv, words, sem_cuts, wav48, total_dur,
        min_silence_sec=args.min_silence, keep_pad_sec=args.keep_pad, fps=args.fps,
        black_seam_cuts=seam_cuts,
    )
    print(f"[4/6] Strict EDL: {edl_stats['keep_segments']} keep segs | 0w_spikes={edl_stats['vad_dropped_blips']} | seams={edl_stats['black_seam_cuts']} | gap_tol={edl_stats['effective_gap_tol_sec']}s | {total_dur:.1f}s -> {edl_stats['after_sec']:.1f}s (saved {edl_stats['saved_sec']:.1f}s = {edl_stats['saved_pct']:.1f}%)", flush=True)

    if args.dry_run:
        rep = {
            "dry_run": True,
            "input": str(in_mp4),
            "before_sec": round(total_dur, 2),
            "after_sec": edl_stats["after_sec"],
            "saved_sec": edl_stats["saved_sec"],
            "saved_pct": edl_stats["saved_pct"],
            "vad_backend": vw.get("vad_backend"),
            "whisper": vw.get("whisper"),
            "edl_stats": edl_stats,
            "gemini_meta": sem_meta,
            "semantic_cuts": sem_cuts,
            "timings_sec": {"extract_sec": t_ext, "vad_whisper_sec": t_vw, "gemini_sec": t_g, "total_sec": round(time.time() - t_all, 2)},
        }
        if args.report_json:
            pathlib.Path(args.report_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.report_md:
            _write_markdown_report(rep, pathlib.Path(args.report_md))
        print("[DRY-RUN] Reports written cleanly; skipping encode.", flush=True)
        return

    # 5. Fast PTS-locked GPU batch trim + sample-accurate streaming PCM splice + 192k fast AAC + mux
    t_tr0 = time.time()
    spliced_wav = work / "audio_cut_48k.wav"
    final_m4a = work / "audio_cut_192k.m4a"

    def _audio_job() -> None:
        splice_pcm_edl(wav48, edl, spliced_wav, intro_sec=0.0, outro_sec=0.0, fade_ms=15.0, gain_db=0.0)
        run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-i", str(spliced_wav),
            "-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k", "-ar", "48000", "-ac", "1",
            str(final_m4a),
        ], check=True, timeout=300.0)

    overlay_patches: List[Dict[str, Any]] = []
    if args.overlay_patches_json:
        overlay_patches = json.loads(pathlib.Path(args.overlay_patches_json).read_text(encoding="utf-8-sig"))
        print(f"[5/6] Loaded {len(overlay_patches)} single-pass overlay patches from {args.overlay_patches_json}", flush=True)

    smoke_idx: Optional[List[int]] = None
    if args.smoke_batches:
        smoke_idx = [int(x.strip()) for x in args.smoke_batches.split(",") if x.strip().isdigit()]
        print(f"[SMOKE] Running ONLY batches {smoke_idx}...", flush=True)
        batch_paths, trim_stats = _render_video_batches(
            in_mp4, edl, work, v_start_time=v_start_time, total_dur=total_dur,
            fps=args.fps, batch_size=args.batch_size, max_workers=args.workers,
            overlay_patches=overlay_patches, batch_indices=smoke_idx,
        )
        print(f"[SMOKE] OK! {trim_stats}", flush=True)
        return

    with ThreadPoolExecutor(max_workers=1) as aex:
        afut = aex.submit(_audio_job)
        batch_paths, trim_stats = _render_video_batches(
            in_mp4, edl, work, v_start_time=v_start_time, total_dur=total_dur,
            fps=args.fps, batch_size=args.batch_size, max_workers=args.workers,
            overlay_patches=overlay_patches,
        )
        afut.result()
    t_tr = round(time.time() - t_tr0, 2)
    print(f"[5/6] Trim done in {t_tr}s | cuda_ok={trim_stats['cuda_ok']}/{trim_stats['batches']} | max_ferr={trim_stats['max_batch_frame_err']}", flush=True)

    t_m0 = time.time()
    vlist = work / "trim_concat.txt"
    vlist.write_text("\n".join("file '" + p.as_posix().replace("'", "'\\''") + "'" for p in batch_paths), encoding="utf-8")
    run_cmd([
        "ffmpeg", "-y", "-hide_banner",
        "-f", "concat", "-safe", "0", "-i", str(vlist),
        "-i", str(final_m4a),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "copy", "-c:a", "copy",
        "-movflags", "+faststart", str(out_mp4),
    ], check=True, timeout=300.0)
    t_m = round(time.time() - t_m0, 2)

    # 6. Full 7-Gate Post-Cut QA + Overlap-free SRT
    out_probe = probe_media(out_mp4)
    out_dur = get_duration(out_probe)
    _, out_v_dur, out_a_dur = _get_stream_start_and_durs(out_probe)
    av_sync_dur_diff = round(abs(out_v_dur - out_a_dur), 3)
    edl_dur_diff = round(abs(out_dur - edl_stats["after_sec"]), 3)
    sil_qa = _run_silence_qa(out_mp4, noise_db=-32.0, min_d=1.0)
    loud = measure_loudness_fast(out_mp4)
    cam_flashes, audio_mute_holes = _run_3win_flash_and_mute_qa(out_mp4, out_dur)
    srt_count = 0
    if args.srt_out:
        srt_count = _write_remapped_srt(segments, edl, pathlib.Path(args.srt_out), fps=args.fps, words=words)

    saved_pct = round(100.0 * max(0.0, total_dur - out_dur) / max(1.0, total_dur), 2)
    gem_pct = float(sem_meta.get("approved_cut_pct", 0.0))
    gates = {
        "silence_ge_2s_free": sil_qa["remaining_silences_ge_2s"] == 0,
        "av_sync_pass": (av_sync_dur_diff <= 0.08) and (edl_dur_diff <= 0.08),
        "lufs_pass": abs(loud["lufs"] - (-14.0)) <= 1.2,
        "tp_pass": loud["tp"] <= -0.8,
        "audio_glitch_free": audio_mute_holes == 0,
        "flash_free": cam_flashes == 0,
        "sanity_cap_pass": (saved_pct <= 35.0) and (gem_pct <= 15.0),
    }
    gates["qa_pass"] = all(gates.values())

    rep = {
        "dry_run": False,
        "input": str(in_mp4),
        "output": str(out_mp4),
        "before_sec": round(total_dur, 2),
        "after_sec": round(out_dur, 2),
        "out_video_dur_sec": round(out_v_dur, 3),
        "out_audio_dur_sec": round(out_a_dur, 3),
        "av_sync_dur_diff_sec": av_sync_dur_diff,
        "edl_dur_diff_sec": edl_dur_diff,
        "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        "saved_sec": round(max(0.0, total_dur - out_dur), 2),
        "saved_pct": saved_pct,
        "vad_backend": vw.get("vad_backend"),
        "whisper": vw.get("whisper"),
        "edl_stats": edl_stats,
        "gemini_meta": sem_meta,
        "semantic_cuts": sem_cuts,
        "trim_stats": trim_stats,
        "silence_qa": sil_qa,
        "loudness": loud,
        "cam_flashes": cam_flashes,
        "audio_mute_holes": audio_mute_holes,
        "srt_entries": srt_count,
        "timings_sec": {
            "extract_sec": t_ext,
            "vad_whisper_sec": t_vw,
            "gemini_sec": t_g,
            "trim_sec": t_tr,
            "mux_sec": t_m,
            "total_sec": round(time.time() - t_all, 2),
        },
        "gates": gates,
    }
    if args.report_json:
        pathlib.Path(args.report_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.report_md:
        _write_markdown_report(rep, pathlib.Path(args.report_md))

    print(
        f"[6/6] DONE! {total_dur/60:.2f}m -> {out_dur/60:.2f}m (saved {rep['saved_sec']/60:.2f}m = {saved_pct:.1f}%) | "
        f"sil>=2s={sil_qa['remaining_silences_ge_2s']} sil>=1s={sil_qa['remaining_silences_ge_1s']} max={sil_qa['max_remaining_silence_sec']}s | "
        f"av_diff={av_sync_dur_diff}s | LUFS={loud['lufs']} TP={loud['tp']} | qa_pass={gates['qa_pass']} | total={rep['timings_sec']['total_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
