"""Fail-open Local Whisper Transcription + Context Scanner + Optional Gemini Multimodal API
+ Clickable Arabic RTL review_edl.html generator for Tier 2 (FLAG-ONLY) quality review."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
import pathlib
import re
import shutil
import site
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


def _resolve_whisper_py() -> pathlib.Path:
    env_py = os.environ.get("WHISPER_PY", "").strip()
    if env_py:
        return pathlib.Path(env_py)
    if os.name == "nt":
        win_venv = pathlib.Path(r"D:\gemini\venvs\whisper\Scripts\python.exe")
        if win_venv.exists():
            return win_venv
    return pathlib.Path(sys.executable)


def _resolve_ffmpeg_bin() -> str:
    return shutil.which("ffmpeg") or r"D:\gemini\tools\ffmpeg\bin\ffmpeg.exe"


WHISPER_PY = _resolve_whisper_py()
FFMPEG_BIN = _resolve_ffmpeg_bin()

# Egyptian Arabic retake / slip / interruption cues (FLAG-ONLY — never auto-delete!)
RETAKE_CUES = [
    ("معلش هعيد", "P1", "إعادة محتملة"),
    ("هعيد تاني", "P1", "إعادة محتملة"),
    ("نعيد تاني", "P1", "إعادة محتملة"),
    ("استنى كده", "P1", "توقف/تصحيح محتمل"),
    ("اتلخبطت", "P0", "خطأ لفظي/علمي محتمل"),
    ("غلطت", "P0", "خطأ/تصحيح محتمل"),
    ("مش بالموجب", "P0", "تصحيح إشارة محتمل"),
    ("مش بالسالب", "P0", "تصحيح إشارة محتمل"),
    ("آسف يا", "P1", "اعتذار/إعادة محتملة"),
    ("ثانية واحدة", "P2", "مقاطعة/توقف مؤقت"),
    ("اقفل الباب", "P1", "مقاطعة خارجية"),
    ("التليفون", "P1", "مقاطعة محتملة"),
    ("معلش يا شباب", "P2", "ملاحظة/توقف محتمل"),
]


def _fmt_ts(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, r = divmod(s, 3600)
    m, ss = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{ss:02d}" if h else f"{m:02d}:{ss:02d}"


def _fmt_srt(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, r = divmod(ms, 3_600_000)
    m, r = divmod(r, 60_000)
    s, ms = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _load_gemini_api_key() -> str:
    """Load GEMINI_API_KEY from env, then user config .env, then skill .env. Never logs the key."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    candidates = [
        pathlib.Path.home() / ".config" / "teacher-lecture-studio" / ".env",
        pathlib.Path(__file__).resolve().parent.parent / ".env",
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
        except Exception:
            continue
    return ""


def _linux_cuda_ld_library_path() -> str:
    """Locate pip-installed nvidia/cudnn/lib & nvidia/cublas/lib directories on Linux."""
    if os.name == "nt":
        return ""
    roots: List[pathlib.Path] = [pathlib.Path(sys.prefix)]
    try:
        roots.extend(pathlib.Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    try:
        usp = site.getusersitepackages()
        if usp:
            roots.append(pathlib.Path(usp))
    except Exception:
        pass
    found: List[str] = []
    seen = set()
    for r in roots:
        for base in (r, r / "lib", *r.glob("lib/python*/site-packages")):
            nv = base / "nvidia"
            if not nv.exists():
                continue
            for sub in nv.glob("*/lib"):
                if sub.is_dir():
                    sp = str(sub.resolve())
                    if sp not in seen:
                        seen.add(sp)
                        found.append(sp)
    return ":".join(found)


def run_local_whisper(
    audio_path: pathlib.Path,
    out_dir: pathlib.Path,
    stem: str,
    prompt: str = "",
    model_name: str = "large-v3-turbo",
    device: str = "auto",
    compute_type: str = "",
    batch_size: int = 0,
) -> Dict[str, Any]:
    """Run faster-whisper inside an isolated venv on Windows or current Python on Linux/Colab (fail-open)."""
    whisper_py = _resolve_whisper_py()
    if not whisper_py.exists():
        return {"ok": False, "error": f"Whisper Python missing: {whisper_py}", "segments": []}

    out_dir.mkdir(parents=True, exist_ok=True)
    tr_json = out_dir / f"{stem}_transcript.json"
    srt_path = out_dir / f"{stem}.srt"

    worker_code = r"""
import ctypes, json, os, pathlib, shutil, subprocess, sys
if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\gemini\cache\huggingface")
else:
    os.environ.setdefault("HF_HOME", str(pathlib.Path.home() / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Register pip-installed NVIDIA CUDA DLL directories (cublas/bin, cudnn/bin) on Windows
if os.name == "nt":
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

import inspect, time
import ctranslate2, numpy as np
from faster_whisper import WhisperModel

audio_path, out_json, model_name, req_dev, prompt, req_ctype, req_bsz = sys.argv[1:8]
req_bsz_i = int(req_bsz or "0")
audio = None
try:
    import soundfile as sf
    sinfo = sf.info(audio_path)
    if int(sinfo.samplerate) == 16000 and int(sinfo.channels) == 1:
        audio, _ = sf.read(audio_path, dtype="float32")
except Exception:
    audio = None
if audio is None:
    ffmpeg_bin = shutil.which("ffmpeg") or r"D:\gemini\tools\ffmpeg\bin\ffmpeg.exe"
    raw = subprocess.check_output(
        [ffmpeg_bin, "-nostdin", "-threads", "0", "-i", audio_path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        stderr=subprocess.DEVNULL,
    )
    audio = np.frombuffer(raw, np.float32)

attempts = []
if req_dev in ("auto", "cuda") and ctranslate2.get_cuda_device_count() > 0:
    cuda_ok = True
    if os.name == "nt":
        try:
            ctypes.CDLL("cublas64_12.dll")
        except Exception as exc:
            cuda_ok = False
            print(f"[WARN] CUDA cublas64_12.dll unavailable ({exc}); falling back to CPU!", file=sys.stderr)
    if cuda_ok:
        pref_ct = req_ctype or "int8_float16"
        attempts.append((model_name, "cuda", pref_ct))
        if pref_ct != "int8_float16":
            attempts.append((model_name, "cuda", "int8_float16"))
        if model_name != "medium":
            attempts.append(("medium", "cuda", "int8_float16"))
attempts.append(("small" if model_name == "large-v3-turbo" else model_name, "cpu", "int8"))

last_err = None
chosen = None
segs_list = None
info = None
wh_timings = {"load_sec": 0.0, "transcribe_sec": 0.0}
for m_name, dev, ctype in attempts:
    if dev == "cpu" and last_err is not None:
        print(f"[WARN] CUDA Whisper FAILED ({last_err}); falling back to CPU {m_name}/{ctype}!", file=sys.stderr)
    try:
        _tl = time.perf_counter()
        model = WhisperModel(m_name, device=dev, compute_type=ctype)
        wh_timings["load_sec"] = round(time.perf_counter() - _tl, 2)
        used_batched = False
        anti_loop = {
            "condition_on_previous_text": False,
            "repetition_penalty": 1.15,
            "no_repeat_ngram_size": 3,
            "hallucination_silence_threshold": 1.5,
        }
        _tt = time.perf_counter()
        try:
            from faster_whisper import BatchedInferencePipeline
            pipe = BatchedInferencePipeline(model=model)
            bsz = (req_bsz_i if req_bsz_i > 0 else 10) if dev == "cuda" else 4
            sig_p = inspect.signature(pipe.transcribe).parameters
            kw_p = {k: v for k, v in anti_loop.items() if k in sig_p}
            segs, info = pipe.transcribe(
                audio, language="ar", batch_size=bsz, beam_size=1,
                vad_filter=True, word_timestamps=False,
                initial_prompt=prompt or None, **kw_p,
            )
            used_batched = True
        except Exception:
            sig_m = inspect.signature(model.transcribe).parameters
            kw_m = {k: v for k, v in anti_loop.items() if k in sig_m}
            segs, info = model.transcribe(
                audio, language="ar", beam_size=1,
                vad_filter=True, word_timestamps=False,
                initial_prompt=prompt or None, **kw_m,
            )
        # Filter degenerate single-word repetition loops if any slip through
        items = []
        for s in segs:
            txt = s.text.strip()
            if not txt:
                continue
            words = txt.split()
            if len(words) >= 12 and (len(set(w.lower() for w in words)) / len(words)) < 0.22:
                continue
            items.append({"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": txt})
        wh_timings["transcribe_sec"] = round(time.perf_counter() - _tt, 2)
        chosen = (m_name, dev, ctype + ("-batched" if used_batched else ""))
        segs_list = items
        break
    except Exception as exc:
        last_err = f"{m_name}/{dev}: {exc}"
        continue

if chosen is None:
    raise RuntimeError(f"All Whisper attempts failed. Last: {last_err}")

m_name, dev, ctype = chosen
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"language": info.language, "device": dev, "compute_type": ctype, "model": m_name, "timings": wh_timings, "segments": segs_list}, f, ensure_ascii=False, indent=2)
print(f"OK {dev} {m_name} {len(segs_list)}")
"""
    try:
        env = os.environ.copy()
        ld_extra = _linux_cuda_ld_library_path()
        if ld_extra:
            env["LD_LIBRARY_PATH"] = f"{ld_extra}:{env.get('LD_LIBRARY_PATH', '')}".strip(":")
        res = subprocess.run(
            [str(whisper_py), "-c", worker_code, str(audio_path), str(tr_json), model_name, device, prompt, compute_type, str(batch_size or 0)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, env=env,
        )
        if res.stderr and "[WARN]" in res.stderr:
            for ln in res.stderr.splitlines():
                if "[WARN]" in ln:
                    print(ln, flush=True)
        if res.returncode != 0 or not tr_json.exists():
            return {"ok": False, "error": (res.stderr or res.stdout)[-400:], "segments": []}
        data = json.loads(tr_json.read_text(encoding="utf-8"))
        # Write clean SRT
        srt_lines = []
        for i, seg in enumerate(data.get("segments", []), 1):
            srt_lines.append(f"{i}\n{_fmt_srt(seg['start'])} --> {_fmt_srt(seg['end'])}\n{seg['text']}\n")
        srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
        return {
            "ok": True,
            "transcript_json": str(tr_json),
            "srt": str(srt_path),
            "device": data.get("device"),
            "model": data.get("model"),
            "compute_type": data.get("compute_type"),
            "segments": data.get("segments", []),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:300], "segments": []}


def scan_heuristic_flags(
    segments: List[Dict[str, Any]],
    frozen_spans: Optional[List[Dict[str, float]]] = None,
    sync_info: Optional[Dict[str, Any]] = None,
    audio_snr: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    flags: List[Dict[str, Any]] = []

    if sync_info and not sync_info.get("sync_confident", True):
        flags.append({
            "severity": "P0",
            "time_sec": 0.0,
            "kind": "sync_low_confidence",
            "reason": f"ثقة المزامنة ضعيفة ({sync_info.get('confidence_start')}) — لم يتم تطبيق إزاحة تلقائية",
            "quote": f"raw_offset={sync_info.get('raw_offset_sec')}s",
        })

    if audio_snr:
        best_snr = max(audio_snr.values())
        if best_snr < 18.0:
            flags.append({
                "severity": "P1",
                "time_sec": 0.0,
                "kind": "low_snr_audio",
                "reason": f"نقاء الصوت الأصلي منخفض ({best_snr:.1f} dB SNR) — يُنصح بمراجعة الضوضاء والصدى",
                "quote": str(audio_snr),
            })

    for sp in frozen_spans or []:
        flags.append({
            "severity": "P0",
            "time_sec": sp["start_sec"],
            "kind": "frozen_tablet",
            "reason": f"تجمّد محتمل في شاشة التابلت لمدة {sp['duration_sec']:.0f} ثانية",
            "quote": f"{_fmt_ts(sp['start_sec'])} → {_fmt_ts(sp['end_sec'])}",
        })

    prev_norm = ""
    for seg in segments:
        txt = seg.get("text", "")
        t = float(seg.get("start", 0.0))
        for cue, sev, reason in RETAKE_CUES:
            if cue in txt:
                flags.append({
                    "severity": sev,
                    "time_sec": t,
                    "kind": "retake_cue",
                    "reason": f"{reason} (كلمة دلالية: «{cue}»)",
                    "quote": txt,
                })
                break
        # Simple adjacent repeated start detection (4+ words)
        norm = re.sub(r"\s+", " ", txt).strip()
        words = norm.split()
        if len(words) >= 4 and prev_norm and norm.startswith(" ".join(prev_norm.split()[:4])):
            flags.append({
                "severity": "P1",
                "time_sec": t,
                "kind": "repeated_phrase",
                "reason": "تكرار نفس بداية الجملة (ممكن إعادة أو تأكيد تعليمي — راجع يدوياً)",
                "quote": txt,
            })
        prev_norm = norm

    flags.sort(key=lambda x: ({"P0": 0, "P1": 1, "P2": 2}.get(x["severity"], 3), x["time_sec"]))
    return flags


def extract_keyframe(video_path: pathlib.Path, t_sec: float, out_jpg: pathlib.Path) -> Optional[pathlib.Path]:
    try:
        subprocess.run(
            [_resolve_ffmpeg_bin(), "-y", "-ss", f"{max(0.0, t_sec):.2f}", "-i", str(video_path),
             "-frames:v", "1", "-vf", "scale=480:-1", "-q:v", "4", str(out_jpg)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return out_jpg if out_jpg.exists() else None
    except Exception:
        return None


def _dedupe_chapters(chapters: List[Dict[str, Any]], min_gap_sec: float = 45.0) -> List[Dict[str, Any]]:
    """Sort chapters by start_sec, drop overlapping near-duplicates within min_gap_sec, pin first to 0."""
    if not chapters:
        return []
    ordered = sorted(chapters, key=lambda x: float(x.get("start_sec", 0.0)))
    kept: List[Dict[str, Any]] = []
    for ch in ordered:
        t = max(0.0, float(ch.get("start_sec", 0.0)))
        title = str(ch.get("title", "")).strip()
        if not title:
            continue
        if not kept:
            item = dict(ch)
            item["start_sec"] = 0.0
            kept.append(item)
        elif (t - float(kept[-1]["start_sec"])) >= min_gap_sec:
            item = dict(ch)
            item["start_sec"] = round(t, 2)
            kept.append(item)
    return kept


def _extract_gemini_text(body: Dict[str, Any]) -> str:
    """Safely extract non-thought text part from Gemini thinking-capable responses."""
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


def _gemini_post_json(payload_bytes: bytes, api_key: str, timeout: int = 60) -> Dict[str, Any]:
    """Send generateContent via x-goog-api-key header (never puts key in URL).
    Uses live model fallback chain (gemini-flash-latest -> 3.8-flash -> 3.5-flash-lite)
    and automatically strips thinkingConfig if an endpoint rejects it with HTTP 400."""
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    urls = [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
    ]
    if api_key.startswith("AQ."):
        urls.append("https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-3.5-flash-lite:generateContent")

    payload_no_think = payload_bytes
    try:
        obj = json.loads(payload_bytes.decode("utf-8"))
        if isinstance(obj.get("generationConfig"), dict) and "thinkingConfig" in obj["generationConfig"]:
            obj["generationConfig"].pop("thinkingConfig", None)
            payload_no_think = json.dumps(obj).encode("utf-8")
    except Exception:
        pass

    last_exc: Optional[Exception] = None
    for idx, url in enumerate(urls):
        for body_try in (payload_bytes, payload_no_think):
            req = urllib.request.Request(url, data=body_try, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 400 and body_try is payload_bytes and payload_no_think is not payload_bytes:
                    continue
                if idx < len(urls) - 1 and exc.code in (400, 401, 403, 404, 429, 500, 503):
                    break
                raise
    if last_exc:
        raise last_exc
    raise RuntimeError("No Gemini endpoint attempted")


def gemini_analyze_optional(
    segments: List[Dict[str, Any]],
    video_path: pathlib.Path,
    lesson_title: str,
    subject: str,
    work_dir: pathlib.Path,
) -> Optional[Dict[str, Any]]:
    """Fail-open parallel chunked Gemini Multimodal API analysis (10-min chunks, 30s overlap,
    thinkingBudget=0 to minimize token cost, <45s chapter deduplication!)."""
    api_key = _load_gemini_api_key()
    if not api_key or not segments:
        return None

    work_dir.mkdir(parents=True, exist_ok=True)
    chunks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    win_start = segments[0]["start"] if segments else 0.0
    for s in segments:
        cur.append(s)
        if s["end"] - win_start >= 600.0:
            chunks.append(cur)
            overlap = [x for x in cur if x["end"] >= s["end"] - 30.0]
            cur = overlap
            win_start = overlap[0]["start"] if overlap else s["end"]
    if cur:
        chunks.append(cur)

    _chapter_schema = {
        "type": "OBJECT",
        "properties": {
            "unit_title": {"type": "STRING"},
            "chapters": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "start_sec": {"type": "INTEGER"},
                        "title": {"type": "STRING"},
                        "pinned_law": {"type": "STRING"},
                    },
                    "required": ["start_sec", "title"],
                },
            },
            "reels": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "start_sec": {"type": "INTEGER"},
                        "end_sec": {"type": "INTEGER"},
                        "hook": {"type": "STRING"},
                    },
                    "required": ["start_sec", "end_sec", "hook"],
                },
            },
            "flags": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "time_sec": {"type": "INTEGER"},
                        "severity": {"type": "STRING"},
                        "reason": {"type": "STRING"},
                    },
                    "required": ["time_sec", "severity", "reason"],
                },
            },
        },
        "required": ["chapters"],
    }

    def _process_chunk(item: tuple[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
        ci, ch_segs = item
        c_start = ch_segs[0]["start"]
        c_end = ch_segs[-1]["end"]
        c_start_i = int(round(c_start))
        c_end_i = int(round(c_end))
        lines = [f"[t={int(round(s['start']))}s] {s['text']}" for s in ch_segs]
        parts: List[Dict[str, Any]] = [{
            "text": (
                f"You are reviewing chunk {ci+1}/{len(chunks)} (seconds {c_start_i}s to {c_end_i}s) "
                f"of an Egyptian Arabic {subject} tablet lecture titled '{lesson_title}'. "
                "Analyze the timestamped transcript and attached tablet keyframes. Return STRICT JSON matching schema: "
                '{"unit_title":"exact unit/topic actually taught in this chunk (<=32 chars, e.g. Unit 6 • Stories & Revision)","chapters":[{"start_sec":0,"title":"<=24 chars concise title","pinned_law":"exact unit label"}],'
                '"reels":[{"start_sec":0,"end_sec":45,"hook":"..."}],'
                '"flags":[{"time_sec":0,"severity":"P0|P1|P2","reason":"..."}]}. '
                f"CRITICAL: start_sec, end_sec, and time_sec MUST be integer SECONDS copied strictly from the [t=XXXs] tags "
                f"(between {c_start_i} and {max(c_start_i, c_end_i - 15)}). NEVER encode MM:SS as digits! "
                "Return 3-6 sharp, exam-searchable micro-chapters per 10-minute chunk. "
                "Keep Arabic titles in natural Arabic and English section titles in natural English — DO NOT translate! "
                "Keep every chapter title under 24 characters so pills never truncate, and ground unit_title strictly in what the teacher actually teaches in this chunk (never guess Unit 1).\n\n"
                f"Transcript:\n" + "\n".join(lines)
            )
        }]
        for frac in (0.2, 0.55, 0.85):
            t_kf = c_start + (c_end - c_start) * frac
            kf = extract_keyframe(video_path, t_kf, work_dir / f"gkf_c{ci}_{int(frac*100)}.jpg")
            if kf:
                b64 = base64.b64encode(kf.read_bytes()).decode("ascii")
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

        payload_obj = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": _chapter_schema,
                "temperature": 0.2,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        payload_bytes = json.dumps(payload_obj).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt in range(2):
            try:
                body = _gemini_post_json(payload_bytes, api_key, timeout=120)
                return _parse_json_lenient(_extract_gemini_text(body))
            except Exception as exc:
                last_err = exc
                if attempt == 0:
                    payload_obj["generationConfig"].pop("responseSchema", None)
                    payload_bytes = json.dumps(payload_obj).encode("utf-8")
        raise last_err if last_err else RuntimeError("Chunk JSON parse failed")

    try:
        with ThreadPoolExecutor(max_workers=min(6, max(1, len(chunks)))) as ex:
            results = list(ex.map(_process_chunk, enumerate(chunks)))
        all_chapters: List[Dict[str, Any]] = []
        all_reels: List[Dict[str, Any]] = []
        all_flags: List[Dict[str, Any]] = []
        unit_titles: List[str] = []
        for parsed in results:
            ut = str(parsed.get("unit_title") or "").strip()
            if ut and ut not in unit_titles:
                unit_titles.append(ut)
            all_chapters.extend(parsed.get("chapters", []) or [])
            all_reels.extend(parsed.get("reels", []) or [])
            all_flags.extend(parsed.get("flags", []) or [])

        total_end = float(segments[-1]["end"]) if segments else 0.0
        total_span = (total_end - float(segments[0]["start"])) if segments else 0.0
        max_ch_sec = max(10.0, total_end - 15.0)
        valid_chapters = [
            ch for ch in all_chapters
            if 0.0 <= float(ch.get("start_sec", -1.0)) <= max_ch_sec
        ]
        valid_reels = [
            {
                **r,
                "start_sec": max(0.0, min(total_end - 5.0, float(r.get("start_sec", 0.0)))),
                "end_sec": max(1.0, min(total_end, float(r.get("end_sec", 45.0)))),
            }
            for r in all_reels
            if float(r.get("start_sec", -1.0)) < total_end - 5.0
        ]
        valid_flags = [
            {**fl, "time_sec": max(0.0, min(total_end, float(fl.get("time_sec", 0.0))))}
            for fl in all_flags
            if 0.0 <= float(fl.get("time_sec", -1.0)) <= total_end + 5.0
        ]
        deduped_chapters = _dedupe_chapters(valid_chapters, min_gap_sec=35.0 if total_span < 1500.0 else 45.0)
        detected_unit = unit_titles[0] if unit_titles else ""
        return {"unit_title": detected_unit, "chapters": deduped_chapters, "reels": valid_reels[:5], "flags": valid_flags}
    except Exception as exc:
        print(f"[WARN] Gemini analysis skipped (fail-open): {str(exc)[:180]}")
        return None


def write_review_edl_html(
    out_html: pathlib.Path,
    lesson_title: str,
    flags: List[Dict[str, Any]],
    chapters: Optional[List[Dict[str, Any]]],
    reels: Optional[List[Dict[str, Any]]],
    video_path: pathlib.Path,
    thumbs_dir: pathlib.Path,
) -> None:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    shown_flags = flags[:40]

    def _grab_thumb(item: tuple[int, Dict[str, Any]]) -> Optional[pathlib.Path]:
        i, fl = item
        return extract_keyframe(video_path, float(fl.get("time_sec", 0.0)), thumbs_dir / f"flag_{i:02d}.jpg")

    with ThreadPoolExecutor(max_workers=6) as ex:
        thumb_paths = list(ex.map(_grab_thumb, enumerate(shown_flags)))

    rows_html = []
    for i, (fl, thumb_path) in enumerate(zip(shown_flags, thumb_paths)):
        sev = fl.get("severity", "P2")
        sev_col = {"P0": "#EF4444", "P1": "#F59E0B", "P2": "#38BDF8"}.get(sev, "#94A3B8")
        img_tag = f'<img src="{thumb_path.as_uri()}" style="width:190px;border-radius:10px;border:1px solid #334155;"/>' if thumb_path else ""
        rows_html.append(f"""
        <div class="card">
          <div style="display:flex;gap:16px;align-items:flex-start;">
            <div style="flex:1;">
              <span class="sev" style="background:{sev_col}22;color:{sev_col};border:1px solid {sev_col}66;">{html.escape(sev)}</span>
              <span class="ts">{_fmt_ts(float(fl.get('time_sec', 0.0)))}</span>
              <div class="reason">{html.escape(fl.get('reason', ''))}</div>
              <div class="quote">{html.escape(fl.get('quote', ''))}</div>
            </div>
            {img_tag}
          </div>
        </div>""")

    ch_html = "".join(
        f'<li><span class="ts">{_fmt_ts(float(c.get("start_sec", 0)))}</span> — {html.escape(c.get("title", ""))}</li>'
        for c in (chapters or [])
    ) or "<li>لم يتم تمرير فصول تلقائية</li>"

    rl_html = "".join(
        f'<li><span class="ts">{_fmt_ts(float(r.get("start_sec", 0)))} → {_fmt_ts(float(r.get("end_sec", 0)))}</span> — {html.escape(r.get("hook", ""))}</li>'
        for r in (reels or [])
    ) or "<li>أضف <code>GEMINI_API_KEY</code> مع <code>--gemini-analyze</code> لترشيح لقطات Reels تلقائياً</li>"

    doc = f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8">
    <title>Review EDL — {html.escape(lesson_title)}</title>
    <style>
      body{{font-family:'Segoe UI',system-ui,sans-serif;background:#090E1A;color:#F1F5F9;max-width:1040px;margin:0 auto;padding:30px;}}
      h1{{font-size:28px;margin-bottom:6px;}} h2{{font-size:20px;margin-top:28px;color:#38BDF8;}}
      .note{{color:#94A3B8;font-size:14px;margin-bottom:22px;}}
      .card{{background:#0F172A;border:1px solid #1E293B;border-radius:14px;padding:16px 18px;margin-bottom:12px;}}
      .sev{{padding:2px 10px;border-radius:999px;font-weight:800;font-size:12px;margin-left:8px;}}
      .ts{{font-family:monospace;background:#1E293B;padding:2px 8px;border-radius:6px;color:#FBBF24;font-weight:700;}}
      .reason{{font-size:16px;font-weight:700;margin-top:8px;}}
      .quote{{font-size:14px;color:#94A3B8;margin-top:6px;}}
      ul{{line-height:2;color:#CBD5E1;}}
    </style></head><body>
      <h1>تقرير المراجعة السريع (Tier 2 — Flag Only)</h1>
      <div class="note">الحصة: {html.escape(lesson_title)} • عدد التنبيهات: {len(flags)} (لم يتم حذف أي كلام تلقائياً)</div>
      <h2>التنبيهات المحتملة</h2>
      {''.join(rows_html) if rows_html else '<div class="card">✅ لا توجد تنبيهات حرجة أو إعادات مشبوهة.</div>'}
      <h2>فصول الحصة</h2><ul>{ch_html}</ul>
      <h2>ترشيحات Reels ترويجية</h2><ul>{rl_html}</ul>
    </body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def write_youtube_chapters(out_txt: pathlib.Path, chapters: List[Dict[str, Any]]) -> None:
    lines = []
    for i, c in enumerate(chapters):
        ts = 0.0 if i == 0 else float(c.get("start_sec", 0.0))
        lines.append(f"{_fmt_ts(ts)} {c.get('title', '').strip()}")
    out_txt.write_text("\n".join(lines), encoding="utf-8")


def remap_transcript_segments(
    segments: List[Dict[str, Any]],
    edl: List[Dict[str, Any]],
    intro_sec: float,
    map_fn,
    offset_sec: float = 0.0,
    drift_ratio: float = 1.0,
    source_is_cam: bool = False,
) -> List[Dict[str, Any]]:
    """Map source-audio Whisper segments directly onto the final edited video timeline."""
    out = []
    for s in segments:
        t0, t1 = float(s["start"]), float(s["end"])
        if source_is_cam:
            t0 = (t0 * drift_ratio) + offset_sec
            t1 = (t1 * drift_ratio) + offset_sec
        t0 = max(0.0, t0)
        t1 = max(t0 + 0.1, t1)
        m0 = intro_sec + float(map_fn(t0, edl))
        m1 = max(m0 + 0.3, intro_sec + float(map_fn(t1, edl)))
        out.append({"start": round(m0, 2), "end": round(m1, 2), "text": s["text"]})
    return out


def analyze_segments_and_write_outputs(
    segments: List[Dict[str, Any]],
    tablet_video: pathlib.Path,
    out_dir: pathlib.Path,
    stem: str,
    lesson_title: str,
    subject: str,
    whisper_meta: Dict[str, Any],
    frozen_spans: Optional[List[Dict[str, float]]] = None,
    sync_info: Optional[Dict[str, Any]] = None,
    audio_snr: Optional[Dict[str, float]] = None,
    chapters: Optional[List[Dict[str, Any]]] = None,
    gemini_analyze: bool = False,
    intro_sec: float = 0.0,
) -> Dict[str, Any]:
    """Write SRT/JSON from already-remapped segments + run parallel Gemini + build review_edl.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_json = out_dir / f"{stem}_transcript.json"
    srt_path = out_dir / f"{stem}.srt"
    tr_json.write_text(json.dumps({**whisper_meta, "segments": segments}, ensure_ascii=False, indent=2), encoding="utf-8")
    srt_lines = [f"{i}\n{_fmt_srt(s['start'])} --> {_fmt_srt(s['end'])}\n{s['text']}\n" for i, s in enumerate(segments, 1)]
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    flags = scan_heuristic_flags(segments, frozen_spans=frozen_spans, sync_info=sync_info, audio_snr=audio_snr)
    reels: List[Dict[str, Any]] = []
    auto_chapters = chapters
    detected_unit_title = ""
    gem_used = False

    if gemini_analyze and segments:
        # Gemini keyframe timestamps are on source tablet timeline (subtract intro_sec!)
        gem_segs = [
            {"start": max(0.0, s["start"] - intro_sec), "end": max(0.1, s["end"] - intro_sec), "text": s["text"]}
            for s in segments if s["end"] > intro_sec
        ] or segments
        gem = gemini_analyze_optional(gem_segs, tablet_video, lesson_title, subject, out_dir / f"_{stem}_gem_kf")
        if gem:
            gem_used = True
            detected_unit_title = str(gem.get("unit_title") or "").strip()
            if not auto_chapters and gem.get("chapters"):
                # Shift non-zero chapter start times by intro_sec onto final output timeline
                auto_chapters = []
                for i, ch in enumerate(gem["chapters"]):
                    t_c = 0.0 if i == 0 else round(float(ch.get("start_sec", 0.0)) + intro_sec, 2)
                    auto_chapters.append({**ch, "start_sec": t_c})
                (out_dir / f"{stem}_chapters_auto.json").write_text(
                    json.dumps(auto_chapters, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            reels = [
                {**r, "start_sec": round(float(r.get("start_sec", 0.0)) + intro_sec, 2),
                 "end_sec": round(float(r.get("end_sec", 45.0)) + intro_sec, 2)}
                for r in (gem.get("reels", []) or [])
            ]
            for gf in gem.get("flags", []) or []:
                flags.append({
                    "severity": gf.get("severity", "P1"),
                    "time_sec": float(gf.get("time_sec", 0.0)) + intro_sec,
                    "kind": "gemini_context",
                    "reason": gf.get("reason", ""),
                    "quote": "Gemini Multimodal Check",
                })

    if auto_chapters:
        write_youtube_chapters(out_dir / f"{stem}_youtube_chapters.txt", auto_chapters)

    review_html = out_dir / f"{stem}_review_edl.html"
    write_review_edl_html(
        review_html, lesson_title, flags, auto_chapters, reels, tablet_video, out_dir / f"_{stem}_review_thumbs"
    )
    return {
        "whisper_ok": whisper_meta.get("ok", True),
        "whisper_device": whisper_meta.get("device"),
        "whisper_model": whisper_meta.get("model"),
        "whisper_compute_type": whisper_meta.get("compute_type"),
        "whisper_error": whisper_meta.get("error"),
        "segments_count": len(segments),
        "flags_count": len(flags),
        "gemini_used": gem_used,
        "unit_title": detected_unit_title,
        "chapters": auto_chapters,
        "srt": str(srt_path),
        "transcript_json": str(tr_json),
        "review_edl_html": str(review_html),
    }


def run_transcript_context(
    audio_path: pathlib.Path,
    tablet_video: pathlib.Path,
    out_dir: pathlib.Path,
    stem: str,
    lesson_title: str,
    subject: str,
    prompt: str,
    frozen_spans: Optional[List[Dict[str, float]]] = None,
    sync_info: Optional[Dict[str, Any]] = None,
    audio_snr: Optional[Dict[str, float]] = None,
    chapters: Optional[List[Dict[str, Any]]] = None,
    gemini_analyze: bool = False,
) -> Dict[str, Any]:
    """Fail-open full Tier 1 + Tier 2 sidecar."""
    tr = run_local_whisper(audio_path, out_dir, stem, prompt=prompt)
    segs = tr.get("segments", [])
    flags = scan_heuristic_flags(segs, frozen_spans=frozen_spans, sync_info=sync_info, audio_snr=audio_snr)
    reels: List[Dict[str, Any]] = []
    auto_chapters = chapters
    gem_used = False

    if gemini_analyze and segs:
        gem = gemini_analyze_optional(segs, tablet_video, lesson_title, subject, out_dir / f"_{stem}_gem_kf")
        if gem:
            gem_used = True
            if not auto_chapters and gem.get("chapters"):
                auto_chapters = gem["chapters"]
                (out_dir / f"{stem}_chapters_auto.json").write_text(
                    json.dumps(auto_chapters, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            reels = gem.get("reels", []) or []
            for gf in gem.get("flags", []) or []:
                flags.append({
                    "severity": gf.get("severity", "P1"),
                    "time_sec": float(gf.get("time_sec", 0.0)),
                    "kind": "gemini_context",
                    "reason": gf.get("reason", ""),
                    "quote": "Gemini Multimodal Check",
                })

    if auto_chapters:
        write_youtube_chapters(out_dir / f"{stem}_youtube_chapters.txt", auto_chapters)

    review_html = out_dir / f"{stem}_review_edl.html"
    write_review_edl_html(
        review_html, lesson_title, flags, auto_chapters, reels, tablet_video, out_dir / f"_{stem}_review_thumbs"
    )
    return {
        "whisper_ok": tr.get("ok", False),
        "whisper_device": tr.get("device"),
        "whisper_model": tr.get("model"),
        "whisper_error": tr.get("error"),
        "segments_count": len(segs),
        "flags_count": len(flags),
        "gemini_used": gem_used,
        "chapters": auto_chapters,
        "srt": tr.get("srt"),
        "transcript_json": tr.get("transcript_json"),
        "review_edl_html": str(review_html),
    }
