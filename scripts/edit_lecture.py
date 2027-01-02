"""Master V4 Pipeline for teacher-lecture-studio:
- Pure Zero-Copy CUDA GPU Compositor (NVDEC cuvid -crop -> scale_cuda -> transpose_cuda -> overlay_cuda -> NVENC p1!)
  with transparent fallback to V3.1 Single Punch-Out YUV420p on edge segments.
- Zero-Stall Phase 1 DAG: Windowed Sync (3s) -> [SNR-Gated 1-Pass Audio || GOP-Probed Motion Scan ||
  Polished 1.10x Full-Screen Intro + 6s Lower-Third || Overlapped Anti-Hallucination GPU Whisper]!
- Parallel Gemini 3.5 Flash-Lite exam micro-chapters (dir="auto", 2-line wrap, Thmanyah Serif Display, bigger logo).
- Masked GPU progress bar sliding inside exact punched-out groove (ZERO CPU drawbox!).
- Overlapped Stage 6 final AAC encode & -vn loudness QA -> pure stream-copy final mux!"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from audio_pipeline import (
    analyze_tablet_motion,
    build_motion_aware_edl,
    compute_sync_and_drift_fast,
    denoise_audio,
    estimate_snr_db,
    extract_dual_wav,
    extract_mono_wav,
    fused_align_and_broadcast,
    get_duration,
    get_video_stream_info,
    has_audio_stream,
    map_source_to_output_time,
    measure_loudness,
    measure_loudness_fast,
    probe_media,
    run_cmd,
    splice_pcm_edl,
    split_edl_on_chapters,
)
from hw_profile import detect_hw_profile
from render_overlays import CANVAS_H, CANVAS_W, CHROME_DEFAULT, get_layout_boxes, render_assets, resolve_chrome
from transcript_context import (
    analyze_segments_and_write_outputs,
    remap_transcript_segments,
    run_local_whisper,
    write_youtube_chapters,
)


def _short_git_sha() -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(SCRIPT_DIR.parent), "rev-parse", "--short=7", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return r.stdout.strip()[:7] if r.returncode == 0 else ""
    except Exception:
        return ""


def _first_err_line(stderr: str, rc: int) -> str:
    lines = [
        ln.strip() for ln in (stderr or "").splitlines()
        if ln.strip() and not ln.startswith(("ffmpeg version", "  built with", "  configuration:", "  lib"))
    ]
    return (lines[0] if lines else f"rc={rc}")[:240]


def _parse_audio_br_kbps(val: Any) -> int:
    m = re.search(r"(\d+)", str(val or ""))
    return int(m.group(1)) if m else 128

BATCH_SIZE = 1


def _resolve_config_paths(cfg: Dict[str, Any], cfg_path: pathlib.Path) -> Dict[str, Any]:
    """Resolve relative (and stale Windows-absolute paths on POSIX) against config JSON directory."""
    base_dir = cfg_path.resolve().parent

    def _fix(val: Any) -> Any:
        if not val or not isinstance(val, str):
            return val
        if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", val):
            cand_win = (base_dir / pathlib.PureWindowsPath(val).name).resolve()
            if cand_win.exists():
                return str(cand_win)
            return val
        p = pathlib.Path(val)
        if p.is_absolute():
            return val
        return str((base_dir / p).resolve())

    if cfg.get("logo_path"):
        cfg["logo_path"] = _fix(cfg["logo_path"])
    dp = cfg.get("design_pack")
    if isinstance(dp, dict):
        for k in ("plate_path", "intro_cover_png", "outro_cover_png"):
            if dp.get(k):
                dp[k] = _fix(dp[k])
    return cfg


def _video_codec_args(
    profile: str,
    fps: int,
    gop: int,
    for_cuda_zero_copy: bool = False,
    h264_bf: int = 2,
    hevc_bf: int = 0,
) -> Tuple[List[str], str]:
    """Return (ffmpeg_video_args, fallback_profile_name).
    When for_cuda_zero_copy=True, omit -pix_fmt so FFmpeg never inserts an implicit hwdownload!"""
    pix_nv = [] if for_cuda_zero_copy else ["-pix_fmt", "yuv420p"]
    if profile == "fast-h264-gpu":
        return [
            "-c:v", "h264_nvenc", "-preset", "p2",
            "-rc", "vbr", "-cq", "28", "-b:v", "0", "-maxrate", "4M", "-bufsize", "8M",
            "-bf", str(h264_bf), "-g", str(gop), *pix_nv, "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", "90000",
        ], "fast-h264-qsv"
    if profile == "fast-h264-qsv":
        return [
            "-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "25",
            "-g", str(gop), "-pix_fmt", "nv12", "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", "90000",
        ], "compat-cpu"
    if profile == "upload-gpu":
        bf_args = ["-bf", str(hevc_bf)] if hevc_bf > 0 else ["-bf", "0"]
        return [
            "-c:v", "hevc_nvenc", "-preset", "p3",
            "-rc", "vbr", "-cq", "27", "-b:v", "0", "-maxrate", "3M", "-bufsize", "6M",
            *bf_args, "-tag:v", "hvc1", "-g", str(gop), *pix_nv, "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", "90000",
        ], "upload-qsv"
    if profile == "upload-qsv":
        return [
            "-c:v", "hevc_qsv", "-preset", "medium", "-global_quality", "31",
            "-tag:v", "hvc1", "-g", str(gop), "-pix_fmt", "nv12", "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", "90000",
        ], "tiny-archive"
    if profile == "compat-cpu":
        return [
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-g", str(gop), "-pix_fmt", "yuv420p", "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", "90000",
        ], ""
    if profile == "tiny-archive":
        return [
            "-c:v", "libx265", "-preset", "medium", "-crf", "26",
            "-tag:v", "hvc1", "-g", str(gop), "-pix_fmt", "yuv420p", "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", "90000",
        ], ""
    raise ValueError(f"Unknown profile: {profile}")


def _is_encoder_open_error(stderr: str) -> bool:
    markers = (
        "Error while opening encoder", "nvenc API version", "Cannot load nvcuda",
        "No NVENC capable devices", "Function not implemented", "Unknown encoder",
        "Failed initializing MFX", "Error initializing an MFX",
    )
    return any(m.lower() in (stderr or "").lower() for m in markers)


def _select_working_profile(
    profile: str,
    fps: int,
    gop: int,
    h264_bf: int = 2,
    hevc_bf: int = 0,
) -> Tuple[str, List[str], List[str]]:
    """Probe once upfront; returns (profile_used, cpu_codec_args, cuda_codec_args)."""
    cur = profile
    while True:
        cpu_args, fb = _video_codec_args(cur, fps, gop, for_cuda_zero_copy=False, h264_bf=h264_bf, hevc_bf=hevc_bf)
        res = run_cmd([
            "ffmpeg", "-hide_banner", "-f", "lavfi", "-i", f"color=c=black:s=640x360:r={fps}",
            "-frames:v", "2", *cpu_args, "-an", "-f", "null", "-",
        ], check=False)
        if res.returncode == 0:
            cuda_args, _ = _video_codec_args(cur, fps, gop, for_cuda_zero_copy=True, h264_bf=h264_bf, hevc_bf=hevc_bf)
            return cur, cpu_args, cuda_args
        if fb and _is_encoder_open_error(res.stderr):
            print(f"[WARN] Encoder '{cur}' unavailable; switching to '{fb}'.")
            cur = fb
            continue
        raise RuntimeError(f"Encoder probe failed for '{cur}':\n{res.stderr[-500:]}")


def _video_codec_name(probe: Dict[str, Any]) -> str:
    for s in probe.get("streams", []):
        if s.get("codec_type") == "video":
            return str(s.get("codec_name", "")).lower()
    return ""


def _cuvid_decoder(codec_name: str) -> Optional[str]:
    return {"h264": "h264_cuvid", "hevc": "hevc_cuvid", "h265": "hevc_cuvid", "vp9": "vp9_cuvid"}.get(codec_name)


def _rotate_expr(crop_cfg: Dict[str, Any]) -> str:
    rot = int(crop_cfg.get("rotate_cw", 0) or 0) % 360
    return {90: "transpose=1,", 180: "hflip,vflip,", 270: "transpose=2,"}.get(rot, "")


def _rotate_cam_cuda_or_tiny_cpu(crop_cfg: Dict[str, Any], has_transpose_cuda: bool) -> str:
    rot = int(crop_cfg.get("rotate_cw", 0) or 0) % 360
    if rot == 0:
        return ""
    if has_transpose_cuda:
        return {90: ",transpose_cuda=clock", 180: ",transpose_cuda=reversal", 270: ",transpose_cuda=cclock"}.get(rot, "")
    # FFmpeg 7.1 fallback (Colab driver 535/550): rotate ONLY the tiny pre-scaled cam box on CPU!
    cpu_rot = {90: "transpose=1", 180: "hflip,vflip", 270: "transpose=2"}.get(rot, "")
    return f",hwdownload,format=yuv420p,{cpu_rot},hwupload_cuda" if cpu_rot else ""


def _validate_crop(crop_cfg: Dict[str, Any], info: Dict[str, Any], label: str) -> None:
    if not crop_cfg or not crop_cfg.get("enabled"):
        return
    rot = int(crop_cfg.get("rotate_cw", 0) or 0) % 360
    vw, vh = (info["height"], info["width"]) if rot in (90, 270) else (info["width"], info["height"])
    x, y, w, h = int(crop_cfg.get("x", 0)), int(crop_cfg.get("y", 0)), int(crop_cfg.get("w", 0)), int(crop_cfg.get("h", 0))
    if w <= 0 or h <= 0 or x < 0 or y < 0 or (x + w) > vw or (y + h) > vh:
        raise ValueError(f"Invalid {label} crop ({x},{y},{w}x{h}) for video {vw}x{vh} (rotate_cw={rot})")


def _crop_expr(crop_cfg: Dict[str, Any]) -> str:
    if crop_cfg and crop_cfg.get("enabled") and crop_cfg.get("w", 0) > 0 and crop_cfg.get("h", 0) > 0:
        return f"crop={int(crop_cfg['w'])}:{int(crop_cfg['h'])}:{int(crop_cfg['x'])}:{int(crop_cfg['y'])},"
    return ""


def _raw_nvdec_crop_and_size(
    crop_cfg: Dict[str, Any],
    src_w: int,
    src_h: int,
    box_w: int,
    box_h: int,
    mode: str = "fit",  # "fit" (tablet decrease) or "fill" (cam increase+center crop)
) -> Tuple[str, int, int, int, int]:
    """Compute exact pre-rotation NVDEC `-crop TOPxBOTxLEFTxRIGHT` plus even scale dims & offsets."""
    rot = int(crop_cfg.get("rotate_cw", 0) or 0) % 360
    # Effective post-rotation dimensions before user crop
    rw, rh = (src_h, src_w) if rot in (90, 270) else (src_w, src_h)
    if crop_cfg and crop_cfg.get("enabled") and crop_cfg.get("w", 0) > 0 and crop_cfg.get("h", 0) > 0:
        x, y, w, h = int(crop_cfg["x"]), int(crop_cfg["y"]), int(crop_cfg["w"]), int(crop_cfg["h"])
    else:
        x, y, w, h = 0, 0, rw, rh

    # For "fill" (webcam), center-crop inside the post-rotation box to match target aspect ratio cleanly!
    if mode == "fill":
        target_ar = box_w / float(box_h)
        cur_ar = w / float(h)
        if cur_ar > target_ar:
            new_w = max(2, (int(round(h * target_ar)) // 2) * 2)
            x += (w - new_w) // 2
            w = new_w
        elif cur_ar < target_ar:
            new_h = max(2, (int(round(w / target_ar)) // 2) * 2)
            y += (h - new_h) // 2
            h = new_h

    # Ensure even post-rotation coords
    x = (x // 2) * 2
    y = (y // 2) * 2
    w = max(2, (w // 2) * 2)
    h = max(2, (h // 2) * 2)

    # Map post-rotation box (x, y, w, h) back to raw pre-rotation (top, bot, left, right)
    if rot == 90:
        # x_rot = src_h - y_src, y_rot = x_src
        raw_left = y
        raw_right = max(0, src_w - (y + h))
        raw_top = max(0, src_h - (x + w))
        raw_bot = x
    elif rot == 180:
        raw_left = max(0, src_w - (x + w))
        raw_right = x
        raw_top = max(0, src_h - (y + h))
        raw_bot = y
    elif rot == 270:
        raw_left = max(0, src_w - (y + h))
        raw_right = y
        raw_top = x
        raw_bot = max(0, src_h - (x + w))
    else:
        raw_left, raw_right = x, max(0, src_w - (x + w))
        raw_top, raw_bot = y, max(0, src_h - (y + h))

    # NVDEC crop string is TOPxBOTTOMxLEFTxRIGHT (mod-4 aligned for strict h264/hevc_cuvid safety)
    crop_str = f"{(raw_top//4)*4}x{(raw_bot//4)*4}x{(raw_left//4)*4}x{(raw_right//4)*4}"

    if mode == "fit":
        scale = min(box_w / float(w), box_h / float(h))
        fit_w = max(2, (int(round(w * scale)) // 2) * 2)
        fit_h = max(2, (int(round(h * scale)) // 2) * 2)
        off_x = (box_w - fit_w) // 2
        off_y = (box_h - fit_h) // 2
        return crop_str, fit_w, fit_h, off_x, off_y
    # For fill mode, scale_cuda happens BEFORE transpose_cuda when rot in (90, 270)!
    if rot in (90, 270):
        return crop_str, box_h, box_w, 0, 0
    return crop_str, box_w, box_h, 0, 0


def _detect_tablet_crop(tablet_path: str) -> Dict[str, Any]:
    info = get_video_stream_info(probe_media(tablet_path))
    dur = get_duration(probe_media(tablet_path))
    w, h = info["width"], info["height"]
    frames = []
    for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
        raw = subprocess.check_output([
            "ffmpeg", "-nostdin", "-ss", f"{dur * frac:.2f}", "-i", tablet_path,
            "-frames:v", "1", "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-",
        ], stderr=subprocess.DEVNULL)
        if len(raw) == w * h:
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(h, w))
    if not frames:
        return {"enabled": False, "x": 0, "y": 0, "w": w, "h": h}
    mx = np.max(np.stack(frames, axis=0), axis=0)
    rows = np.where(np.mean(mx, axis=1) > 16)[0]
    cols = np.where(np.mean(mx, axis=0) > 16)[0]
    if len(rows) == 0 or len(cols) == 0:
        return {"enabled": False, "x": 0, "y": 0, "w": w, "h": h}
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    cw, ch = max(2, ((x1 - x0) // 2) * 2), max(2, ((y1 - y0) // 2) * 2)
    return {"enabled": (cw < w or ch < h), "x": x0, "y": y0, "w": cw, "h": ch, "src_w": w, "src_h": h}


def _auto_detect_cam_face_crop(
    cam_path: str,
    cam_vinfo: Dict[str, Any],
    cam_dur: float,
    cam_box: Dict[str, int],
    existing_crop: Dict[str, Any],
    disable: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aspect-ratio-agnostic YuNet FaceDetectorYN auto-framing (zero Stage 6 cost!).
    Supports BOTH current landscape cam_box (AR >= 1.0) AND future vertical/portrait
    sidebar cam_box (AR < 1.0). Default-ON unless lock_manual_crop=True."""
    if existing_crop and existing_crop.get("lock_manual_crop"):
        return existing_crop, {"mode": "manual", "detections": 0, "edge_clipped": False}
    if disable or cam_dur <= 1.0 or not cam_vinfo.get("width") or not cam_vinfo.get("height"):
        return existing_crop, {"mode": "fallback_center", "detections": 0, "edge_clipped": False, "reason": "disabled_or_short"}

    model_candidates = [
        SCRIPT_DIR.parent / "assets" / "models" / "face_detection_yunet_2023mar.onnx",
        pathlib.Path("/content/teacher-lecture-studio/assets/models/face_detection_yunet_2023mar.onnx"),
    ]
    onnx_path = next((p for p in model_candidates if p.exists() and p.stat().st_size > 100_000), None)
    if onnx_path is None:
        return existing_crop, {"mode": "fallback_center", "detections": 0, "edge_clipped": False, "reason": "yunet_missing"}

    try:
        import cv2  # type: ignore
        if not hasattr(cv2, "FaceDetectorYN"):
            return existing_crop, {"mode": "fallback_center", "detections": 0, "edge_clipped": False, "reason": "cv2_no_yunet"}
    except Exception:
        return existing_crop, {"mode": "fallback_center", "detections": 0, "edge_clipped": False, "reason": "cv2_missing"}

    rot = int((existing_crop or {}).get("rotate_cw", 0) or 0) % 360
    src_w, src_h = int(cam_vinfo["width"]), int(cam_vinfo["height"])
    rw, rh = (src_h, src_w) if rot in (90, 270) else (src_w, src_h)
    dw = 640
    dh = max(2, (int(round(rh * (dw / float(rw)))) // 2) * 2)
    scale_x = rw / float(dw)
    scale_y = rh / float(dh)
    rot_f = _rotate_expr({"rotate_cw": rot})
    in_fmt = ["-f", "concat", "-safe", "0"] if str(cam_path).lower().endswith(".txt") else []

    try:
        det = cv2.FaceDetectorYN.create(str(onnx_path), "", (dw, dh), 0.70, 0.3, 5)
    except Exception as exc:
        return existing_crop, {"mode": "fallback_center", "detections": 0, "edge_clipped": False, "reason": f"yunet_init:{str(exc)[:80]}"}

    boxes: List[Tuple[float, float, float, float]] = []
    n_samples = 14
    for i in range(n_samples):
        frac = 0.05 + (0.90 * i / max(1, n_samples - 1))
        t_s = cam_dur * frac
        try:
            raw = subprocess.check_output(
                [
                    "ffmpeg", "-nostdin", *in_fmt, "-ss", f"{t_s:.2f}", "-i", str(cam_path),
                    "-frames:v", "1", "-vf", f"{rot_f}scale={dw}:{dh}",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
                ],
                stderr=subprocess.DEVNULL, timeout=15,
            )
            if len(raw) != dw * dh * 3:
                continue
            img = np.frombuffer(raw, dtype=np.uint8).reshape(dh, dw, 3)
            _, faces = det.detect(img)
            if faces is None or len(faces) == 0:
                continue
            best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
            bx, by, bw, bh = float(best[0]) * scale_x, float(best[1]) * scale_y, float(best[2]) * scale_x, float(best[3]) * scale_y
            if bw > 20 and bh > 20:
                boxes.append((bx, by, bx + bw, by + bh))
        except Exception:
            continue

    if len(boxes) < 3:
        return existing_crop, {
            "mode": "fallback_center", "detections": len(boxes), "samples": n_samples,
            "edge_clipped": False, "reason": "insufficient_detections",
        }

    arr = np.array(boxes, dtype=np.float32)
    x0_p10 = float(np.percentile(arr[:, 0], 10))
    y0_p10 = float(np.percentile(arr[:, 1], 10))
    x1_p90 = float(np.percentile(arr[:, 2], 90))
    y1_p90 = float(np.percentile(arr[:, 3], 90))
    fh = float(np.median(arr[:, 3] - arr[:, 1]))
    cx = 0.5 * (x0_p10 + x1_p90)

    edge_clipped = bool((y1_p90 + 0.20 * fh > rh) or (y0_p10 - 0.35 * fh < 0))
    target_ar = float(cam_box["w"]) / float(max(1, cam_box["h"]))

    if target_ar >= 1.0:
        # Current landscape / 4:3-ish cam box (hijab/headroom + neck/upper shoulders, max 1.8x zoom)
        top = y0_p10 - 0.55 * fh
        bot = y1_p90 + 0.65 * fh
        crop_h = max(int(round(0.55 * rh)), int(round(bot - top)))
        crop_h = min(rh, crop_h)
        crop_w = int(round(crop_h * target_ar))
        clamped_w = False
        if crop_w > rw:
            clamped_w = True
            crop_w = rw
            crop_h = min(rh, int(round(crop_w / target_ar)))
        # Top-anchor when portrait source is clamped to landscape height so hijab crown is never clipped!
        cy = (top + 0.5 * crop_h) if clamped_w else (0.5 * (top + bot))
    else:
        # Future portrait / vertical sidebar cam box (head-to-torso framing, generous lower body margin)
        top = y0_p10 - 0.65 * fh
        bot = y1_p90 + 1.80 * fh
        crop_h = min(rh, max(int(round(0.75 * rh)), int(round(bot - top))))
        crop_w = min(rw, int(round(crop_h * target_ar)))
        crop_h = min(rh, int(round(crop_w / target_ar)))
        cy = top + 0.5 * crop_h

    crop_w = max(4, (crop_w // 4) * 4)
    crop_h = max(4, (crop_h // 4) * 4)
    x = int(round(cx - 0.5 * crop_w))
    y = int(round(cy - 0.5 * crop_h))
    x = max(0, min(rw - crop_w, x))
    y = max(0, min(rh - crop_h, y))
    x = (x // 4) * 4
    y = (y // 4) * 4

    new_crop = {"enabled": True, "rotate_cw": rot, "x": x, "y": y, "w": crop_w, "h": crop_h, "auto_face_crop": True}
    meta = {
        "mode": "auto_face",
        "target_ar": round(target_ar, 3),
        "detections": len(boxes),
        "samples": n_samples,
        "edge_clipped": edge_clipped,
        "crop": {"x": x, "y": y, "w": crop_w, "h": crop_h},
        "src_post_rot": {"w": rw, "h": rh},
    }
    return new_crop, meta


def _concat_cam_parts(cam_paths: List[str], work_dir: pathlib.Path, force_copy: bool = False) -> Tuple[str, str]:
    if len(cam_paths) == 1:
        return cam_paths[0], "single"
    list_file = work_dir / "cam_parts_concat.txt"
    lines: List[str] = []
    for p in cam_paths:
        pp = pathlib.Path(p).resolve()
        if not pp.exists():
            raise FileNotFoundError(f"Camera part missing: {pp}")
        esc = pp.as_posix().replace("'", "'\\''")
        lines.append(f"file '{esc}'")
        pr = probe_media(pp)
        dur = 0.0
        for st in pr.get("streams", []):
            if st.get("codec_type") == "video" and st.get("duration"):
                dur = float(st["duration"])
                break
        if dur <= 0.0:
            dur = get_duration(pr)
        if dur > 0.0:
            lines.append(f"duration {dur:.6f}")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not force_copy:
        print(f"[0/7] Virtual concat ({len(cam_paths)} camera parts -> {list_file.name}, 0 bytes copied)...")
        return str(list_file), "virtual_txt"
    merged = work_dir / "cam_merged.mov"
    print(f"[0/7] Losslessly stitching {len(cam_paths)} camera parts -> {merged.name} (--force-copy-cam-concat)...")
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(merged)])
    return str(merged), "copy_merged_mov"


def _make_static_video_only(
    png_path: pathlib.Path,
    out_mp4: pathlib.Path,
    duration_sec: float,
    codec_args: List[str],
    fps: int,
    out_pix_fmt: str,
    fade_in: float = 0.35,
    fade_out: float = 0.45,
) -> None:
    vf = (
        f"scale={CANVAS_W}:{CANVAS_H},format=yuv420p,"
        f"fade=t=in:st=0:d={fade_in},"
        f"fade=t=out:st={max(0.1, duration_sec - fade_out):.3f}:d={fade_out},"
        f"format={out_pix_fmt}"
    )
    run_cmd([
        "ffmpeg", "-y",
        "-loop", "1", "-framerate", str(fps), "-t", f"{duration_sec:.3f}", "-i", str(png_path),
        "-vf", vf, *codec_args, "-an", str(out_mp4),
    ])


def _render_intro_video_fullscreen(
    intro_path: str,
    lower_third_png: Optional[pathlib.Path],
    out_v_mp4: pathlib.Path,
    out_pcm_wav: pathlib.Path,
    codec_args: List[str],
    fps: int,
    out_pix_fmt: str,
    rotate_cw: int,
    skip_denoise: bool,
    force_denoise: bool,
    reverb_rescue: bool,
    work_dir: pathlib.Path,
) -> Tuple[float, Optional[Dict[str, Any]]]:
    """Polished Full-Screen Intro:
      - 1.10x center-crop (removes stray chair/bright doorway edges!) + mild studio grade
      - Sleek Thmanyah Lower-Third Nameplate at 00:02-00:08
      - SNR-gated audio mastering (-14 LUFS / -3.0 dBTP)."""
    p_info = probe_media(intro_path)
    dur = get_duration(p_info)
    i_dir = work_dir / "_intro"
    i_dir.mkdir(parents=True, exist_ok=True)
    rot_f = _rotate_expr({"rotate_cw": rotate_cw})
    base_vf = (
        f"{rot_f}fps={fps},"
        f"crop=trunc(iw/1.10/2)*2:trunc(ih/1.10/2)*2:trunc((iw-iw/1.10)/2):trunc((ih-ih/1.10)/2),"
        f"scale={CANVAS_W}:{CANVAS_H}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={CANVAS_W}:{CANVAS_H},"
        f"eq=contrast=1.05:saturation=1.06:gamma=0.98,"
        f"fade=t=in:st=0:d=0.35,"
        f"fade=t=out:st={max(0.1, dur - 0.35):.3f}:d=0.35"
    )

    def _encode_intro_v() -> None:
        if lower_third_png and lower_third_png.exists() and dur > 4.0:
            fc = (
                f"[0:v]{base_vf},format=yuv420p[iv];"
                f"[1:v]format=yuva420p,fade=t=in:st=2.0:d=0.35:alpha=1,fade=t=out:st=7.65:d=0.35:alpha=1[lt];"
                f"[iv][lt]overlay=0:0:enable='between(t,2,8)':format=yuv420,"
                f"scale={CANVAS_W}:{CANVAS_H}:in_range=full:out_range=tv,"
                f"setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format={out_pix_fmt}[vout]"
            )
            run_cmd([
                "ffmpeg", "-y", "-hwaccel", "cuda", "-i", intro_path,
                "-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", "-i", str(lower_third_png),
                "-filter_complex", fc, "-map", "[vout]", *codec_args, "-an", str(out_v_mp4),
            ], check=False)
            if (not out_v_mp4.exists()) or out_v_mp4.stat().st_size < 1000:
                run_cmd([
                    "ffmpeg", "-y", "-i", intro_path,
                    "-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", "-i", str(lower_third_png),
                    "-filter_complex", fc, "-map", "[vout]", *codec_args, "-an", str(out_v_mp4),
                ])
        else:
            tv_vf = (
                f"{base_vf},scale={CANVAS_W}:{CANVAS_H}:in_range=full:out_range=tv,"
                f"setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format={out_pix_fmt}"
            )
            res = run_cmd(["ffmpeg", "-y", "-hwaccel", "cuda", "-i", intro_path, "-vf", tv_vf, *codec_args, "-an", str(out_v_mp4)], check=False)
            if res.returncode != 0:
                run_cmd(["ffmpeg", "-y", "-i", intro_path, "-vf", tv_vf, *codec_args, "-an", str(out_v_mp4)])

    intro_loud_box: Dict[str, Any] = {}

    def _master_intro_a() -> None:
        if has_audio_stream(p_info):
            s_w = i_dir / "intro_snr_16k.wav"
            extract_mono_wav(intro_path, s_w, sr=16000, max_sec=min(60.0, dur))
            i_snr = estimate_snr_db(s_w)
            _, i_m, _, i_info = fused_align_and_broadcast(
                intro_path, i_dir / "intro_dyn.wav",
                {"drift_corrected": False, "offset_start_sec": 0.0}, "intro", dur, i_snr, i_dir,
                skip_denoise=skip_denoise, force_denoise=force_denoise, reverb_rescue=reverb_rescue,
                tp=-3.0,
            )
            gain_db = float(i_info.get("linear_gain_db", 0.0)) if i_info.get("linear_mode") else 0.0
            splice_pcm_edl(i_m, [{"start": 0.0, "end": dur, "mode": "normal", "speed": 1.0}], out_pcm_wav, fade_ms=10.0, gain_db=gain_db)
            intro_loud_box["loud"] = measure_loudness(out_pcm_wav, target_lufs=-14.0, tp=-3.0, lra=7.0)
        else:
            sf.write(str(out_pcm_wav), np.zeros(int(round(dur * 48000)), dtype=np.float32), 48000, subtype="PCM_16")

    with ThreadPoolExecutor(max_workers=2) as ex:
        fv = ex.submit(_encode_intro_v)
        fa = ex.submit(_master_intro_a)
        fv.result()
        fa.result()

    return dur, intro_loud_box.get("loud")


def _prepend_wav_with_crossfade(head_wav: pathlib.Path, body_wav: pathlib.Path, out_wav: pathlib.Path, fade_ms: float = 15.0) -> float:
    sr = 48000
    fade_n = max(1, int(sr * (fade_ms / 1000.0)))
    h, _ = sf.read(str(head_wav), dtype="float32")
    if h.ndim > 1:
        h = h.mean(axis=1)
    written = 0
    with sf.SoundFile(str(out_wav), "w", samplerate=sr, channels=1, subtype="PCM_16") as dst:
        if len(h) > fade_n:
            dst.write(h[:-fade_n])
            written += len(h) - fade_n
            tail = h[-fade_n:].copy()
        else:
            tail = h.copy()
        with sf.SoundFile(str(body_wav), "r") as bsrc:
            first = True
            while True:
                blk = bsrc.read(sr * 10, dtype="float32")
                if len(blk) == 0:
                    if first and len(tail) > 0:
                        dst.write(tail)
                        written += len(tail)
                    break
                if blk.ndim > 1:
                    blk = blk.mean(axis=1)
                if first:
                    first = False
                    ov = min(len(tail), len(blk))
                    if ov > 0:
                        w = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, ov, dtype=np.float32))
                        blk[:ov] = tail[-ov:] * (1.0 - w) + blk[:ov] * w
                        if len(tail) > ov:
                            dst.write(tail[:-ov])
                            written += len(tail) - ov
                dst.write(blk)
                written += len(blk)
    return written / float(sr)


def _render_segment_cuda_v4(
    seg: Dict[str, Any],
    seg_idx: int,
    out_mp4: pathlib.Path,
    tablet_path: str,
    cam_path: str,
    tab_vinfo: Dict[str, Any],
    cam_vinfo: Optional[Dict[str, Any]],
    tab_dec: Optional[str],
    cam_dec: Optional[str],
    tablet_only: bool,
    tab_crop_cfg: Dict[str, Any],
    cam_crop_cfg: Dict[str, Any],
    assets: Dict[str, Any],
    fps: int,
    offset_sec: float,
    drift_ratio: float,
    out_t_start: float,
    total_video_dur: float,
    codec_args: List[str],
    work_dir: pathlib.Path,
    has_transpose_cuda: bool = True,
    pdf_warm: bool = False,
    low_vcpu: bool = False,
    defer_chrome_bar: bool = False,
) -> Tuple[bool, Optional[str], bool]:
    """V4.3 Zero-Flash CUDA + Idea A Opaque Static Plate compositor:
      - NVDEC cuvid -crop + 1-pass scale_cuda(format=nv12) (fixes n8.1 semiplanar8->bgr0 crash!)
      - hwdownload compact streams ONLY + TV-range conversion on Canon yuvj420p/pc cam
      - Idea A: static opaque RGB plate (loop=-1:size=1 decoded ONCE!) + opaque tablet overlay
        + tiny cam corner-ring RGBA sprite (22.4x fewer alpha-blended px than 1920x1080!)
      - Unified TV-range BT.709 headers matching intro_v.mp4 -> h264_nvenc p2 -bf 2!
    Returns (ok, first_stderr_line_or_None, used_idea_a)."""
    if not tab_dec or ((not tablet_only) and (not cam_dec)):
        return False, "missing_cuvid_decoder", False
    spd = float(seg.get("speed", 1.0))
    tab_s = float(seg["start"])
    tab_e = float(seg["end"])
    seg_dur = max(0.04, tab_e - tab_s)
    seg_out_dur = seg_dur / max(0.1, spd)
    tab_pts = f"(PTS-STARTPTS)/{spd:.4f}" if spd > 1.01 else "PTS-STARTPTS"
    cam_raw_start = (tab_s - offset_sec) / drift_ratio
    if (not tablet_only) and cam_raw_start < -0.005:
        return False, "cam_pre_start_pad_needed", False

    cam_box = assets["cam_box"]
    tab_box = assets["tab_box"]
    prog_rail = assets["progress_rail"]
    tab_bg_hex = "0x" + assets["tab_bg"].lstrip("#")[:6]
    ch_idx = min(int(seg.get("chapter_idx", 0)), len(assets["frames"]) - 1)
    frame_png = assets["frames"][ch_idx]

    tab_crop_str, tab_fw, tab_fh, tab_ox, tab_oy = _raw_nvdec_crop_and_size(
        tab_crop_cfg, tab_vinfo["width"], tab_vinfo["height"], tab_box["w"], tab_box["h"], mode="fit"
    )
    tab_px = ((tab_box["x"] + tab_ox) // 2) * 2
    tab_py = ((tab_box["y"] + tab_oy) // 2) * 2

    frames_op = assets.get("frames_opaque") or []
    cam_rings = assets.get("cam_rings") or []
    tab_r = int(tab_box.get("r", 18))
    use_idea_a = (
        (ch_idx < len(frames_op))
        and (tab_oy >= tab_r or tab_ox >= tab_r)
        and (tablet_only or (ch_idx < len(cam_rings) and cam_rings[ch_idx] is not None))
    )

    p_x, p_y, p_w, p_h = int(prog_rail["x"]), int(prog_rail["y"]), max(8, int(prog_rail["w"])), int(prog_rail["h"])
    p_col = "0x" + str(prog_rail.get("color", "#70D8C5")).lstrip("#")[:6]
    prog_expr = f"max(4,min({p_w},{p_w}*(t+{out_t_start:.3f})/{max(1.0, total_video_dur):.3f}))"

    cmd: List[str] = ["ffmpeg", "-y"]
    if low_vcpu:
        cmd.extend(["-filter_threads", "1"])
    cmd.extend([
        "-init_hw_device", "cuda=gpu:0", "-filter_hw_device", "gpu",
        "-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
        "-c:v", tab_dec, "-crop", tab_crop_str,
        "-ss", f"{tab_s:.3f}", "-t", f"{seg_dur + 0.5:.3f}", "-i", tablet_path,
    ])
    next_idx = 1
    if use_idea_a:
        warm_tint = ",drawbox=x=0:y=0:w=iw:h=ih:color=0xEBDCAF@0.07:t=fill" if pdf_warm else ""
        fc: List[str] = [
            f"[0:v]scale_cuda={tab_fw}:{tab_fh}:format=nv12,"
            f"hwdownload,format=nv12,format=yuv420p,setpts={tab_pts},fps={fps}{warm_tint}[tab]",
        ]
    else:
        fc = [
            f"[0:v]scale_cuda={tab_fw}:{tab_fh}:format=nv12,"
            f"hwdownload,format=nv12,format=yuv420p,"
            f"setpts={tab_pts},fps={fps},pad={CANVAS_W}:{CANVAS_H}:{tab_px}:{tab_py}:color={tab_bg_hex}[s0]",
        ]
    if not tablet_only and cam_vinfo is not None:
        cam_crop_str, cam_sw, cam_sh, _, _ = _raw_nvdec_crop_and_size(
            cam_crop_cfg, cam_vinfo["width"], cam_vinfo["height"], cam_box["w"], cam_box["h"], mode="fill"
        )
        cam_dur = max(0.2, ((tab_e - offset_sec) / drift_ratio) - cam_raw_start + 0.6)
        cam_in_fmt = ["-f", "concat", "-safe", "0"] if str(cam_path).lower().endswith(".txt") else []
        cmd.extend([
            "-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
            "-c:v", cam_dec, "-crop", cam_crop_str,
            *cam_in_fmt, "-ss", f"{cam_raw_start:.3f}", "-t", f"{cam_dur:.3f}", "-i", cam_path,
        ])
        rot_int = int(cam_crop_cfg.get("rotate_cw", 0) or 0) % 360
        cpu_rot = {90: ",transpose=1", 180: ",hflip,vflip", 270: ",transpose=2"}.get(rot_int, "")
        cam_is_full = (cam_vinfo.get("color_range") == "pc") or (cam_vinfo.get("pix_fmt") == "yuvj420p")
        range_fix = ",scale=in_range=full:out_range=tv" if cam_is_full else ""
        cam_pts_ratio = drift_ratio / max(0.1, spd) if spd > 1.01 else drift_ratio
        drift_pts = f"setpts=(PTS-STARTPTS)*{cam_pts_ratio:.7f}" if abs(cam_pts_ratio - 1.0) > 1e-6 else "setpts=PTS-STARTPTS"
        cam_spd_eq = ",eq=brightness=-0.06:saturation=0.75" if spd > 1.01 else ""
        fc.append(
            f"[{next_idx}:v]{drift_pts},scale_cuda={cam_sw}:{cam_sh}:format=nv12,"
            f"hwdownload,format=nv12,format=yuv420p{range_fix},"
            f"fps={fps}{cpu_rot}{cam_spd_eq}[cam]"
        )
        next_idx += 1

    if use_idea_a:
        bg_idx = next_idx
        cmd.extend(["-i", str(frames_op[ch_idx])])
        next_idx += 1
        fc.append(f"[{bg_idx}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,loop=loop=-1:size=1:start=0,setpts=N/{fps}/TB[bg]")
        fc.append(f"[bg][tab]overlay={tab_px}:{tab_py}:format=yuv420:shortest=1[s0]")
        if not tablet_only:
            ring_idx = next_idx
            cmd.extend(["-i", str(cam_rings[ch_idx])])
            next_idx += 1
            fc.append(f"[s0][cam]overlay={cam_box['x']}:{cam_box['y']}:format=yuv420:eof_action=repeat[s1]")
            fc.append(f"[{ring_idx}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p,loop=loop=-1:size=1:start=0,setpts=N/{fps}/TB[cring]")
            fc.append(f"[s1][cring]overlay={cam_box['x']}:{cam_box['y']}:format=yuv420:shortest=1[s2]")
        else:
            fc.append("[s0]null[s2]")
    else:
        ov_idx = next_idx
        cmd.extend(["-i", str(frame_png)])
        if not tablet_only:
            fc.append(f"[s0][cam]overlay={cam_box['x']}:{cam_box['y']}:format=yuv420:eof_action=repeat[s1]")
            cur_v = "s1"
        else:
            cur_v = "s0"
        fc.append(f"[{ov_idx}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p,loop=loop=-1:size=1:start=0,setpts=N/{fps}/TB[ov]")
        fc.append(f"[{cur_v}][ov]overlay=0:0:format=yuv420:shortest=1[s2]")

    if defer_chrome_bar:
        fc.append(
            f"[s2]setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p[vout]"
        )
    else:
        fc.append(
            f"[s2]drawbox=x={p_x}:y={p_y}:w='{prog_expr}':h={p_h}:color={p_col}@1.0:t=fill,"
            f"setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p[vout]"
        )

    script_file = work_dir / f"fc_cuda_{seg_idx:03d}.txt"
    script_file.write_text(";\n".join(fc), encoding="utf-8")
    cmd.extend(["-/filter_complex", str(script_file), "-map", "[vout]", "-t", f"{seg_out_dur:.3f}", *codec_args, "-an", str(out_mp4)])
    try:
        res = run_cmd(cmd, check=False, timeout=max(120.0, seg_out_dur * 6.0))
    except subprocess.TimeoutExpired:
        return False, "cuda_timeout", use_idea_a
    ok = (res.returncode == 0) and out_mp4.exists() and out_mp4.stat().st_size > 1024
    return ok, (None if ok else _first_err_line(res.stderr, res.returncode)), use_idea_a


def _render_segment_cpu_fallback(
    seg: Dict[str, Any],
    seg_idx: int,
    out_mp4: pathlib.Path,
    tablet_path: str,
    cam_path: str,
    tablet_only: bool,
    pdf_warm: bool,
    tab_crop_cfg: Dict[str, Any],
    cam_crop_cfg: Dict[str, Any],
    assets: Dict[str, Any],
    fps: int,
    offset_sec: float,
    drift_ratio: float,
    out_t_start: float,
    total_video_dur: float,
    codec_args: List[str],
    out_pix_fmt: str,
    work_dir: pathlib.Path,
    defer_chrome_bar: bool = False,
) -> float:
    cam_box = assets["cam_box"]
    tab_box = assets["tab_box"]
    prog_rail = assets["progress_rail"]
    tab_bg_hex = "0x" + assets["tab_bg"].lstrip("#")[:6]
    frame_png = assets["frames"][min(int(seg.get("chapter_idx", 0)), len(assets["frames"]) - 1)]

    tab_s, tab_e = float(seg["start"]), float(seg["end"])
    spd = float(seg.get("speed", 1.0))
    seg_raw_dur = max(0.04, tab_e - tab_s)
    seg_out_dur = seg_raw_dur / spd
    cam_raw_start = (tab_s - offset_sec) / drift_ratio
    tab_crop = _rotate_expr(tab_crop_cfg) + _crop_expr(tab_crop_cfg)
    cam_crop = _rotate_expr(cam_crop_cfg) + _crop_expr(cam_crop_cfg)
    warm_fx = "lutyuv=y='clip(val*0.96,16,243)':u='clip(val-4,16,240)':v='clip(val+2,16,240)'," if pdf_warm else ""
    pts_expr = f"(PTS-STARTPTS)/{spd:.4f}" if spd > 1.01 else "PTS-STARTPTS"

    p_x, p_y, p_w, p_h = int(prog_rail["x"]), int(prog_rail["y"]), int(prog_rail["w"]), int(prog_rail["h"])
    p_col = "0x" + str(prog_rail.get("color", "#70D8C5")).lstrip("#")[:6]
    prog_expr = f"max(4,min({p_w},{p_w}*(t+{out_t_start:.3f})/{max(1.0, total_video_dur):.3f}))"

    cmd = ["ffmpeg", "-y", "-filter_threads", "2", "-ss", f"{tab_s:.3f}", "-t", f"{seg_raw_dur + 0.5:.3f}", "-i", tablet_path]
    next_idx = 1
    fc = [
        f"[0:v]setpts=PTS-STARTPTS,fps={fps},{tab_crop}"
        f"scale={tab_box['w']}:{tab_box['h']}:force_original_aspect_ratio=decrease:flags=bicubic,{warm_fx}"
        f"pad={CANVAS_W}:{CANVAS_H}:{tab_box['x']}+({tab_box['w']}-iw)/2:{tab_box['y']}+({tab_box['h']}-ih)/2:color={tab_bg_hex},"
        f"trim=start=0:end={seg_raw_dur:.4f},setpts={pts_expr},format=yuv420p[base]"
    ]
    if not tablet_only:
        cam_seek = max(0.0, cam_raw_start)
        cam_dur = max(0.2, ((tab_e - offset_sec) / drift_ratio) - cam_seek + 0.6)
        cam_in_fmt = ["-f", "concat", "-safe", "0"] if str(cam_path).lower().endswith(".txt") else []
        cmd.extend([*cam_in_fmt, "-ss", f"{cam_seek:.3f}", "-t", f"{cam_dur:.3f}", "-i", cam_path])
        cam_pad = f"tpad=start_duration={abs(cam_raw_start):.4f}:start_mode=clone," if cam_raw_start < -0.005 else ""
        drift_pts = f"setpts=(PTS-STARTPTS)*{drift_ratio:.7f}," if abs(drift_ratio - 1.0) > 1e-6 else "setpts=PTS-STARTPTS,"
        if spd > 1.01:
            cam_tail = (
                f"setpts=(PTS-STARTPTS)/{spd:.4f},"
                f"trim=start=0:end={seg_out_dur:.4f},setpts=PTS-STARTPTS,"
                f"eq=brightness=-0.06:saturation=0.75,format=yuv420p[cam]"
            )
        else:
            cam_tail = f"trim=start=0:end={seg_out_dur:.4f},setpts=PTS-STARTPTS,format=yuv420p[cam]"
        fc.append(
            f"[{next_idx}:v]{cam_pad}{drift_pts}fps={fps},{cam_crop}"
            f"scale={cam_box['w']}:{cam_box['h']}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={cam_box['w']}:{cam_box['h']},{cam_tail}"
        )
        fc.append(f"[base][cam]overlay={cam_box['x']}:{cam_box['y']}:format=yuv420:eof_action=repeat[s1]")
        cur_v = "s1"
        next_idx += 1
    else:
        cur_v = "base"

    cmd.extend(["-i", str(frame_png)])
    fc.append(f"[{next_idx}:v]format=yuva420p[ov]")
    fc.append(f"[{cur_v}][ov]overlay=0:0:format=yuv420:eof_action=repeat[s2]")
    if defer_chrome_bar:
        fc.append(f"[s2]format={out_pix_fmt}[vout]")
    else:
        fc.append(f"[s2]drawbox=x={p_x}:y={p_y}:w='{prog_expr}':h={p_h}:color={p_col}@1.0:t=fill,format={out_pix_fmt}[vout]")
    sf_path = work_dir / f"fc_cpu_{seg_idx:03d}.txt"
    sf_path.write_text(";\n".join(fc), encoding="utf-8")
    cmd.extend(["-/filter_complex", str(sf_path), "-map", "[vout]", "-t", f"{seg_out_dur:.3f}", *codec_args, "-an", str(out_mp4)])
    run_cmd(cmd, check=True, timeout=max(180.0, seg_out_dur * 8.0))
    return seg_out_dur


def main() -> None:
    ap = argparse.ArgumentParser(description="Teacher Lecture Studio V4 — Pure Zero-Copy CUDA Speed Engine")
    ap.add_argument("--config", default="")
    ap.add_argument("--tablet", default="")
    ap.add_argument("--cam", nargs="*", default=[])
    ap.add_argument("--mic", default="")
    ap.add_argument("--intro-video", default="")
    ap.add_argument("--intro-rotate-cw", type=int, default=0, help="Rotate intro video CW (default 0 deg!)")
    ap.add_argument("--tablet-only", action="store_true")
    ap.add_argument("--lesson-title", default="الدرس")
    ap.add_argument("--lesson-meta", default="")
    ap.add_argument("--chapters", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--profile", default="", choices=["", "fast-h264-gpu", "fast-h264-qsv", "upload-gpu", "upload-qsv", "compat-cpu", "tiny-archive"])
    ap.add_argument("--fps", type=int, default=0)
    ap.add_argument("--pdf-warm", action="store_true")
    ap.add_argument("--no-silence-trim", action="store_true")
    ap.add_argument("--no-motion-aware", action="store_true")
    ap.add_argument("--drawing-speed", type=float, default=2.0)
    ap.add_argument("--no-intro", action="store_true")
    ap.add_argument("--no-outro", action="store_true")
    ap.add_argument("--reverb-rescue", action="store_true")
    ap.add_argument("--skip-denoise", action="store_true")
    ap.add_argument("--force-denoise", action="store_true", help="Force DeepFilterNet 3 even on clean SNR>=38dB mics")
    ap.add_argument("--preview", type=float, default=0.0)
    ap.add_argument("--detect-crop", action="store_true")
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--gemini-analyze", action="store_true")
    ap.add_argument("--scan-folder", default="")
    ap.add_argument("--auto-batch", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--temp-dir", default="")
    ap.add_argument("--keep-temp", action="store_true")
    ap.add_argument("--force-copy-cam-concat", action="store_true", help="Copy split Canon .MOVs into cam_merged.mov instead of virtual concat")
    ap.add_argument("--no-auto-face-crop", action="store_true", help="Disable YuNet face-aware camera auto-framing")
    ap.add_argument("--defer-chrome-bar", action="store_true", help="Leave checklist/progress rail empty so smart_editorial_cut paints one continuous post-cut bar on merged lectures")
    ap.add_argument("--ccu-rate", type=float, default=float(os.environ.get("COLAB_CCU_RATE_PER_HR", "0") or 0.0), help="Colab CU/hr rate snapshot for QA history")
    args = ap.parse_args()

    if args.scan_folder or args.auto_batch:
        from folder_batch import run_auto_batch, scan_teacher_folder
        target_dir = pathlib.Path(args.auto_batch or args.scan_folder)
        if args.scan_folder and not args.auto_batch:
            print(json.dumps(scan_teacher_folder(target_dir, out_json=target_dir / "batch_manifest.json"), ensure_ascii=False, indent=2))
            return
        if not args.config or not args.out_dir:
            ap.error("--auto-batch requires --config and --out-dir")
        run_auto_batch(
            target_dir, pathlib.Path(args.config), pathlib.Path(args.out_dir),
            profile=args.profile, transcribe=args.transcribe, gemini_analyze=args.gemini_analyze,
            pdf_warm=args.pdf_warm, skip_denoise=args.skip_denoise, reverb_rescue=args.reverb_rescue,
        )
        return

    if args.detect_crop:
        if not args.tablet:
            ap.error("--tablet is required with --detect-crop")
        print(json.dumps(_detect_tablet_crop(args.tablet), indent=2))
        return

    if not args.config or not args.tablet or not args.out:
        ap.error("--config, --tablet, and --out are required.")

    t0 = time.time()
    timings: Dict[str, float] = {}
    for bin_name in ("ffmpeg", "ffprobe"):
        if not shutil.which(bin_name):
            raise RuntimeError(f"Required binary missing from PATH: {bin_name}")
    chrome_bin = resolve_chrome()
    if not chrome_bin or not pathlib.Path(chrome_bin).exists():
        raise FileNotFoundError(f"Chrome/Chromium missing (set CHROME_BIN). Last tried: {chrome_bin or CHROME_DEFAULT}")
    if not pathlib.Path(args.tablet).exists():
        raise FileNotFoundError(f"Tablet video missing: {args.tablet}")

    cfg_path = pathlib.Path(args.config)
    cfg = _resolve_config_paths(json.loads(cfg_path.read_text(encoding="utf-8-sig")), cfg_path)
    defs = cfg.get("defaults", {})
    req_profile = args.profile or defs.get("profile", "fast-h264-gpu")
    fps = args.fps or int(defs.get("fps", 25))
    gop = int(defs.get("gop", 250))
    audio_br_raw = defs.get("audio_bitrate", "192k")
    audio_br = f"{max(192, _parse_audio_br_kbps(audio_br_raw))}k"
    pdf_warm = bool(args.pdf_warm or defs.get("pdf_warm", False))
    do_trim = (not args.no_silence_trim) and bool(defs.get("silence_trim", True))
    do_motion = do_trim and (not args.no_motion_aware)
    use_intro_video = bool(args.intro_video and pathlib.Path(args.intro_video).exists() and (not args.no_intro))
    intro_sec = 0.0 if args.no_intro else float(defs.get("intro_sec", 3.0))
    outro_sec = 0.0 if args.no_outro else float(defs.get("outro_sec", 4.0))
    tablet_only = args.tablet_only or (len(args.cam) == 0)

    manual_chapters: Optional[List[Dict[str, Any]]] = None
    if args.chapters and pathlib.Path(args.chapters).exists():
        manual_chapters = json.loads(pathlib.Path(args.chapters).read_text(encoding="utf-8-sig"))

    out_mp4 = pathlib.Path(args.out).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    stem = out_mp4.stem
    work = pathlib.Path(args.temp_dir).resolve() if args.temp_dir else (out_mp4.parent / f".teacher_studio_tmp_{stem}")
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)

    try:
        ts = time.time()
        hw = detect_hw_profile()
        cam_path = ""
        concat_mode = "none"
        cam_probe = None
        cam_vinfo = None
        cam_dur_full = 0.0
        cam_crop_cfg: Dict[str, Any] = dict(cfg.get("cam_crop", {}))
        cam_framing_meta: Dict[str, Any] = {"mode": "tablet_only", "detections": 0, "edge_clipped": False}
        if not tablet_only:
            cam_path, concat_mode = _concat_cam_parts(args.cam, work, force_copy=args.force_copy_cam_concat)
            if str(cam_path).lower().endswith(".txt"):
                cam_probe = probe_media(args.cam[0])
                cam_vinfo = get_video_stream_info(cam_probe)
                cam_dur_full = sum(get_duration(probe_media(p)) for p in args.cam)
            else:
                cam_probe = probe_media(cam_path)
                cam_vinfo = get_video_stream_info(cam_probe)
                cam_dur_full = get_duration(cam_probe)
            _validate_crop(cam_crop_cfg, cam_vinfo, "cam")
            cam_box_cfg, _, _, _, _ = get_layout_boxes(cfg, pdf_warm=pdf_warm)
            cam_crop_cfg, cam_framing_meta = _auto_detect_cam_face_crop(
                cam_path, cam_vinfo, cam_dur_full, cam_box_cfg, cam_crop_cfg, disable=args.no_auto_face_crop,
            )
            if cam_framing_meta.get("edge_clipped"):
                print("      [WARN] Teacher face touches raw camera frame edge (cam_edge_clipped=True) — ask teacher to adjust camera angle next shoot!")
            print(f"      [FACE] cam_framing={cam_framing_meta.get('mode')} detections={cam_framing_meta.get('detections')} clipped={cam_framing_meta.get('edge_clipped')}")

        tab_probe = probe_media(args.tablet)
        tab_vinfo = get_video_stream_info(tab_probe)
        raw_tab_dur = get_duration(tab_probe)
        if args.preview > 0:
            raw_tab_dur = min(raw_tab_dur, args.preview)
        _validate_crop(cfg.get("tablet_crop", {}), tab_vinfo, "tablet")

        used_profile, cpu_codec_args, cuda_codec_args = _select_working_profile(
            req_profile, fps, gop, h264_bf=hw["h264_bf"], hevc_bf=hw["hevc_bf"]
        )
        use_cuda_pipe = used_profile in ("fast-h264-gpu", "upload-gpu")
        out_pix_fmt = "nv12" if "qsv" in used_profile else "yuv420p"
        tab_dec = _cuvid_decoder(_video_codec_name(tab_probe)) if use_cuda_pipe else None
        cam_dec = _cuvid_decoder(_video_codec_name(cam_probe)) if (use_cuda_pipe and cam_probe) else None
        timings["stage1_probe"] = round(time.time() - ts, 2)
        print(
            f"[1/7] Dur: {raw_tab_dur:.2f}s | HW: {hw['profile_name']} ({hw['cpu_count']} vCPU, transpose_cuda={hw['has_transpose_cuda']}) "
            f"| Encoder: {used_profile} (Hybrid CUDA: {bool(tab_dec)}) | {timings['stage1_probe']}s"
        )

        # 2. Windowed Fast Dual-Gate Sync (~3s!)
        ts = time.time()
        tab_has_a = has_audio_stream(tab_probe)
        cam_has_a = (not tablet_only) and has_audio_stream(cam_probe)
        sync_info: Dict[str, Any] = {
            "offset_start_sec": 0.0, "offset_end_sec": 0.0, "drift_ms": 0.0,
            "drift_ratio": 1.0, "confidence_start": 0.0, "peak_ratio_start": 0.0,
            "sync_confident": True, "drift_corrected": False,
        }
        src_snr: Optional[Dict[str, float]] = None
        chosen_snr: Optional[float] = None
        if (not tablet_only) and tab_has_a and cam_has_a:
            sync_info, st, sc = compute_sync_and_drift_fast(
                args.tablet, cam_path, raw_tab_dur, min(cam_dur_full, raw_tab_dur + 10.0) if args.preview > 0 else cam_dur_full, work
            )
            src_snr = {"cam_snr_db": round(sc, 1), "tab_snr_db": round(st, 1)}
            chosen_src, chosen_label, chosen_snr = (cam_path, "cam", sc) if sc >= st else (args.tablet, "tablet", st)
            if sync_info["sync_confident"] and cam_dur_full > 0:
                cam_aligned_end = (cam_dur_full * sync_info["drift_ratio"]) + sync_info["offset_start_sec"]
                if 30.0 < cam_aligned_end < (raw_tab_dur - 2.0):
                    print(f"      [INFO] Auto-capped tablet tail at cam EOF: {raw_tab_dur:.2f}s -> {cam_aligned_end - 0.3:.2f}s")
                    raw_tab_dur = cam_aligned_end - 0.3
            print(
                f"[2/7] Sync: {sync_info['offset_start_sec']:+.4f}s (conf {sync_info['confidence_start']}, ratio {sync_info.get('peak_ratio_start', 0)}) "
                f"| Drift: {sync_info['drift_ms']:+.1f}ms | corrected={sync_info['drift_corrected']}"
            )
        elif args.mic and pathlib.Path(args.mic).exists():
            chosen_src, chosen_label = args.mic, "explicit_mic"
        elif cam_has_a:
            chosen_src, chosen_label = cam_path, "cam"
        elif tab_has_a:
            chosen_src, chosen_label = args.tablet, "tablet"
        else:
            raise RuntimeError("No audio stream found!")
        if args.mic and pathlib.Path(args.mic).exists():
            chosen_src, chosen_label = args.mic, "explicit_mic"
        timings["stage2_sync"] = round(time.time() - ts, 2)
        print(f"[3/7] Audio source: {chosen_label} {src_snr or ''} | sync took {timings['stage2_sync']}s")

        # 3. Pre-render intro_lower_third + base PNGs? Render fast intro_lower_third first (~2s) ONLY if intro_video
        ts = time.time()
        lt_png: Optional[pathlib.Path] = None
        if use_intro_video:
            pre_ov = render_assets(cfg, args.lesson_title, args.lesson_meta, work / "ov_pre", tablet_only=tablet_only, pdf_warm=pdf_warm, chapters=None, render_intro_outro=False)
            lt_png = pre_ov.get("intro_lower_third")

        # 4. ZERO-STALL PHASE 1 DAG: 1-pass pure PCM demux (zero .MOV contention!) -> [Audio DSP || CUDA Motion || Intro || GPU Whisper!]
        max_audio_sec = raw_tab_dur if (args.preview > 0 or raw_tab_dur < get_duration(tab_probe) - 1.0) else None
        raw_src_48k = work / "raw_src_48k.wav"
        raw_whisper_src_wav = work / "whisper_src_16k.wav"
        p1_times: Dict[str, float] = {}

        _td = time.time()
        extract_dual_wav(
            chosen_src, raw_src_48k,
            dst_16k=(raw_whisper_src_wav if args.transcribe else None),
            max_16k_sec=(raw_tab_dur + 5.0 if chosen_label == "cam" else raw_tab_dur),
        )
        p1_times["demux_wav_sec"] = round(time.time() - _td, 2)
        print(f"      [DEMUX] 1-pass raw WAVs ready in {p1_times['demux_wav_sec']}s (0 duplicate .MOV reads!)")

        def _audio_task():
            _t = time.time()
            try:
                return fused_align_and_broadcast(
                    raw_src_48k, work / "master_dyn_48k.wav", sync_info, chosen_label, raw_tab_dur, chosen_snr, work,
                    skip_denoise=args.skip_denoise, force_denoise=args.force_denoise, reverb_rescue=args.reverb_rescue,
                    df_workers=hw["df_workers"], tp=-3.0,
                )
            finally:
                p1_times["audio_sec"] = round(time.time() - _t, 2)

        def _motion_task():
            if not do_motion:
                return None
            _t = time.time()
            try:
                return analyze_tablet_motion(
                    args.tablet, cfg.get("tablet_crop", {}), sample_fps=2.0, max_sec=max_audio_sec,
                    src_size=(tab_vinfo["width"], tab_vinfo["height"]),
                )
            finally:
                p1_times["motion_sec"] = round(time.time() - _t, 2)

        def _intro_task():
            if not use_intro_video:
                return None, None, 0.0, None
            _t = time.time()
            try:
                i_v = work / "intro_v.mp4"
                i_a = work / "intro_pcm_48k.wav"
                i_dur, i_loud = _render_intro_video_fullscreen(
                    args.intro_video, lt_png, i_v, i_a, cpu_codec_args, fps, out_pix_fmt,
                    args.intro_rotate_cw, args.skip_denoise, args.force_denoise, args.reverb_rescue, work,
                )
                return i_v, i_a, i_dur, i_loud
            finally:
                p1_times["intro_sec"] = round(time.time() - _t, 2)

        def _whisper_task():
            if not args.transcribe:
                return None
            _t = time.time()
            try:
                prompt_hint = f"{cfg.get('teacher_name','')} {cfg.get('subject','')} {args.lesson_title} noun verb adjective vocabulary expressions prefixes suffixes exercises"
                return run_local_whisper(
                    raw_whisper_src_wav, work / "_wh", "body", prompt=prompt_hint,
                    compute_type=hw["whisper_compute_type"], batch_size=hw["whisper_batch_size"],
                )
            finally:
                p1_times["whisper_sec"] = round(time.time() - _t, 2)

        print("[4/7] Phase 1 DAG (SNR-Gated 1-Pass Audio || GOP Motion || Intro+LT || Overlapped GPU Whisper)...")
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_aud = ex.submit(_audio_task)
            f_mot = ex.submit(_motion_task)
            f_int = ex.submit(_intro_task)
            f_wh = ex.submit(_whisper_task)
            sil_wav, master_48k, dn_info, audio_info = f_aud.result()
            motion_info = f_mot.result()
            intro_v_real, intro_a_real, intro_real_dur, intro_loudness = f_int.result()
            wh_raw = f_wh.result()
        timings["stage4_phase1_dag"] = round(time.time() - ts, 2)
        motion_backend = str((motion_info or {}).get("backend", "disabled" if not do_motion else "unknown"))
        print(f"      DFN: {dn_info['engine']} | motion={motion_backend} | linear={audio_info['linear_mode']} | p1={p1_times} | Phase1: {timings['stage4_phase1_dag']}s")

        # Build EDL + fold linear gain into streaming PCM splice!
        if do_trim:
            edl_raw, trim_stats = build_motion_aware_edl(
                sil_wav, motion_info, raw_tab_dur,
                threshold_db=float(defs.get("silence_threshold_db", -36.0)),
                min_silence_sec=float(defs.get("min_silence_sec", 1.25)),
                keep_pad_sec=float(defs.get("keep_pad_sec", 0.25)),
                drawing_speed=args.drawing_speed if do_motion else 1.0,
            )
        else:
            edl_raw = [{"start": 0.0, "end": round(raw_tab_dur, 3), "mode": "normal", "speed": 1.0}]
            trim_stats = {"enabled": False, "segments": 1, "dead_air_cuts": 0, "drawing_kept": 0, "drawing_sped_up": 0, "before_sec": round(raw_tab_dur, 2), "after_sec": round(raw_tab_dur, 2), "saved_sec": 0.0}

        lin_gain = float(audio_info.get("linear_gain_db", 0.0)) if audio_info.get("linear_mode") else 0.0
        if use_intro_video and intro_real_dur > 0.1:
            intro_sec = intro_real_dur
            body_pcm_wav = work / "body_audio_spliced.wav"
            splice_pcm_edl(master_48k, edl_raw, body_pcm_wav, intro_sec=0.0, outro_sec=outro_sec, fade_ms=15.0, gain_db=lin_gain)
            final_pcm_wav = work / "final_audio_spliced.wav"
            _prepend_wav_with_crossfade(intro_a_real, body_pcm_wav, final_pcm_wav, fade_ms=15.0)
        else:
            final_pcm_wav = work / "final_audio_spliced.wav"
            splice_pcm_edl(master_48k, edl_raw, final_pcm_wav, intro_sec=intro_sec, outro_sec=outro_sec, fade_ms=15.0, gain_db=lin_gain)

        mapped_frozen = [
            {
                "start_sec": round(intro_sec + map_source_to_output_time(sp["start_sec"], edl_raw), 2),
                "end_sec": round(intro_sec + map_source_to_output_time(sp["end_sec"], edl_raw), 2),
                "duration_sec": sp["duration_sec"],
            }
            for sp in ((motion_info or {}).get("frozen_spans", []))
        ]

        # Gemini parallel micro-chapters (~8-12s!) using already-finished Phase 1 Whisper!
        ts = time.time()
        active_chapters = manual_chapters
        tr_info: Optional[Dict[str, Any]] = None
        if args.transcribe and wh_raw is not None:
            remapped_segs = remap_transcript_segments(
                wh_raw.get("segments", []), edl_raw, intro_sec, map_source_to_output_time,
                offset_sec=sync_info.get("offset_start_sec", 0.0),
                drift_ratio=sync_info.get("drift_ratio", 1.0),
                source_is_cam=(chosen_label == "cam"),
            )
            mapped_manual = None
            if manual_chapters:
                mapped_manual = [
                    {**ch, "start_sec": (0.0 if i == 0 else round(intro_sec + map_source_to_output_time(float(ch.get("start_sec", 0.0)), edl_raw), 2))}
                    for i, ch in enumerate(manual_chapters)
                ]
            wh_meta = {
                "ok": wh_raw.get("ok", False), "device": wh_raw.get("device"),
                "model": wh_raw.get("model"), "compute_type": wh_raw.get("compute_type"),
                "error": wh_raw.get("error"),
            }
            tr_info = analyze_segments_and_write_outputs(
                remapped_segs, pathlib.Path(args.tablet), out_mp4.parent, stem,
                args.lesson_title, cfg.get("subject", ""), wh_meta,
                frozen_spans=mapped_frozen, sync_info=sync_info, audio_snr=src_snr,
                chapters=mapped_manual, gemini_analyze=args.gemini_analyze, intro_sec=intro_sec,
            )
            if (not active_chapters) and tr_info.get("chapters"):
                out_chaps = tr_info["chapters"]
                # Inverse-map output chapter times back to source tablet timeline cleanly
                def _out_to_src(t_out_body: float) -> float:
                    acc = 0.0
                    for sg in edl_raw:
                        d_out = (sg["end"] - sg["start"]) / sg["speed"]
                        if t_out_body <= acc + d_out:
                            return round(sg["start"] + (t_out_body - acc) * sg["speed"], 2)
                        acc += d_out
                    return round(raw_tab_dur - 1.0, 2)

                active_chapters = [
                    {**ch, "start_sec": (0.0 if i == 0 else max(0.0, _out_to_src(max(0.0, float(ch.get("start_sec", 0.0)) - intro_sec))))}
                    for i, ch in enumerate(out_chaps)
                ]
                write_youtube_chapters(out_mp4.parent / f"{stem}_youtube_chapters.txt", out_chaps)
        timings["stage4b_gemini_chapters"] = round(time.time() - ts, 2)

        edl = split_edl_on_chapters(edl_raw, active_chapters)
        body_dur = sum((s["end"] - s["start"]) / s["speed"] for s in edl)
        total_video_dur = intro_sec + body_dur + outro_sec

        # Propagate detected per-part unit_title (NEVER hardcode Unit 1 across multi-unit parts!)
        cfg_for_ov = json.loads(json.dumps(cfg))
        ov_defs = cfg_for_ov.setdefault("defaults", {})
        det_unit = str((tr_info or {}).get("unit_title") or "").strip()
        neutral_label = " • ".join(p for p in (cfg.get("subject", ""), cfg.get("grade", "")) if p).strip() or args.lesson_title
        if det_unit:
            ov_defs["pinned_law"] = det_unit
        elif re.search(r"\bunit\s*1\b", str(ov_defs.get("pinned_law", "")), flags=re.I) and (not det_unit):
            ov_defs["pinned_law"] = neutral_label

        # 5. Render Single Punch-Out frame_ch{i}.png + pbar sprites (parallel Chrome)
        ts = time.time()
        print(f"[5/7] Rendering V4 Punch-Out frame(s) ({len(active_chapters) if active_chapters else 1} ch, unit='{ov_defs.get('pinned_law','')}', defer_bar={args.defer_chrome_bar})...")
        assets = render_assets(
            cfg_for_ov, args.lesson_title, args.lesson_meta, work / "ov",
            tablet_only=tablet_only, pdf_warm=pdf_warm, chapters=(None if args.defer_chrome_bar else active_chapters),
            render_intro_outro=((intro_sec > 0 and not use_intro_video) or outro_sec > 0),
            max_workers=hw["chrome_workers"],
            defer_chrome_bar=args.defer_chrome_bar,
        )
        timings["stage5_overlays"] = round(time.time() - ts, 2)

        # 6. OVERLAP final AAC encode (192k, fast coder, bounded TP retry) + fast ebur128 QA WITH CUDA video rendering!
        ts = time.time()
        final_m4a = work / "final_audio.m4a"
        aac_result: Dict[str, Any] = {"retry_applied": False, "trim_db": 0.0}

        def _aac_and_loudness_worker() -> None:
            run_cmd([
                "ffmpeg", "-y", "-i", str(final_pcm_wav),
                "-c:a", "aac", "-aac_coder", "fast", "-b:a", audio_br, "-ac", "1", "-ar", "48000",
                str(final_m4a),
            ])
            loud = measure_loudness_fast(final_m4a)
            if loud["tp"] > -0.85:
                max_safe_trim = max(0.0, loud["lufs"] - (-15.1))
                needed_trim = max(0.0, loud["tp"] - (-1.2))
                trim_db = round(min(needed_trim, max_safe_trim), 2)
                if trim_db >= 0.15:
                    run_cmd([
                        "ffmpeg", "-y", "-i", str(final_pcm_wav),
                        "-af", f"volume=-{trim_db:.2f}dB",
                        "-c:a", "aac", "-aac_coder", "fast", "-b:a", audio_br, "-ac", "1", "-ar", "48000",
                        str(final_m4a),
                    ])
                    loud = measure_loudness_fast(final_m4a)
                    aac_result["retry_applied"] = True
                    aac_result["trim_db"] = trim_db
            aac_result["loud"] = loud

        aac_thread = threading.Thread(target=_aac_and_loudness_worker, daemon=True)
        aac_thread.start()

        n_workers = hw["cuda_workers"] if use_cuda_pipe else hw["cpu_fallback_sem"]
        cpu_fb_sem = threading.Semaphore(hw["cpu_fallback_sem"])
        print(f"[6/7] Hybrid CUDA + Idea A compositing ({len(edl)} segs, W={n_workers}, cuvid={tab_dec}/{cam_dec}) + overlapped 192k AAC/ebur128...")
        v_parts: List[pathlib.Path] = []
        if use_intro_video and intro_v_real is not None:
            v_parts.append(intro_v_real)
        elif intro_sec > 0 and "intro" in assets:
            intro_v = work / "intro_v.mp4"
            _make_static_video_only(assets["intro"], intro_v, intro_sec, cpu_codec_args, fps, out_pix_fmt)
            v_parts.append(intro_v)

        seg_jobs: List[Tuple[int, Dict[str, Any], pathlib.Path, float]] = []
        cursor = intro_sec
        for i, seg in enumerate(edl):
            seg_mp4 = work / f"seg_{i:03d}_v.mp4"
            seg_jobs.append((i, seg, seg_mp4, cursor))
            cursor += max(0.04, float(seg["end"]) - float(seg["start"])) / float(seg.get("speed", 1.0))

        cuda_ok_count = 0
        cuda_fallbacks = 0
        idea_a_used = False
        cuda_fallback_errors: Dict[str, int] = {}
        fb_lock = threading.Lock()

        def _exec_seg(job: Tuple[int, Dict[str, Any], pathlib.Path, float]) -> pathlib.Path:
            nonlocal cuda_ok_count, cuda_fallbacks, idea_a_used
            idx, seg, seg_mp4, start_cur = job
            if use_cuda_pipe:
                ok, err_line, used_a = _render_segment_cuda_v4(
                    seg, idx, seg_mp4, args.tablet, cam_path, tab_vinfo, cam_vinfo, tab_dec, cam_dec,
                    tablet_only, cfg.get("tablet_crop", {}), cam_crop_cfg,
                    assets, fps, sync_info["offset_start_sec"], sync_info["drift_ratio"],
                    start_cur, total_video_dur, cpu_codec_args, work,
                    has_transpose_cuda=hw["has_transpose_cuda"],
                    pdf_warm=pdf_warm,
                    low_vcpu=(hw["cpu_count"] <= 4),
                    defer_chrome_bar=args.defer_chrome_bar,
                )
                if ok:
                    with fb_lock:
                        cuda_ok_count += 1
                        if used_a:
                            idea_a_used = True
                    print(f"      [6/7] seg {idx + 1}/{len(seg_jobs)} ok (cuda)", flush=True)
                    return seg_mp4
                with fb_lock:
                    cuda_fallbacks += 1
                    key = (err_line or "unknown")[:160]
                    cuda_fallback_errors[key] = cuda_fallback_errors.get(key, 0) + 1
                print(f"      [WARN] CUDA fallback -> CPU YUV420p on seg {idx}: {err_line}")
            with cpu_fb_sem:
                _render_segment_cpu_fallback(
                    seg, idx, seg_mp4, args.tablet, cam_path,
                    tablet_only, pdf_warm, cfg.get("tablet_crop", {}), cam_crop_cfg,
                    assets, fps, sync_info["offset_start_sec"], sync_info["drift_ratio"],
                    start_cur, total_video_dur, cpu_codec_args, out_pix_fmt, work,
                    defer_chrome_bar=args.defer_chrome_bar,
                )
            return seg_mp4

        with ThreadPoolExecutor(max_workers=min(n_workers, max(1, len(seg_jobs)))) as ex:
            v_parts.extend(list(ex.map(_exec_seg, seg_jobs)))

        if outro_sec > 0 and "outro" in assets:
            outro_v = work / "outro_v.mp4"
            _make_static_video_only(assets["outro"], outro_v, outro_sec, cpu_codec_args, fps, out_pix_fmt)
            v_parts.append(outro_v)

        aac_thread.join()
        vlist = work / "video_concat.txt"
        vlist.write_text("\n".join(f"file '{p.as_posix()}'" for p in v_parts), encoding="utf-8")

        # Pure stream-copy final mux (-c:v copy -c:a copy — ~3s!)
        run_cmd([
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(vlist),
            "-i", str(final_m4a),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "copy",
            "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ])
        timings["stage6_cuda_composite_and_mux"] = round(time.time() - ts, 2)

        # 7. Instant QA Grid (loudness already measured during Stage 6!)
        ts = time.time()
        final_probe = probe_media(out_mp4)
        final_dur = get_duration(final_probe)
        final_size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
        final_loud = aac_result.get("loud") or measure_loudness(out_mp4, target_lufs=-14.0, tp=-2.0, lra=7.0)

        fracs = [0.05, 0.22, 0.40, 0.58, 0.76, 0.94]

        def _grab_qa_kf(item: Tuple[int, float]) -> pathlib.Path:
            i, frac = item
            ts_k = max(0.2, min(final_dur - 0.3, final_dur * frac))
            kf = work / f"qa_kf_{i}.jpg"
            run_cmd(["ffmpeg", "-y", "-ss", f"{ts_k:.2f}", "-i", str(out_mp4), "-frames:v", "1", "-vf", "scale=640:360", "-q:v", "3", str(kf)])
            return kf

        with ThreadPoolExecutor(max_workers=6) as ex:
            kfs = list(ex.map(_grab_qa_kf, enumerate(fracs)))

        qa_grid = out_mp4.parent / f"{stem}_qa_grid.jpg"
        run_cmd([
            "ffmpeg", "-y",
            *[a for kf in kfs for a in ("-i", str(kf))],
            "-filter_complex", "[0:v][1:v][2:v][3:v][4:v][5:v]xstack=inputs=6:layout=0_0|w0_0|w0+w1_0|0_h0|w0_h0|w0+w1_h0",
            "-frames:v", "1", "-q:v", "2", str(qa_grid),
        ])
        timings["stage7_qa_grid"] = round(time.time() - ts, 2)

        # Automated 3-Window Flash & Audio Mute-Hole Regression Gates (start, mid, end!)
        w_starts = sorted({
            round(min(max(0.0, final_dur - 16.0), intro_sec + 5.0), 2),
            round(max(0.0, final_dur * 0.50 - 7.5), 2),
            round(max(0.0, final_dur - 18.0), 2),
        })
        cam_flashes = 0
        if (not tablet_only) and final_dur >= 4.0:
            cb = assets["cam_box"]
            for ws in w_starts:
                wd = min(15.0, max(2.0, final_dur - ws - 0.5))
                if wd < 2.0:
                    continue
                try:
                    fraw = subprocess.check_output([
                        "ffmpeg", "-nostdin", "-ss", f"{ws:.2f}", "-t", f"{wd:.2f}", "-i", str(out_mp4),
                        "-vf", f"crop={cb['w']}:{cb['h']}:{cb['x']}:{cb['y']},scale=192:119,format=gray",
                        "-f", "rawvideo", "-",
                    ], stderr=subprocess.DEVNULL)
                    fw_c, fh_c = 192, 119
                    nf_c = len(fraw) // (fw_c * fh_c)
                    if nf_c >= 4:
                        farr = np.frombuffer(fraw[: nf_c * fw_c * fh_c], dtype=np.uint8).reshape(nf_c, fh_c, fw_c).astype(np.int16)
                        fdiffs = np.mean(np.abs(farr[1:] - farr[:-1]), axis=(1, 2))
                        for fi in range(len(fdiffs) - 1):
                            if fdiffs[fi] > 5.0 and fdiffs[fi + 1] > 5.0 and float(np.mean(np.abs(farr[fi + 2] - farr[fi]))) < 3.5:
                                cam_flashes += 1
                except Exception:
                    pass

        audio_mute_holes = 0
        aud_starts = sorted({
            round(min(max(0.0, final_dur - 26.0), intro_sec + 5.0), 2),
            round(max(0.0, final_dur * 0.50 - 12.5), 2),
            round(max(0.0, final_dur - 28.0), 2),
        })
        if final_dur >= 5.0:
            for ws in aud_starts:
                wd = min(25.0, max(3.0, final_dur - ws - 0.5))
                if wd < 3.0:
                    continue
                try:
                    araw = subprocess.check_output([
                        "ffmpeg", "-nostdin", "-ss", f"{ws:.2f}", "-t", f"{wd:.2f}", "-i", str(out_mp4),
                        "-vn", "-f", "f32le", "-ac", "1", "-ar", "48000", "-",
                    ], stderr=subprocess.DEVNULL)
                    ya = np.frombuffer(araw, dtype=np.float32)
                    blk_a = 960  # 20ms
                    nb_a = len(ya) // blk_a
                    if nb_a >= 150:
                        dba = 20.0 * np.log10(np.sqrt(np.mean(ya[: nb_a * blk_a].reshape(nb_a, blk_a) ** 2, axis=1)) + 1e-12)
                        run_st = None
                        for bi in range(nb_a):
                            if dba[bi] < -65.0 and run_st is None:
                                run_st = bi
                            elif dba[bi] >= -65.0 and run_st is not None:
                                if (bi - run_st) >= 5:  # >= 100ms
                                    pre_hi = float(np.max(dba[max(0, run_st - 50) : run_st])) if run_st > 0 else -90.0
                                    post_hi = float(np.max(dba[bi : min(nb_a, bi + 50)])) if bi < nb_a else -90.0
                                    if pre_hi > -30.0 and post_hi > -30.0:
                                        audio_mute_holes += 1
                                run_st = None
                except Exception:
                    pass

        lufs_pass = abs(final_loud["lufs"] - (-14.0)) <= 1.2
        tp_pass = final_loud["tp"] <= -0.8
        sync_pass = bool(sync_info.get("sync_confident", True))
        freeze_free = len(mapped_frozen) == 0
        flash_free = cam_flashes == 0
        audio_glitch_free = audio_mute_holes == 0
        qa_pass = lufs_pass and tp_pass and sync_pass and freeze_free and flash_free and audio_glitch_free
        tr_info_pub = {k: v for k, v in tr_info.items() if k != "chapters"} if (tr_info and "chapters" in tr_info) else tr_info

        total_segs = len(seg_jobs)
        ccu_rate = float(args.ccu_rate) if args.ccu_rate > 0 else (1.32 if hw.get("hw_tier") == "t4_std" else (2.17 if hw.get("hw_tier") == "t4_highram" else 0.0))
        render_sec_total = round(time.time() - t0, 2)
        report = {
            "version": "V4.4",
            "git_sha": _short_git_sha(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "teacher_slug": str(cfg.get("teacher_id") or cfg.get("slug") or cfg.get("brand_name") or ""),
            "hw_profile": hw["profile_name"],
            "hw_tier": hw.get("hw_tier", hw["profile_name"]),
            "vcpus": hw["cpu_count"],
            "ccu_rate_per_hr": ccu_rate,
            "ccu_compute_est": round((render_sec_total / 3600.0) * ccu_rate, 4) if ccu_rate > 0 else 0.0,
            "output": str(out_mp4),
            "profile_requested": req_profile,
            "profile_used": used_profile,
            "concat_mode": concat_mode,
            "idea_a_opaque_plate": bool(idea_a_used),
            "cuda_segments_ok": cuda_ok_count,
            "cuda_segments_total": total_segs,
            "cuda_fallbacks": cuda_fallbacks,
            "cuda_fallback_errors": cuda_fallback_errors,
            "motion_backend": motion_backend,
            "motion_cuda_error": (motion_info or {}).get("cuda_error"),
            "cam_framing": cam_framing_meta,
            "cam_flashes": cam_flashes,
            "audio_mute_holes": audio_mute_holes,
            "aac_retry_applied": bool(aac_result.get("retry_applied", False)),
            "aac_trim_db": float(aac_result.get("trim_db", 0.0)),
            "qa_windows_sec": {"video_starts": w_starts, "audio_starts": aud_starts},
            "used_design_plate": bool(assets["used_plate"]),
            "intro_video_used": bool(use_intro_video),
            "intro_sec": round(intro_sec, 2),
            "fps": fps,
            "gop": gop,
            "audio_bitrate": audio_br,
            "duration_sec": round(final_dur, 2),
            "size_mb": round(final_size_mb, 2),
            "avg_bitrate_kbps": round((final_size_mb * 8192) / max(1.0, final_dur), 1),
            "render_time_sec": render_sec_total,
            "timings_sec": timings,
            "phase1_breakdown_sec": p1_times,
            "audio_sub_timings": audio_info.get("sub_timings"),
            "whisper_timings": (wh_raw or {}).get("timings"),
            "tablet_info": tab_vinfo,
            "audio_source": chosen_label,
            "audio_snr": src_snr,
            "denoise": dn_info,
            "audio_intro_loudness": intro_loudness,
            "loudness_master_wav": audio_info,
            "loudness_final_mp4": final_loud,
            "sync": sync_info,
            "edl_stats": trim_stats,
            "frozen_spans": mapped_frozen,
            "chapters_count": len(active_chapters) if active_chapters else 0,
            "transcript": tr_info_pub,
            "gates": {
                "lufs_pass": lufs_pass, "tp_pass": tp_pass,
                "sync_pass": sync_pass, "freeze_free": freeze_free,
                "flash_free": flash_free, "audio_glitch_free": audio_glitch_free,
                "qa_pass": qa_pass,
            },
            "qa_grid": str(qa_grid),
        }
        (out_mp4.parent / f"{stem}_qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        md_lines = [
            f"# QA Report (V4.4 Turbo Hybrid CUDA + Idea A) — `{out_mp4.name}`",
            f"- **Result:** {'✅ PASS' if qa_pass else '⚠️ REVIEW NEEDED'} | **CUDA OK:** `{cuda_ok_count}/{total_segs}` (fallbacks=`{cuda_fallbacks}`, ideaA=`{idea_a_used}`) | **Flashes:** `{cam_flashes}` | **Holes:** `{audio_mute_holes}`",
            f"- **Render Time:** **`{report['render_time_sec']}s`** (`{timings}`) | **Phase1:** `{p1_times}` | **AudSub:** `{audio_info.get('sub_timings')}` | **WhSub:** `{(wh_raw or {}).get('timings')}`",
            f"- **HW / Cost:** `{report['hw_tier']}` (`{hw['cpu_count']} vCPU`) | `concat={concat_mode}` | `motion={motion_backend}` | `CCU≈{report['ccu_compute_est']}`",
            f"- **Cam Framing:** `{cam_framing_meta.get('mode')}` | detections=`{cam_framing_meta.get('detections')}` | edge_clipped=`{cam_framing_meta.get('edge_clipped')}`",
            f"- **Duration / Size / Bitrate:** `{final_dur:.1f}s` | `{final_size_mb:.2f} MB` | `{report['avg_bitrate_kbps']} kbps`",
            f"- **Final Post-AAC Loudness ({audio_br}, retry={report['aac_retry_applied']}):** `{final_loud['lufs']:.2f} LUFS` (`{'PASS' if lufs_pass else 'FAIL'}`) | **TP:** `{final_loud['tp']:.2f} dBTP` (`{'PASS' if tp_pass else 'FAIL'}`)",
            f"- **Denoiser:** `{dn_info['engine']}` | **Linear Mode:** `{audio_info['linear_mode']}`",
            f"- **Sync:** `{sync_info['offset_start_sec']:+.4f}s` (conf `{sync_info['confidence_start']}`, ratio `{sync_info.get('peak_ratio_start', 0)}`, drift `{sync_info['drift_ms']:+.1f}ms`)",
            f"- **EDL:** `cuts={trim_stats['dead_air_cuts']}`, `kept_draw={trim_stats['drawing_kept']}`, `saved={trim_stats['saved_sec']}s` | **Chapters:** `{report['chapters_count']}`",
        ]
        (out_mp4.parent / f"{stem}_qa_report.md").write_text("\n".join(md_lines), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        if not args.keep_temp and work.exists():
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
