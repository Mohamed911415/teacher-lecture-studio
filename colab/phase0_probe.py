#!/usr/bin/env python3
"""Phase 0 read-only diagnostic probe for teacher-lecture-studio V4.3 on Colab.

Runs 6 fast checks (~15s total) to eliminate guesswork before patching V4.3:
  1. System/GPU/driver/FFmpeg/libnvcuvid telemetry
  2. Dual-input CUDA decode/scale matrix (tablet + Canon camera, real non-zero -crop)
  3. analyze_tablet_motion() exact CUDA filter stderr check
  4. Warm faster-whisper WhisperModel load timing
  5. Optional Part 1 intro-vs-body True Peak localization
  6. Optional 2-chunk Canon .MOV virtual concat FAT32 split-boundary test
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple


def _run(cmd: List[str], timeout: int = 120) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr, round(time.perf_counter() - t0, 3)
    except subprocess.TimeoutExpired:
        return -9, "", f"TIMEOUT after {timeout}s", round(time.perf_counter() - t0, 3)
    except FileNotFoundError as e:
        return -1, "", str(e), round(time.perf_counter() - t0, 3)


def _ffprobe_stream(path: str) -> Dict[str, Any]:
    rc, out, err, _ = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,pix_fmt,color_range,duration:format=duration",
        "-of", "json", path,
    ], timeout=30)
    if rc != 0:
        return {"error": err[-400:]}
    data = json.loads(out or "{}")
    st = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    return {
        "codec": str(st.get("codec_name", "")).lower(),
        "width": int(st.get("width", 0) or 0),
        "height": int(st.get("height", 0) or 0),
        "pix_fmt": st.get("pix_fmt", ""),
        "color_range": st.get("color_range", ""),
        "v_duration": float(st.get("duration") or fmt.get("duration") or 0.0),
        "fmt_duration": float(fmt.get("duration") or 0.0),
    }


def _cuvid_for(codec: str) -> str:
    return {"h264": "h264_cuvid", "hevc": "hevc_cuvid", "h265": "hevc_cuvid", "vp9": "vp9_cuvid"}.get(codec, "h264_cuvid")


def _ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 * 1024), 2)
    except OSError:
        pass
    return 0.0


def check_system() -> Dict[str, Any]:
    _, nvsmi, _, _ = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], 15)
    _, ffver, _, _ = _run(["ffmpeg", "-version"], 15)
    _, ldc, _, _ = _run(["sh", "-c", "ldconfig -p 2>/dev/null | grep -iE 'nvcuvid|nvidia-encode' || true"], 15)
    libs = sorted(set(
        p for pat in ("/usr/lib*/libnvcuvid*", "/usr/lib/*/libnvcuvid*", "/usr/local/nvidia/lib*/libnvcuvid*")
        for p in glob.glob(pat)
    ))
    return {
        "nproc": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "nvidia_smi": nvsmi.strip(),
        "ffmpeg_version": (ffver.splitlines()[0] if ffver else "").strip(),
        "ldconfig_nv": [ln.strip() for ln in ldc.splitlines() if ln.strip()],
        "libnvcuvid_files": libs,
    }


def check_cuda_matrix(tab: str, cam: str, tab_info: Dict[str, Any], cam_info: Dict[str, Any], work_dir: pathlib.Path) -> Dict[str, Any]:
    tab_dec = _cuvid_for(tab_info.get("codec", "h264"))
    cam_dec = _cuvid_for(cam_info.get("codec", "h264"))
    tab_crop = "4x4x8x8"
    cam_crop = "8x8x16x16"
    enc = ["-c:v", "h264_nvenc", "-preset", "p2", "-cq", "28", "-bf", "2", "-pix_fmt", "yuv420p"]
    out_null = str(work_dir / "probe_out.mp4")

    tests = {
        "A_exact_v421_dual": [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-init_hw_device", "cuda=gpu:0", "-filter_hw_device", "gpu",
            "-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
            "-c:v", tab_dec, "-crop", tab_crop, "-ss", "10", "-t", "2", "-i", tab,
            "-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
            "-c:v", cam_dec, "-crop", cam_crop, "-ss", "10", "-t", "2", "-i", cam,
            "-filter_complex",
            "[0:v]setpts=PTS-STARTPTS,scale_cuda=1472:920:format=bgr0,scale_cuda=1472:920:format=yuv420p,"
            "hwdownload,format=yuv420p,fps=25,pad=1920:1080:400:80:color=0x111111[s0];"
            "[1:v]setpts=PTS-STARTPTS,scale_cuda=382:242:format=bgr0,scale_cuda=382:242:format=yuv420p,"
            "hwdownload,format=yuv420p,fps=25[cam];"
            "[s0][cam]overlay=24:24:format=yuv420:eof_action=repeat,"
            "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p[vout]",
            "-map", "[vout]", "-t", "2", *enc, "-an", out_null,
        ],
        "B_single_nv12_dual": [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-init_hw_device", "cuda=gpu:0", "-filter_hw_device", "gpu",
            "-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
            "-c:v", tab_dec, "-crop", tab_crop, "-ss", "10", "-t", "2", "-i", tab,
            "-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
            "-c:v", cam_dec, "-crop", cam_crop, "-ss", "10", "-t", "2", "-i", cam,
            "-filter_complex",
            "[0:v]setpts=PTS-STARTPTS,scale_cuda=1472:920:format=nv12,hwdownload,format=nv12,format=yuv420p,"
            "fps=25,pad=1920:1080:400:80:color=0x111111[s0];"
            "[1:v]setpts=PTS-STARTPTS,scale_cuda=382:242:format=nv12,hwdownload,format=nv12,format=yuv420p,fps=25[cam];"
            "[s0][cam]overlay=24:24:format=yuv420:eof_action=repeat,"
            "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709,format=yuv420p[vout]",
            "-map", "[vout]", "-t", "2", *enc, "-an", out_null,
        ],
        "C_tab_cuvid_only": [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-c:v", tab_dec, "-crop", tab_crop, "-ss", "10", "-t", "2", "-i", tab,
            "-vf", "scale_cuda=640:360:format=nv12,hwdownload,format=nv12", "-f", "null", "-",
        ],
        "D_cam_cuvid_only": [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-c:v", cam_dec, "-crop", cam_crop, "-ss", "10", "-t", "2", "-i", cam,
            "-vf", "scale_cuda=382:242:format=nv12,hwdownload,format=nv12", "-f", "null", "-",
        ],
        "E_hwaccel_no_cuvid": [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-ss", "10", "-t", "2", "-i", tab,
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-ss", "10", "-t", "2", "-i", cam,
            "-filter_complex",
            "[0:v]setpts=PTS-STARTPTS,scale_cuda=1472:920:format=nv12,hwdownload,format=nv12,format=yuv420p,"
            "fps=25,pad=1920:1080:400:80:color=0x111111[s0];"
            "[1:v]setpts=PTS-STARTPTS,scale_cuda=382:242:format=nv12,hwdownload,format=nv12,format=yuv420p,fps=25[cam];"
            "[s0][cam]overlay=24:24:format=yuv420:eof_action=repeat,format=yuv420p[vout]",
            "-map", "[vout]", "-t", "2", *enc, "-an", out_null,
        ],
    }

    results: Dict[str, Any] = {}
    for name, cmd in tests.items():
        rc, _, err, dt = _run(cmd, timeout=60)
        results[name] = {"pass": rc == 0, "rc": rc, "sec": dt, "stderr": err[-1200:] if rc != 0 else ""}
    return results


def check_motion_cuda(tab: str) -> Dict[str, Any]:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
        "-t", "5", "-i", tab,
        "-vf", "scale_cuda=320:180:format=nv12,hwdownload,format=nv12,fps=2.0,format=gray",
        "-f", "null", "-",
    ]
    rc, _, err, dt = _run(cmd, timeout=45)
    return {"pass": rc == 0, "rc": rc, "sec": dt, "stderr": err[-1200:] if rc != 0 else ""}


def check_whisper_load() -> Dict[str, Any]:
    try:
        t0 = time.perf_counter()
        from faster_whisper import BatchedInferencePipeline, WhisperModel  # type: ignore
        m = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
        t1 = time.perf_counter()
        _ = BatchedInferencePipeline(m)
        t2 = time.perf_counter()
        return {"ok": True, "model_load_sec": round(t1 - t0, 2), "pipeline_sec": round(t2 - t1, 2)}
    except Exception as e:
        return {"ok": False, "error": str(e)[:400]}


def _measure_loudnorm_tp(path: str, ss: Optional[float] = None, dur: Optional[float] = None) -> Dict[str, Any]:
    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if ss is not None:
        cmd += ["-ss", f"{ss:.2f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.2f}"]
    cmd += ["-i", path, "-vn", "-af", "loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json", "-f", "null", "-"]
    rc, _, err, _ = _run(cmd, timeout=120)
    m = re.search(r"\{[^{}]*\"input_tp\"[^{}]*\}", err, re.S)
    if rc == 0 and m:
        j = json.loads(m.group(0))
        return {"input_lufs": float(j.get("input_i", 0)), "input_tp": float(j.get("input_tp", 0))}
    return {"rc": rc, "stderr": err[-500:]}


def check_part1_tp(part1_mp4: Optional[str]) -> Optional[Dict[str, Any]]:
    if not part1_mp4:
        return None
    return {
        "intro_0_60s": _measure_loudnorm_tp(part1_mp4, ss=0.0, dur=60.0),
        "body_60s_end": _measure_loudnorm_tp(part1_mp4, ss=60.0, dur=None),
    }


def check_concat_boundary(cams: List[str], cam0_info: Dict[str, Any], work_dir: pathlib.Path) -> Optional[Dict[str, Any]]:
    if len(cams) < 2:
        return None
    d0 = float(cam0_info.get("v_duration") or 0.0)
    if d0 <= 5.0:
        return {"skipped": True, "reason": f"cam[0] duration too short: {d0}"}
    txt = work_dir / "concat_probe.txt"
    lines = []
    for i, c in enumerate(cams[:2]):
        esc = str(pathlib.Path(c).resolve()).replace("'", "'\\''")
        lines.append(f"file '{esc}'")
        info = cam0_info if i == 0 else _ffprobe_stream(c)
        if info.get("v_duration", 0) > 0:
            lines.append(f"duration {info['v_duration']:.6f}")
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cam_dec = _cuvid_for(cam0_info.get("codec", "h264"))
    ss = max(0.0, d0 - 2.5)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
        "-c:v", cam_dec, "-crop", "8x8x16x16",
        "-f", "concat", "-safe", "0", "-ss", f"{ss:.3f}", "-t", "5.0", "-i", str(txt),
        "-vf", "scale_cuda=382:242:format=nv12,hwdownload,format=nv12", "-f", "null", "-",
    ]
    rc, _, err, dt = _run(cmd, timeout=60)
    # Also probe audio duration across the virtual concat file
    rc_a, out_a, err_a, _ = _run([
        "ffprobe", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(txt),
        "-show_entries", "format=duration", "-of", "csv=p=0",
    ], timeout=30)
    return {
        "cam0_v_duration": round(d0, 6),
        "split_seek_ss": round(ss, 3),
        "concat_probe_duration": out_a.strip() if rc_a == 0 else err_a[-200:],
        "cuvid_span_pass": rc == 0,
        "cuvid_span_rc": rc,
        "cuvid_span_sec": dt,
        "stderr": err[-1200:] if rc != 0 else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0 read-only Colab diagnostic probe (V4.3)")
    ap.add_argument("--tab", required=True, help="Path to a tablet .mp4 recording")
    ap.add_argument("--cam", nargs="+", required=True, help="Path(s) to 1 or 2 sequential Canon .MOV files")
    ap.add_argument("--part1-mp4", default=None, help="Optional Part 1 edited MP4 for intro vs body TP check")
    ap.add_argument("--work-dir", default="/tmp/phase0_probe")
    ap.add_argument("--out-json", default="/tmp/phase0_probe/report.json")
    args = ap.parse_args()

    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    tab_info = _ffprobe_stream(args.tab)
    cam_info = _ffprobe_stream(args.cam[0])
    report: Dict[str, Any] = {
        "system": check_system(),
        "inputs": {"tab": tab_info, "cam0": cam_info},
        "cuda_matrix": check_cuda_matrix(args.tab, args.cam[0], tab_info, cam_info, work_dir),
        "motion_cuda": check_motion_cuda(args.tab),
        "whisper_load": check_whisper_load(),
        "part1_tp_split": check_part1_tp(args.part1_mp4),
        "concat_boundary": check_concat_boundary(args.cam, cam_info, work_dir),
    }

    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PHASE 0 DIAGNOSTIC SUMMARY ===")
    sys_i = report["system"]
    print(f"CPU: {sys_i['nproc']} vCPU | RAM: {sys_i['ram_gb']} GB | GPU: {sys_i['nvidia_smi']}")
    print(f"FFmpeg: {sys_i['ffmpeg_version']}")
    print(f"libnvcuvid: {sys_i['libnvcuvid_files'] or 'MISSING!'}")
    print(f"tab: {tab_info} | cam0: {cam_info}")
    print("\n--- CUDA Matrix ---")
    for name, res in report["cuda_matrix"].items():
        tag = "PASS" if res["pass"] else f"FAIL (rc={res['rc']})"
        print(f"  {name:22s}: {tag} ({res['sec']}s)")
        if not res["pass"] and res["stderr"]:
            print("    stderr:", " | ".join(res["stderr"].splitlines()[-4:]))
    mc = report["motion_cuda"]
    print(f"\nmotion_cuda: {'PASS' if mc['pass'] else 'FAIL'} ({mc['sec']}s)", mc["stderr"][-240:] if not mc["pass"] else "")
    print(f"whisper_load: {report['whisper_load']}")
    if report["part1_tp_split"]:
        print(f"part1_tp_split: {report['part1_tp_split']}")
    if report["concat_boundary"]:
        print(f"concat_boundary: {report['concat_boundary']}")
    print(f"\nSaved full JSON: {out_path}")


if __name__ == "__main__":
    main()
