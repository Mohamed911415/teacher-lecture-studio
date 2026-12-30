"""Minimal Hardware Auto-Profile for teacher-lecture-studio V4.2.
Targets exactly TWO real environments (no speculative over-abstraction):
  1. `local_4gb`  — Local Windows/Linux desktop (e.g., GTX 1650 TU117 4 GB, 8+ CPU threads)
  2. `colab_t4`   — Google Colab Free T4 (TU104 16 GB VRAM, 320 Tensor Cores, 2 vCPUs, 12.7 GB RAM)
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
from typing import Any, Dict


def _probe_nvidia() -> Dict[str, Any]:
    info = {"gpu_name": "", "vram_gb": 0.0, "driver_major": 0}
    smi = shutil.which("nvidia-smi")
    if not smi:
        return info
    try:
        r = subprocess.run(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            first = r.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                info["gpu_name"] = parts[0]
                info["vram_gb"] = round(float(parts[1]) / 1024.0, 1)
                drv = parts[2].split(".", 1)[0]
                info["driver_major"] = int(drv) if drv.isdigit() else 0
    except Exception:
        pass
    return info


def _probe_ffmpeg_filter(filter_name: str) -> bool:
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    try:
        r = subprocess.run(
            [ff, "-hide_banner", "-filters"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6,
        )
        return r.returncode == 0 and (f" {filter_name} " in r.stdout)
    except Exception:
        return False


def detect_hw_profile() -> Dict[str, Any]:
    cpu_count = max(1, os.cpu_count() or 2)
    is_colab = ("COLAB_RELEASE_TAG" in os.environ) or (os.name != "nt" and pathlib.Path("/content").exists())
    nv = _probe_nvidia()
    has_transpose_cuda = _probe_ffmpeg_filter("transpose_cuda")

    if is_colab or (os.name != "nt" and nv["vram_gb"] >= 10.0 and cpu_count <= 4):
        gpu_u = nv["gpu_name"].upper()
        if "L4" in gpu_u:
            hw_tier = "l4"
        elif is_colab and cpu_count >= 6:
            hw_tier = "t4_highram"
        else:
            hw_tier = "t4_std"
        return {
            "profile_name": "colab_t4",
            "hw_tier": hw_tier,
            "is_colab": is_colab,
            "cpu_count": cpu_count,
            "gpu_name": nv["gpu_name"],
            "vram_gb": nv["vram_gb"],
            "driver_major": nv["driver_major"],
            "cuda_workers": min(4, max(2, cpu_count // 2)),
            "df_workers": min(4, max(2, cpu_count)),
            "chrome_workers": min(4, max(2, cpu_count)),
            "cpu_fallback_sem": min(2, max(1, cpu_count // 4)),
            "whisper_compute_type": "float16",
            "whisper_batch_size": 16,
            "h264_bf": 2,
            "hevc_bf": 2,
            "has_transpose_cuda": has_transpose_cuda,
        }

    return {
        "profile_name": "local_4gb",
        "hw_tier": "local",
        "is_colab": False,
        "cpu_count": cpu_count,
        "gpu_name": nv["gpu_name"],
        "vram_gb": nv["vram_gb"],
        "driver_major": nv["driver_major"],
        "cuda_workers": 4,
        "df_workers": min(4, cpu_count),
        "chrome_workers": min(4, cpu_count),
        "cpu_fallback_sem": 2,
        "whisper_compute_type": "int8_float16",
        "whisper_batch_size": 10,
        "h264_bf": 2,
        "hevc_bf": 0,  # GTX 1650 TU117 Volta NVENC has no HEVC B-frames
        "has_transpose_cuda": has_transpose_cuda,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(detect_hw_profile(), indent=2))
