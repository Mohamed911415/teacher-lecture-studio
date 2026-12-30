"""Smart Raw Folder Scanner & One-Click Auto-Batch Runner for teacher-lecture-studio V3.
- Groups Canon DSLR 4GB FAT32 split .MOV sequences (MVI_0118 -> MVI_0119 -> ...).
- Uses Dual-Gate Sync (z >= 8.0 AND peak_ratio >= 1.5) to pair camera takes with Screenrecorders.
- Flags unmatched short clips (<= 120s, e.g., MVI_0116.MOV) as standalone full-screen intros.
- Emits batch_manifest.json (--scan-folder) or executes the entire batch unattended (--auto-batch)."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from audio_pipeline import compute_sync_and_drift, extract_mono_wav, get_duration, has_audio_stream, probe_media

CAM_EXTS = {".mov", ".mts", ".m2ts"}
TAB_EXTS = {".mp4", ".mkv", ".webm"}
FAT32_SPLIT_BYTES = int(3.8 * 1024 * 1024 * 1024)


def _mvi_num(p: pathlib.Path) -> Optional[int]:
    m = re.search(r"(\d+)(?=\.[^.]+$)", p.name)
    return int(m.group(1)) if m else None


def _group_camera_splits(cam_files: List[pathlib.Path]) -> List[List[pathlib.Path]]:
    """Group consecutive MVI_XXXX.MOV files where preceding file >= 3.8 GB (FAT32 split)."""
    ordered = sorted(cam_files, key=lambda p: (p.name.lower()))
    groups: List[List[pathlib.Path]] = []
    for f in ordered:
        if not groups:
            groups.append([f])
            continue
        prev = groups[-1][-1]
        n_prev, n_cur = _mvi_num(prev), _mvi_num(f)
        is_consec = (n_prev is not None and n_cur is not None and n_cur == n_prev + 1)
        prev_full = prev.stat().st_size >= FAT32_SPLIT_BYTES
        if is_consec and prev_full:
            groups[-1].append(f)
        else:
            groups.append([f])
    return groups


def scan_teacher_folder(raw_dir: pathlib.Path, out_json: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    raw_dir = raw_dir.resolve()
    files = [p for p in raw_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
    cam_files = [p for p in files if p.suffix.lower() in CAM_EXTS or p.name.upper().startswith("MVI_")]
    tab_files = [p for p in files if p not in cam_files and p.suffix.lower() in TAB_EXTS]

    cam_groups = _group_camera_splits(cam_files)

    with tempfile.TemporaryDirectory(prefix="tls_scan_") as td:
        tmp = pathlib.Path(td)
        tab_wavs: Dict[pathlib.Path, Dict[str, Any]] = {}
        for t in sorted(tab_files):
            pr = probe_media(t)
            dur = get_duration(pr)
            w = None
            if has_audio_stream(pr):
                w = tmp / f"tab_{t.stem}.wav"
                extract_mono_wav(t, w, sr=16000)
            tab_wavs[t] = {"dur": round(dur, 2), "wav": w}

        cam_wavs: List[Dict[str, Any]] = []
        for grp in cam_groups:
            first = grp[0]
            pr = probe_media(first)
            dur = sum(get_duration(probe_media(g)) for g in grp)
            w = None
            if has_audio_stream(pr):
                w = tmp / f"cam_{first.stem}.wav"
                extract_mono_wav(first, w, sr=16000, max_sec=min(360.0, get_duration(pr)))
            cam_wavs.append({"parts": grp, "dur": round(dur, 2), "wav": w})

        pairs: List[Dict[str, Any]] = []
        used_cams = set()
        for t, tinfo in tab_wavs.items():
            best = None
            for ci, cinfo in enumerate(cam_wavs):
                if ci in used_cams or not tinfo["wav"] or not cinfo["wav"]:
                    continue
                sc = compute_sync_and_drift(tinfo["wav"], cinfo["wav"], sr=16000)
                if sc.get("sync_confident"):
                    score = float(sc.get("confidence_start", 0.0)) * float(sc.get("peak_ratio_start", 1.0))
                    if best is None or score > best[0]:
                        best = (score, ci, sc)
            if best:
                _, ci, sc = best
                used_cams.add(ci)
                cinfo = cam_wavs[ci]
                pairs.append({
                    "id": t.stem,
                    "tablet": str(t),
                    "tablet_dur_sec": tinfo["dur"],
                    "cam_parts": [str(p) for p in cinfo["parts"]],
                    "cam_total_dur_sec": cinfo["dur"],
                    "sync": {
                        "offset_start_sec": sc["offset_start_sec"],
                        "confidence_start": sc["confidence_start"],
                        "peak_ratio_start": sc.get("peak_ratio_start", 0.0),
                    },
                })
            else:
                pairs.append({
                    "id": t.stem,
                    "tablet": str(t),
                    "tablet_dur_sec": tinfo["dur"],
                    "cam_parts": [],
                    "cam_total_dur_sec": 0.0,
                    "sync": None,
                })

        standalone_intros: List[Dict[str, Any]] = []
        unmatched_cams: List[Dict[str, Any]] = []
        for ci, cinfo in enumerate(cam_wavs):
            if ci in used_cams:
                continue
            entry = {"parts": [str(p) for p in cinfo["parts"]], "dur_sec": cinfo["dur"]}
            if cinfo["dur"] <= 120.0:
                standalone_intros.append(entry)
            else:
                unmatched_cams.append(entry)

    manifest = {
        "raw_dir": str(raw_dir),
        "pairs": pairs,
        "standalone_intros": standalone_intros,
        "unmatched_cams": unmatched_cams,
    }
    if out_json:
        out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def run_auto_batch(
    raw_dir: pathlib.Path,
    config_path: pathlib.Path,
    out_dir: pathlib.Path,
    profile: str = "",
    transcribe: bool = True,
    gemini_analyze: bool = True,
    pdf_warm: bool = False,
    skip_denoise: bool = False,
    reverb_rescue: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = scan_teacher_folder(raw_dir, out_json=out_dir / "batch_manifest.json")
    default_intro = manifest["standalone_intros"][0]["parts"][0] if manifest["standalone_intros"] else ""
    results = []
    edit_script = SCRIPT_DIR / "edit_lecture.py"

    for idx, pair in enumerate(manifest["pairs"]):
        out_mp4 = out_dir / f"{pair['id']}_edited.mp4"
        cmd = [
            sys.executable, "-u", str(edit_script),
            "--config", str(config_path),
            "--tablet", pair["tablet"],
            "--lesson-title", pair["id"],
            "--out", str(out_mp4),
        ]
        if pair["cam_parts"]:
            cmd.extend(["--cam", *pair["cam_parts"]])
        else:
            cmd.append("--tablet-only")
        if idx == 0 and default_intro:
            cmd.extend(["--intro-video", default_intro])
        if profile:
            cmd.extend(["--profile", profile])
        if transcribe:
            cmd.append("--transcribe")
        if gemini_analyze:
            cmd.append("--gemini-analyze")
        if pdf_warm:
            cmd.append("--pdf-warm")
        if skip_denoise:
            cmd.append("--skip-denoise")
        if reverb_rescue:
            cmd.append("--reverb-rescue")

        print(f"\n[AUTO-BATCH {idx+1}/{len(manifest['pairs'])}] {pair['id']} -> {out_mp4.name}")
        rc = subprocess.run(cmd).returncode
        results.append({"id": pair["id"], "output": str(out_mp4), "exit_code": rc})

    summary = {"manifest": manifest, "results": results}
    (out_dir / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
