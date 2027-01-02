"""Colab Drive API v3 runner for NON-DESTRUCTIVE Strict VAD + Gemini Semantic Editorial Post-Cut.

Uploads a SEPARATE `*_CLEAN.mp4` + `*_CLEAN.srt` alongside the untouched original `FULL_LECTURE.mp4`,
plus `smart_cut_report.json`, `smart_cut_report.md`, and `DONE_SMART_CUT.txt`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import traceback

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_batch import (
    _build_drive_service,
    _download_drive_file,
    _find_child_file,
    _find_or_create_folder,
    _upload_verified,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run smart_editorial_cut.py on Drive FULL_LECTURE.mp4 inside Colab T4")
    ap.add_argument("--drive-root-name", default="Mutafoq_Lecture_Studio")
    ap.add_argument("--teacher-slug", default="english-genius")
    ap.add_argument("--input-name", default="")
    ap.add_argument("--work-dir", default="/content/work/smart_cut")
    ap.add_argument("--min-silence", type=float, default=0.70)
    ap.add_argument("--keep-pad", type=float, default=0.15)
    ap.add_argument("--intro-guard", type=float, default=60.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--auto-disconnect", action="store_true")
    ap.add_argument("--ccu-rate", type=float, default=1.32)
    args = ap.parse_args()

    t0 = time.time()
    work = pathlib.Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    in_name = args.input_name or f"{args.teacher_slug}_FULL_LECTURE.mp4"
    stem = pathlib.Path(in_name).stem
    clean_mp4_name = f"{stem}_CLEAN.mp4"
    clean_srt_name = f"{stem}_CLEAN.srt"
    done_txt = work / "DONE_SMART_CUT.txt"
    service = None
    out_folder_id = None

    try:
        service = _build_drive_service()
        root_id = _find_or_create_folder(service, args.drive_root_name, create=False)
        if not root_id:
            raise FileNotFoundError(f"Drive root folder '{args.drive_root_name}' not found")
        outputs_root_id = _find_or_create_folder(service, "outputs", parent_id=root_id, create=False)
        out_folder_id = _find_or_create_folder(service, args.teacher_slug, parent_id=outputs_root_id, create=False)
        if not out_folder_id:
            raise FileNotFoundError(f"Output folder 'outputs/{args.teacher_slug}' not found")

        src_item = _find_child_file(service, out_folder_id, in_name)
        if not src_item:
            raise FileNotFoundError(f"Missing '{in_name}' in outputs/{args.teacher_slug}")

        in_mp4 = work / in_name
        out_mp4 = work / clean_mp4_name
        out_srt = work / clean_srt_name
        rep_json = work / "smart_cut_report.json"
        rep_md = work / "smart_cut_report.md"

        has_gem = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        print(f"[SMART-CUT-COLAB] GEMINI_API_KEY loaded: {has_gem} | dry_run={args.dry_run}", flush=True)
        expected_size = int(src_item.get("size") or 0)
        if in_mp4.exists() and expected_size > 0 and in_mp4.stat().st_size == expected_size:
            print(f"[SMART-CUT-COLAB] Reusing cached {in_name} ({expected_size/(1024*1024):.1f} MB)!", flush=True)
        else:
            print(f"[SMART-CUT-COLAB] Downloading {in_name} ({expected_size/(1024*1024):.1f} MB)...", flush=True)
            _download_drive_file(service, src_item["id"], in_mp4, size_bytes=expected_size)

        cmd = [
            sys.executable, "-u", str(REPO_DIR / "scripts" / "smart_editorial_cut.py"),
            "--input", str(in_mp4),
            "--output", str(out_mp4),
            "--srt-out", str(out_srt),
            "--report-json", str(rep_json),
            "--report-md", str(rep_md),
            "--work-dir", str(work / "tmp"),
            "--min-silence", str(args.min_silence),
            "--keep-pad", str(args.keep_pad),
            "--intro-guard", str(args.intro_guard),
            "--fps", "25",
        ]
        if not has_gem:
            cmd.append("--no-gemini")
        if args.dry_run:
            cmd.append("--dry-run")

        print(f"[SMART-CUT-COLAB] Executing: {' '.join(cmd)}", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            raise RuntimeError(f"smart_editorial_cut.py exited with rc={rc}")

        if rep_json.exists():
            _upload_verified(service, rep_json, out_folder_id, replace_existing=True)
        if rep_md.exists():
            _upload_verified(service, rep_md, out_folder_id, replace_existing=True)

        rep = json.loads(rep_json.read_text(encoding="utf-8")) if rep_json.exists() else {}
        wall = time.time() - t0
        ccu = (wall / 3600.0) * args.ccu_rate

        if args.dry_run:
            done_txt.write_text(
                f"STATUS: DRY_RUN_DONE\nWALL_SEC: {wall:.1f} ({wall/60:.2f} min)\n"
                f"CCU_EST: {ccu:.3f} @ {args.ccu_rate}/hr\n"
                f"SAVED_PCT: {rep.get('saved_pct')}\n",
                encoding="utf-8",
            )
            _upload_verified(service, done_txt, out_folder_id, replace_existing=True)
            print(f"[SMART-CUT-COLAB] DRY_RUN_DONE uploaded! Wall={wall/60:.2f}m", flush=True)
            return

        if not out_mp4.exists() or out_mp4.stat().st_size < 1024 * 1024:
            raise RuntimeError(f"Output missing or too small: {out_mp4}")

        # Non-destructive upload: ALWAYS keep original FULL_LECTURE.mp4 untouched!
        print(f"[SMART-CUT-COLAB] Uploading NON-DESTRUCTIVE {clean_mp4_name} + SRT to Drive...", flush=True)
        up_mp4 = _upload_verified(service, out_mp4, out_folder_id, replace_existing=True)
        srt_url = ""
        if out_srt.exists() and out_srt.stat().st_size > 10:
            up_srt = _upload_verified(service, out_srt, out_folder_id, replace_existing=True)
            srt_url = up_srt["url"]

        gates = rep.get("gates") or {}
        qa_pass = bool(gates.get("qa_pass", False))
        status_str = "ALL_DONE" if qa_pass else "DONE_WITH_QA_WARNINGS"
        done_txt.write_text(
            f"STATUS: {status_str}\n"
            f"QA_PASS: {qa_pass}\n"
            f"WALL_SEC: {wall:.1f} ({wall/60:.2f} min)\n"
            f"CCU_EST: {ccu:.3f} @ {args.ccu_rate}/hr\n"
            f"CLEAN_MP4_URL: {up_mp4['url']}\n"
            f"CLEAN_MP4_MB: {up_mp4['size']/(1024*1024):.2f}\n"
            f"CLEAN_SRT_URL: {srt_url}\n"
            f"GATES: {json.dumps(gates)}\n",
            encoding="utf-8",
        )
        _upload_verified(service, done_txt, out_folder_id, replace_existing=True)
        print(f"[SMART-CUT-COLAB] {status_str}! Wall={wall/60:.2f}m | CCU~{ccu:.3f} | {up_mp4['url']}", flush=True)

    except Exception as exc:
        wall = time.time() - t0
        tb = traceback.format_exc()[-1200:]
        print(f"[SMART-CUT-COLAB] ERROR: {exc}\n{tb}", flush=True)
        if service is not None and out_folder_id is not None:
            try:
                done_txt.write_text(
                    f"STATUS: ERROR\nWALL_SEC: {wall:.1f}\nERROR: {exc}\n\n{tb}\n",
                    encoding="utf-8",
                )
                _upload_verified(service, done_txt, out_folder_id, replace_existing=True)
            except Exception:
                pass
        raise
    finally:
        if args.auto_disconnect:
            print("⏳ AUTO_DISCONNECT=True — disconnecting runtime in 10s...", flush=True)
            time.sleep(10)
            try:
                from google.colab import runtime
                runtime.unassign()
            except Exception as exc:
                print(f"[WARN] runtime.unassign failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
