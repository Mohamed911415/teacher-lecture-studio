"""Zero-Bandwidth Google Colab / Kaggle / Linux GPU Streaming Batch Runner
for teacher-lecture-studio V4.1.

Downloads raw camera chunks ONE FAT32 group at a time directly from ANY Google Drive
folder URL (inside Google's internal network — 0 MB home internet bandwidth!),
renders via scripts/edit_lecture.py, saves compact outputs + QA grids to mounted
Google Drive, deletes raw camera chunks immediately, and generates
mutafoq_import_links.txt with Drive URLs ready for Mutafoq Fetch-from-URL.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPT_ROOT / "scripts"))

from audio_pipeline import compute_sync_and_drift, extract_mono_wav, get_duration, has_audio_stream, probe_media

CAM_EXTS = {".mov", ".mts", ".m2ts"}
TAB_EXTS = {".mp4", ".mkv", ".webm"}
FAT32_SPLIT_BYTES = int(3.8 * 1024 * 1024 * 1024)
SMALL_CAM_BYTES = 500 * 1024 * 1024


def extract_folder_id(url_or_id: str) -> str:
    raw = url_or_id.strip()
    m = re.search(r"/folders/([a-zA-Z0-9_-]+)", raw)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", raw)
    if m:
        return m.group(1)
    if re.fullmatch(r"[a-zA-Z0-9_-]{15,}", raw):
        return raw
    raise ValueError(f"Could not extract Google Drive folder ID from: {url_or_id}")


def _mvi_num(name: str) -> Optional[int]:
    m = re.search(r"(\d+)(?=\.[^.]+$)", name)
    return int(m.group(1)) if m else None


def _build_drive_service():
    import google.auth
    from googleapiclient.discovery import build

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.readonly"])
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _list_folder_files(service, folder_id: str) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    page_token: Optional[str] = None
    query = f"'{folder_id}' in parents and trashed = false"
    while True:
        resp = (
            service.files()
            .list(
                q=query,
                pageSize=100,
                pageToken=page_token,
                fields="nextPageToken, files(id, name, mimeType, size)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        for item in resp.get("files", []):
            if item.get("mimeType") == "application/vnd.google-apps.folder":
                continue
            item["size_int"] = int(item.get("size") or 0)
            files.append(item)
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return sorted(files, key=lambda x: x["name"].lower())


def _download_drive_file(service, file_id: str, dest: pathlib.Path, size_bytes: int = 0) -> pathlib.Path:
    from googleapiclient.http import MediaIoBaseDownload

    dest.parent.mkdir(parents=True, exist_ok=True)
    request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    t0 = time.time()
    last_pct = -10
    with open(dest, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=64 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk(num_retries=5)
            if status:
                pct = int(status.progress() * 100)
                if pct >= last_pct + 20 or done:
                    last_pct = pct
                    mb = size_bytes / (1024 * 1024) if size_bytes else 0
                    elapsed = max(0.1, time.time() - t0)
                    speed = (dest.stat().st_size / (1024 * 1024)) / elapsed if dest.exists() else 0
                    print(f"    ↓ {dest.name}: {pct}% ({mb:.0f} MB, {speed:.1f} MB/s)", flush=True)
    return dest


def _group_drive_camera_splits(cam_items: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group consecutive MVI_XXXX.MOV files where preceding file >= 3.8 GB BEFORE downloading."""
    ordered = sorted(cam_items, key=lambda x: x["name"].lower())
    groups: List[List[Dict[str, Any]]] = []
    for item in ordered:
        if not groups:
            groups.append([item])
            continue
        prev = groups[-1][-1]
        n_prev, n_cur = _mvi_num(prev["name"]), _mvi_num(item["name"])
        is_consec = (n_prev is not None and n_cur is not None and n_cur == n_prev + 1)
        prev_full = prev["size_int"] >= FAT32_SPLIT_BYTES
        if is_consec and prev_full:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _find_teacher_config(teacher_dir: pathlib.Path) -> pathlib.Path:
    for name in ("config.json",):
        cand = teacher_dir / name
        if cand.exists():
            return cand
    matches = sorted(teacher_dir.glob("teacher*.json")) or sorted(teacher_dir.glob("*.json"))
    if not matches:
        raise FileNotFoundError(f"No teacher config JSON found in {teacher_dir}")
    return matches[0]


def _lookup_drive_file_url(service, filename: str, parent_hint_name: str = "") -> str:
    try:
        safe = filename.replace("'", "\\'")
        resp = (
            service.files()
            .list(
                q=f"name = '{safe}' and trashed = false",
                pageSize=5,
                fields="files(id, name, webViewLink)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        items = resp.get("files", [])
        if items:
            fid = items[0]["id"]
            return f"https://drive.google.com/file/d/{fid}/view"
    except Exception:
        pass
    return ""


def _copy_sidecars(local_out_mp4: pathlib.Path, out_dir: pathlib.Path) -> List[str]:
    stem = local_out_mp4.stem
    copied: List[str] = []
    candidates = [
        local_out_mp4,
        local_out_mp4.parent / f"{stem}_qa_grid.jpg",
        local_out_mp4.parent / f"{stem}_qa_report.json",
        local_out_mp4.parent / f"{stem}_qa_report.md",
        local_out_mp4.parent / f"{stem}_youtube_chapters.txt",
        local_out_mp4.parent / f"{stem}_chapters_auto.json",
        local_out_mp4.parent / f"{stem}.srt",
        local_out_mp4.parent / f"{stem}_transcript.json",
        local_out_mp4.parent / f"{stem}_review_edl.html",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in candidates:
        if src.exists():
            dst = out_dir / src.name
            shutil.copy2(src, dst)
            copied.append(str(dst))
    return copied


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Bandwidth Colab Streaming Batch Runner (V4.1)")
    ap.add_argument("--drive-folder", required=True, help="Google Drive folder URL or ID containing raw lecture files")
    ap.add_argument("--teacher-dir", required=True, help="Mounted Drive path to teacher config/assets directory")
    ap.add_argument("--out-dir", required=True, help="Mounted Drive output directory for rendered lectures")
    ap.add_argument("--work-dir", default="/content/work", help="Fast local SSD scratch directory (cleaned per part)")
    ap.add_argument("--profile", default="fast-h264-gpu", help="Encoding profile")
    ap.add_argument("--lesson-meta", default="", help="Optional subtitle override passed to edit_lecture.py")
    ap.add_argument("--use-intro", action="store_true", help="Attach detected standalone intro (<=120s) to Part 1")
    ap.add_argument("--max-parts", type=int, default=0, help="Limit number of camera groups processed (0 = all)")
    ap.add_argument("--pdf-warm", action="store_true")
    ap.add_argument("--skip-denoise", action="store_true")
    ap.add_argument("--reverb-rescue", action="store_true")
    ap.add_argument("--no-transcribe", action="store_true")
    ap.add_argument("--no-gemini", action="store_true")
    args = ap.parse_args()

    folder_id = extract_folder_id(args.drive_folder)
    teacher_dir = pathlib.Path(args.teacher_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    work_dir = pathlib.Path(args.work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = _find_teacher_config(teacher_dir)
    print(f"[COLAB-BATCH] Config: {cfg_path}")
    print(f"[COLAB-BATCH] Output Dir: {out_dir}")
    print(f"[COLAB-BATCH] Drive Folder ID: {folder_id}")

    service = _build_drive_service()
    all_files = _list_folder_files(service, folder_id)
    if not all_files:
        raise RuntimeError(f"No files found in Drive folder: {folder_id}")

    cam_items = [
        f for f in all_files
        if pathlib.Path(f["name"]).suffix.lower() in CAM_EXTS or f["name"].upper().startswith("MVI_")
    ]
    cam_ids = {f["id"] for f in cam_items}
    tab_items = [
        f for f in all_files
        if f["id"] not in cam_ids and pathlib.Path(f["name"]).suffix.lower() in TAB_EXTS
    ]
    cam_groups = _group_drive_camera_splits(cam_items)

    total_cam_gb = sum(f["size_int"] for f in cam_items) / (1024 ** 3)
    total_tab_gb = sum(f["size_int"] for f in tab_items) / (1024 ** 3)
    print(f"[COLAB-BATCH] Found {len(tab_items)} tablet video(s) ({total_tab_gb:.2f} GB) & {len(cam_groups)} camera group(s) ({len(cam_items)} files, {total_cam_gb:.2f} GB)")

    # 1. Download small tablet Screenrecorders once + extract 16k WAVs
    tabs_dir = work_dir / "tabs"
    wavs_dir = work_dir / "wavs"
    tabs_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir.mkdir(parents=True, exist_ok=True)

    tabs: List[Dict[str, Any]] = []
    for item in tab_items:
        local_t = tabs_dir / item["name"]
        if not local_t.exists() or local_t.stat().st_size != item["size_int"]:
            _download_drive_file(service, item["id"], local_t, item["size_int"])
        pr = probe_media(local_t)
        wav = None
        if has_audio_stream(pr):
            wav = wavs_dir / f"tab_{local_t.stem}.wav"
            if not wav.exists():
                extract_mono_wav(local_t, wav, sr=16000)
        tabs.append({"item": item, "path": local_t, "dur": get_duration(pr), "wav": wav, "matched": False})

    # 2. Scan small camera clips (<500 MB) first to detect standalone intro (<=120s)
    intro_path: Optional[pathlib.Path] = None
    intro_dir = work_dir / "intro"
    main_groups: List[List[Dict[str, Any]]] = []
    for grp in cam_groups:
        grp_total = sum(g["size_int"] for g in grp)
        if len(grp) == 1 and grp_total <= SMALL_CAM_BYTES:
            cand = _download_drive_file(service, grp[0]["id"], intro_dir / grp[0]["name"], grp[0]["size_int"])
            pr = probe_media(cand)
            dur = get_duration(pr)
            matched_tab = False
            if has_audio_stream(pr):
                cw = wavs_dir / f"intro_{cand.stem}.wav"
                extract_mono_wav(cand, cw, sr=16000, max_sec=min(120.0, dur))
                for t in tabs:
                    if not t["wav"]:
                        continue
                    sc = compute_sync_and_drift(t["wav"], cw, sr=16000)
                    if sc.get("sync_confident"):
                        matched_tab = True
                        break
            if (not matched_tab) and dur <= 120.0:
                if intro_path is None:
                    intro_path = cand
                    print(f"[COLAB-BATCH] Detected standalone intro: {cand.name} ({dur:.1f}s)")
                continue
            cand.unlink(missing_ok=True)
        main_groups.append(grp)

    edit_script = SCRIPT_ROOT / "scripts" / "edit_lecture.py"
    has_gemini = bool(os.environ.get("GEMINI_API_KEY", "").strip()) and (not args.no_gemini)
    summary_results: List[Dict[str, Any]] = []
    import_links: List[str] = []
    processed = 0

    # 3. Stream camera groups ONE group at a time (Zero-Overflow!)
    for gi, grp in enumerate(main_groups):
        if args.max_parts > 0 and processed >= args.max_parts:
            print(f"[COLAB-BATCH] Reached --max-parts={args.max_parts}; stopping.")
            break

        cur_cam_dir = work_dir / "cur_cam"
        tmp_render_dir = work_dir / "tmp_render"
        local_out_dir = work_dir / "out"
        shutil.rmtree(cur_cam_dir, ignore_errors=True)
        shutil.rmtree(tmp_render_dir, ignore_errors=True)
        shutil.rmtree(local_out_dir, ignore_errors=True)
        cur_cam_dir.mkdir(parents=True, exist_ok=True)
        local_out_dir.mkdir(parents=True, exist_ok=True)

        grp_names = [g["name"] for g in grp]
        grp_gb = sum(g["size_int"] for g in grp) / (1024 ** 3)
        print(f"\n[GROUP {gi+1}/{len(main_groups)}] Downloading {grp_names} ({grp_gb:.2f} GB)...")

        local_cams: List[pathlib.Path] = []
        try:
            for g in grp:
                local_cams.append(_download_drive_file(service, g["id"], cur_cam_dir / g["name"], g["size_int"]))

            # Match against unmatched tablet videos via Dual-Gate Sync
            first_cam = local_cams[0]
            cam_pr = probe_media(first_cam)
            best: Optional[Tuple[float, int, Dict[str, Any]]] = None
            if has_audio_stream(cam_pr):
                cam_wav = wavs_dir / f"cam_{first_cam.stem}.wav"
                extract_mono_wav(first_cam, cam_wav, sr=16000, max_sec=min(360.0, get_duration(cam_pr)))
                for ti, t in enumerate(tabs):
                    if t["matched"] or not t["wav"]:
                        continue
                    sc = compute_sync_and_drift(t["wav"], cam_wav, sr=16000)
                    if sc.get("sync_confident"):
                        score = float(sc.get("confidence_start", 0.0)) * float(sc.get("peak_ratio_start", 1.0))
                        if best is None or score > best[0]:
                            best = (score, ti, sc)
                cam_wav.unlink(missing_ok=True)

            if best is None:
                print(f"  [WARN] No confident tablet match for {grp_names}; skipping.")
                summary_results.append({"group": grp_names, "status": "unmatched"})
                continue

            _, ti, sc = best
            tab = tabs[ti]
            tab["matched"] = True
            pair_id = tab["path"].stem
            final_drive_mp4 = out_dir / f"{pair_id}_edited.mp4"
            processed += 1

            # Resumable skip if output already exists on mounted Drive!
            if final_drive_mp4.exists() and final_drive_mp4.stat().st_size > 1_000_000:
                print(f"  [SKIP] Already rendered on Drive: {final_drive_mp4.name}")
                url = _lookup_drive_file_url(service, final_drive_mp4.name)
                if url:
                    import_links.append(f"{pair_id}\t{url}")
                summary_results.append({"id": pair_id, "group": grp_names, "status": "skipped_exists", "url": url})
                continue

            local_out_mp4 = local_out_dir / f"{pair_id}_edited.mp4"
            lesson_title = f"Part {processed}: {pair_id}"
            cmd = [
                sys.executable, "-u", str(edit_script),
                "--config", str(cfg_path),
                "--tablet", str(tab["path"]),
                "--cam", *[str(p) for p in local_cams],
                "--lesson-title", lesson_title,
                "--profile", args.profile,
                "--temp-dir", str(tmp_render_dir),
                "--out", str(local_out_mp4),
            ]
            if args.lesson_meta:
                cmd.extend(["--lesson-meta", args.lesson_meta])
            if args.use_intro and intro_path is not None and processed == 1:
                cmd.extend(["--intro-video", str(intro_path)])
            if not args.no_transcribe:
                cmd.append("--transcribe")
            if has_gemini and (not args.no_transcribe):
                cmd.append("--gemini-analyze")
            if args.pdf_warm:
                cmd.append("--pdf-warm")
            if args.skip_denoise:
                cmd.append("--skip-denoise")
            if args.reverb_rescue:
                cmd.append("--reverb-rescue")

            print(f"  [RENDER] {pair_id} (sync={sc['offset_start_sec']:+.3f}s, conf={sc['confidence_start']})")
            t_r = time.time()
            rc = subprocess.run(cmd).returncode
            elapsed = round(time.time() - t_r, 1)

            copied = _copy_sidecars(local_out_mp4, out_dir) if local_out_mp4.exists() else []
            url = _lookup_drive_file_url(service, final_drive_mp4.name) if final_drive_mp4.exists() else ""
            if url:
                import_links.append(f"{pair_id}\t{url}")
            summary_results.append({
                "id": pair_id,
                "group": grp_names,
                "status": "ok" if rc == 0 else "error",
                "exit_code": rc,
                "render_sec": elapsed,
                "copied_files": len(copied),
                "url": url or str(final_drive_mp4),
            })
            print(f"  [DONE] {pair_id} | rc={rc} | {elapsed}s | saved {len(copied)} files -> {out_dir}")
        finally:
            # IMMEDIATELY free local SSD after every camera group!
            shutil.rmtree(cur_cam_dir, ignore_errors=True)
            shutil.rmtree(tmp_render_dir, ignore_errors=True)
            shutil.rmtree(local_out_dir, ignore_errors=True)

    # Save import links + summary on mounted Drive
    links_txt = out_dir / "mutafoq_import_links.txt"
    links_txt.write_text("\n".join(import_links) if import_links else "Share output files on Drive and paste their links into Mutafoq.", encoding="utf-8")
    summary = {
        "drive_folder_id": folder_id,
        "teacher_dir": str(teacher_dir),
        "out_dir": str(out_dir),
        "standalone_intro": str(intro_path) if intro_path else None,
        "results": summary_results,
    }
    (out_dir / "colab_batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[COLAB-BATCH] FINISHED! Summary saved to: {out_dir / 'colab_batch_summary.json'}")
    if import_links:
        print("\n=== MUTAFOQ IMPORT LINKS ===")
        print("\n".join(import_links))


if __name__ == "__main__":
    main()
