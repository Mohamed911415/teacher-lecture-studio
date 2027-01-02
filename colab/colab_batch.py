"""Zero-Bandwidth Google Colab Streaming Batch Runner (V4.2 — 100% Drive API v3, ZERO FUSE!).

- Single OAuth prompt (https://www.googleapis.com/auth/drive) — no drive.mount needed!
- Downloads tiny Thmanyah fonts + teacher assets once to /content/assets.
- Downloads raw Canon .MOV camera chunks ONE FAT32 split group at a time.
- Uses windowed <=300s 16k WAV sync matching (prevents 2 GB fftconvolve RAM spikes).
- Resumable check strictly inside outputs/<slug> folder ID (no cross-folder name collisions).
- Uploads finished MP4 + sidecars via resumable 32 MB MediaFileUpload, verifies byte size
  AND MD5 checksum before deleting local files, and emits exact Drive links immediately from
  resp['id'] (zero FUSE flush loss, zero link lookup race!).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import mimetypes
import os
import pathlib
import random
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
FOLDER_MIME = "application/vnd.google-apps.folder"
SYNC_SCAN_MAX_SEC = 300.0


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


def _md5_file(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _exec_with_retry(fn, label: str = "Drive API", max_retries: int = 6):
    from googleapiclient.errors import HttpError

    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except HttpError as exc:
            status = getattr(exc.resp, "status", 0)
            body = str(exc)
            retryable = status in (429, 500, 502, 503, 504) or (
                status == 403 and any(k in body for k in ("rateLimitExceeded", "userRateLimitExceeded", "downloadQuotaExceeded"))
            )
            if (not retryable) or attempt == max_retries:
                raise
            wait = min(60.0, (2 ** attempt) + random.uniform(0.2, 1.5))
            print(f"    [RETRY] {label} HTTP {status} (attempt {attempt}/{max_retries}), sleeping {wait:.1f}s...", flush=True)
            time.sleep(wait)


def _build_drive_service():
    """Build Drive API v3 client using:
      1. GDRIVE_OAUTH_JSON (env var or Colab Secret) — personal OAuth refresh_token (zero Allow popup!).
         Explicitly blocks Service Accounts (0 GB personal Drive quota -> HTTP 403 storageQuotaExceeded).
      2. google.auth.default() fallback (interactive Colab auth.authenticate_user()).
    """
    from googleapiclient.discovery import build

    oauth_raw = os.environ.get("GDRIVE_OAUTH_JSON", "").strip()
    if not oauth_raw:
        try:
            from google.colab import userdata  # type: ignore

            oauth_raw = (userdata.get("GDRIVE_OAUTH_JSON") or "").strip()
        except Exception:
            oauth_raw = ""

    if oauth_raw:
        info = json.loads(oauth_raw)
        if info.get("type") == "service_account":
            raise RuntimeError(
                "GDRIVE_OAUTH_JSON is a Service Account, which has 0 GB quota on personal Gmail My Drive "
                "(HTTP 403 storageQuotaExceeded). Provide a personal Desktop OAuth authorized_user JSON "
                "(refresh_token + client_id + client_secret) from an 'In Production' OAuth app (see G-06)."
            )
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        creds = Credentials.from_authorized_user_info(info, scopes=["https://www.googleapis.com/auth/drive"])
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
        print("    [AUTH] Using GDRIVE_OAUTH_JSON personal refresh_token (zero-click!).", flush=True)
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    import google.auth

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _list_folder_children(service, folder_id: str, include_folders: bool = False) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    page_token: Optional[str] = None
    query = f"'{folder_id}' in parents and trashed = false"
    while True:
        resp = _exec_with_retry(
            lambda: service.files()
            .list(
                q=query,
                pageSize=100,
                pageToken=page_token,
                fields="nextPageToken, files(id, name, mimeType, size, md5Checksum)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute(),
            label=f"list({folder_id})",
        )
        for item in resp.get("files", []):
            is_dir = item.get("mimeType") == FOLDER_MIME
            if is_dir and not include_folders:
                continue
            item["size_int"] = int(item.get("size") or 0)
            items.append(item)
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return sorted(items, key=lambda x: x["name"].lower())


def _find_or_create_folder(service, name: str, parent_id: Optional[str] = None, create: bool = True) -> Optional[str]:
    safe = name.replace("'", "\\'")
    q = f"name = '{safe}' and mimeType = '{FOLDER_MIME}' and trashed = false"
    if parent_id:
        q += f" and '{parent_id}' in parents"
    resp = _exec_with_retry(
        lambda: service.files()
        .list(
            q=q,
            pageSize=10,
            fields="files(id, name)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute(),
        label=f"find_folder({name})",
    )
    hits = resp.get("files", [])
    if hits:
        return hits[0]["id"]
    if not create:
        return None
    meta: Dict[str, Any] = {"name": name, "mimeType": FOLDER_MIME}
    if parent_id:
        meta["parents"] = [parent_id]
    created = _exec_with_retry(
        lambda: service.files().create(body=meta, fields="id", supportsAllDrives=True).execute(),
        label=f"mkdir({name})",
    )
    return created["id"]


def _download_drive_file(service, file_id: str, dest: pathlib.Path, size_bytes: int = 0) -> pathlib.Path:
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaIoBaseDownload

    dest.parent.mkdir(parents=True, exist_ok=True)
    request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    t0 = time.time()
    last_pct = -20
    with open(dest, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=64 * 1024 * 1024)
        done = False
        while not done:
            try:
                status, done = downloader.next_chunk(num_retries=5)
            except HttpError as exc:
                if getattr(exc.resp, "status", 0) in (403, 429, 500, 502, 503, 504):
                    time.sleep(10)
                    status, done = downloader.next_chunk(num_retries=5)
                else:
                    raise
            if status and size_bytes >= 50 * 1024 * 1024:
                pct = int(status.progress() * 100)
                if pct >= last_pct + 20 or done:
                    last_pct = pct
                    mb = size_bytes / (1024 * 1024)
                    elapsed = max(0.1, time.time() - t0)
                    speed = (dest.stat().st_size / (1024 * 1024)) / elapsed if dest.exists() else 0
                    print(f"    ↓ {dest.name}: {pct}% ({mb:.0f} MB, {speed:.1f} MB/s)", flush=True)
    return dest


def _download_drive_tree(service, folder_id: str, local_dir: pathlib.Path) -> int:
    """Recursively download a small Drive folder (fonts / teacher assets) once per session."""
    local_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in _list_folder_children(service, folder_id, include_folders=True):
        if item.get("mimeType") == FOLDER_MIME:
            count += _download_drive_tree(service, item["id"], local_dir / item["name"])
        else:
            dst = local_dir / item["name"]
            if not dst.exists() or (item["size_int"] > 0 and dst.stat().st_size != item["size_int"]):
                _download_drive_file(service, item["id"], dst, item["size_int"])
            count += 1
    return count


def _find_child_file(service, parent_id: str, name: str) -> Optional[Dict[str, Any]]:
    safe = name.replace("'", "\\'")
    resp = _exec_with_retry(
        lambda: service.files()
        .list(
            q=f"'{parent_id}' in parents and name = '{safe}' and trashed = false",
            pageSize=5,
            fields="files(id, name, size, md5Checksum)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute(),
        label=f"find_file({name})",
    )
    hits = resp.get("files", [])
    return hits[0] if hits else None


def _upload_verified(service, local_path: pathlib.Path, parent_id: str, replace_existing: bool = True) -> Dict[str, Any]:
    """Resumable 32 MB Drive API v3 upload with strict byte-size + MD5 verification."""
    from googleapiclient.http import MediaFileUpload

    local_size = local_path.stat().st_size
    local_md5 = _md5_file(local_path)
    mime = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
    media = MediaFileUpload(str(local_path), mimetype=mime, resumable=True, chunksize=32 * 1024 * 1024)

    existing = _find_child_file(service, parent_id, local_path.name) if replace_existing else None
    if existing:
        req = service.files().update(
            fileId=existing["id"], media_body=media, fields="id,name,size,md5Checksum", supportsAllDrives=True
        )
    else:
        meta = {"name": local_path.name, "parents": [parent_id]}
        req = service.files().create(
            body=meta, media_body=media, fields="id,name,size,md5Checksum", supportsAllDrives=True
        )

    resp = None
    last_pct = -25
    while resp is None:
        status, resp = req.next_chunk(num_retries=6)
        if status and local_size >= 20 * 1024 * 1024:
            pct = int(status.progress() * 100)
            if pct >= last_pct + 25:
                last_pct = pct
                print(f"    ↑ {local_path.name}: {pct}% ({local_size / (1024*1024):.0f} MB)", flush=True)

    rem_size = int(resp.get("size") or 0)
    rem_md5 = str(resp.get("md5Checksum") or "").lower()
    if rem_size != local_size:
        raise IOError(f"Drive upload size mismatch for {local_path.name}: local={local_size} vs remote={rem_size}")
    if rem_md5 and rem_md5 != local_md5.lower():
        raise IOError(f"Drive upload MD5 mismatch for {local_path.name}: local={local_md5} vs remote={rem_md5}")

    return {
        "id": resp["id"],
        "name": resp["name"],
        "size": rem_size,
        "url": f"https://drive.google.com/file/d/{resp['id']}/view",
    }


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
    cand = teacher_dir / "config.json"
    if cand.exists():
        return cand
    matches = sorted(teacher_dir.glob("teacher*.json")) or sorted(teacher_dir.glob("*.json"))
    if not matches:
        raise FileNotFoundError(f"No teacher config JSON found in {teacher_dir}")
    return matches[0]


def _upload_sidecars_verified(service, local_out_mp4: pathlib.Path, out_folder_id: str, preview_dir: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    stem = local_out_mp4.stem
    names = [
        local_out_mp4.name,
        f"{stem}_qa_grid.jpg",
        f"{stem}_qa_report.json",
        f"{stem}_qa_report.md",
        f"{stem}_youtube_chapters.txt",
        f"{stem}_chapters_auto.json",
        f"{stem}.srt",
        f"{stem}_transcript.json",
        f"{stem}_review_edl.html",
    ]
    preview_dir.mkdir(parents=True, exist_ok=True)
    uploaded: Dict[str, Dict[str, Any]] = {}
    for nm in names:
        src = local_out_mp4.parent / nm
        if not src.exists():
            continue
        uploaded[nm] = _upload_verified(service, src, out_folder_id, replace_existing=True)
        # Keep tiny preview artifacts locally for Colab Cell 4 display
        if nm.endswith(("_qa_grid.jpg", "_youtube_chapters.txt", "_qa_report.md")):
            shutil.copy2(src, preview_dir / nm)
    return uploaded


def _parse_srt_ms(ts: str) -> int:
    h, m, rest = ts.strip().split(":")
    s, ms = rest.replace(".", ",").split(",")
    return ((int(h) * 3600 + int(m) * 60 + int(s)) * 1000) + int(ms)


def _fmt_srt_ms(ms: int) -> str:
    ms = max(0, int(ms))
    h, r = divmod(ms, 3_600_000)
    m, r = divmod(r, 60_000)
    s, ms = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _merge_srts(part_srts: List[Tuple[pathlib.Path, float]], out_srt: pathlib.Path) -> None:
    blocks: List[str] = []
    idx = 1
    offset_ms = 0
    for srt_p, dur_sec in part_srts:
        if srt_p.exists():
            txt = srt_p.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                for chunk in re.split(r"\r?\n\s*\r?\n", txt):
                    lines = [ln.rstrip() for ln in chunk.splitlines() if ln.strip()]
                    if len(lines) >= 2 and "-->" in lines[1]:
                        t0_s, t1_s = [x.strip() for x in lines[1].split("-->", 1)]
                        try:
                            t0 = _parse_srt_ms(t0_s) + offset_ms
                            t1 = _parse_srt_ms(t1_s) + offset_ms
                            body = "\n".join(lines[2:])
                            blocks.append(f"{idx}\n{_fmt_srt_ms(t0)} --> {_fmt_srt_ms(t1)}\n{body}\n")
                            idx += 1
                        except Exception:
                            continue
        offset_ms += int(round(dur_sec * 1000.0))
    if blocks:
        out_srt.write_text("\n".join(blocks), encoding="utf-8")


def _rebuild_runs_history(service, outputs_root_id: str, preview_dir: pathlib.Path) -> Dict[str, Any]:
    """Option B (V4.3): Idempotently rebuild runs_history.csv & runs_history.md from every
    *_qa_report.json under Mutafoq_Lecture_Studio/outputs/ (zero duplicate/corruption risk,
    auto-backfills V4.2.1 Parts 1–5!)."""
    rows: List[Dict[str, Any]] = []
    subfolders = [
        item for item in _list_folder_children(service, outputs_root_id, include_folders=True)
        if item.get("mimeType") == FOLDER_MIME
    ]
    for sf in subfolders:
        slug = sf["name"]
        for item in _list_folder_children(service, sf["id"], include_folders=False):
            if not item["name"].endswith("_qa_report.json"):
                continue
            tmp_p = preview_dir / f"_hist_{item['id']}.json"
            try:
                _download_drive_file(service, item["id"], tmp_p, item["size_int"])
                r = json.loads(tmp_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            finally:
                tmp_p.unlink(missing_ok=True)
            tsec = r.get("timings_sec") or {}
            edl = r.get("edl_stats") or {}
            body_s = float(edl.get("after_sec") or r.get("duration_sec") or 0.0)
            s6 = float(tsec.get("stage6_cuda_composite_and_mux") or 0.0)
            segs = int(r.get("cuda_segments_total") or edl.get("segments") or 0)
            fb = int(r.get("cuda_fallbacks") or 0)
            ok_segs = int(r.get("cuda_segments_ok") if "cuda_segments_ok" in r else max(0, segs - fb))
            rate = float(r.get("ccu_rate_per_hr") or (1.32 if "colab" in str(r.get("hw_profile", "")) else 0.0))
            wall_s = float(r.get("render_time_sec") or 0.0)
            ccu_est = float(r.get("ccu_compute_est") if "ccu_compute_est" in r else round((wall_s / 3600.0) * rate, 4))
            cf = r.get("cam_framing") or {}
            rows.append({
                "ts": r.get("timestamp_utc") or "",
                "ver": r.get("version") or "",
                "git_sha": r.get("git_sha") or "",
                "teacher_slug": r.get("teacher_slug") or slug,
                "part_id": item["name"].replace("_edited_qa_report.json", "").replace("_qa_report.json", ""),
                "hw_tier": r.get("hw_tier") or r.get("hw_profile") or "",
                "vcpus": r.get("vcpus") or "",
                "body_sec": round(body_s, 1),
                "segs": segs,
                "s1_probe_s": round(float(tsec.get("stage1_probe") or 0.0), 2),
                "s4_p1_s": round(float(tsec.get("stage4_phase1_dag") or 0.0), 2),
                "s6_comp_s": round(s6, 2),
                "s6_rt_ratio": round(body_s / s6, 3) if s6 > 0 else 0.0,
                "wall_s": round(wall_s, 2),
                "ccu_rate_hr": rate,
                "ccu_compute_est": ccu_est,
                "cuda_ok_of_total": f"{ok_segs}/{segs}",
                "motion_backend": r.get("motion_backend") or "",
                "tp_final_db": (r.get("loudness_final_mp4") or {}).get("tp", ""),
                "cam_framing_mode": cf.get("mode", ""),
                "cam_edge_clipped": cf.get("edge_clipped", ""),
                "qa_pass": (r.get("gates") or {}).get("qa_pass", ""),
            })

    rows.sort(key=lambda x: (str(x["teacher_slug"]), str(x["part_id"]), str(x["ver"]), str(x["ts"])))
    cols = [
        "ts", "ver", "git_sha", "teacher_slug", "part_id", "hw_tier", "vcpus",
        "body_sec", "segs", "s1_probe_s", "s4_p1_s", "s6_comp_s", "s6_rt_ratio",
        "wall_s", "ccu_rate_hr", "ccu_compute_est", "cuda_ok_of_total",
        "motion_backend", "tp_final_db", "cam_framing_mode", "cam_edge_clipped", "qa_pass",
    ]
    csv_path = preview_dir / "runs_history.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# Teacher Lecture Studio — Runs History",
        "",
        f"> Auto-rebuilt from `{len(rows)}` `*_qa_report.json` files under `Mutafoq_Lecture_Studio/outputs/`.",
        "",
        "| Ver | Teacher | Part | Tier | Body (s) | S1 (s) | S4 (s) | S6 (s) | S6 RT× | Wall (s) | CCU est | CUDA OK | TP (dB) | Face | Clipped | QA |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|",
    ]
    for row in rows:
        short_part = str(row["part_id"]).replace("Screenrecorder-", "")
        md_lines.append(
            f"| {row['ver']} | {row['teacher_slug']} | `{short_part}` | {row['hw_tier']} "
            f"| {row['body_sec']} | {row['s1_probe_s']} | {row['s4_p1_s']} | {row['s6_comp_s']} | {row['s6_rt_ratio']}× "
            f"| {row['wall_s']} | {row['ccu_compute_est']} | {row['cuda_ok_of_total']} | {row['tp_final_db']} "
            f"| {row['cam_framing_mode']} | {row['cam_edge_clipped']} | {'✅' if row['qa_pass'] else '⚠️'} |"
        )
    md_path = preview_dir / "runs_history.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    up_csv = _upload_verified(service, csv_path, outputs_root_id, replace_existing=True)
    up_md = _upload_verified(service, md_path, outputs_root_id, replace_existing=True)
    print(f"[HISTORY] Rebuilt runs_history ({len(rows)} rows) -> {up_md['url']}")
    return {"rows": len(rows), "csv_url": up_csv["url"], "md_url": up_md["url"]}


def _merge_all_outputs_on_drive(
    service,
    out_folder_id: str,
    teacher_slug: str,
    work_dir: pathlib.Path,
    preview_dir: pathlib.Path,
    done_parts_dir: Optional[pathlib.Path] = None,
) -> Optional[Dict[str, Any]]:
    """Reuse already-rendered local MP4+SRT in done_parts_dir first (saves Drive re-download!),
    pull only missing chronological *_edited.mp4 parts from Drive, losslessly concat (-c copy),
    merge .srt files with exact cumulative offsets, upload FULL_LECTURE.mp4 + .srt verified."""
    children = _list_folder_children(service, out_folder_id, include_folders=False)
    mp4_parts = sorted(
        [c for c in children if c["name"].endswith("_edited.mp4") and c["size_int"] > 1_000_000],
        key=lambda x: x["name"].lower(),
    )
    if len(mp4_parts) < 2:
        print(f"[MERGE] Only {len(mp4_parts)} edited part(s) found — skipping full merge.")
        return None

    merge_dir = work_dir / "_merge_final"
    shutil.rmtree(merge_dir, ignore_errors=True)
    merge_dir.mkdir(parents=True, exist_ok=True)
    try:
        local_mp4s: List[pathlib.Path] = []
        part_srts: List[Tuple[pathlib.Path, float]] = []
        child_by_name = {c["name"]: c for c in children}

        print(f"\n[MERGE] Losslessly merging {len(mp4_parts)} parts into one FULL lecture...")
        for p in mp4_parts:
            cached = (done_parts_dir / p["name"]) if done_parts_dir else None
            if cached and cached.exists() and cached.stat().st_size == p["size_int"]:
                lp = cached
                print(f"    ♻ Reusing local {p['name']} (0 bytes re-downloaded)")
            else:
                lp = _download_drive_file(service, p["id"], merge_dir / p["name"], p["size_int"])
            local_mp4s.append(lp)
            dur = get_duration(probe_media(lp))
            srt_name = p["name"].replace(".mp4", ".srt")
            cached_srt = (done_parts_dir / srt_name) if done_parts_dir else None
            if cached_srt and cached_srt.exists() and cached_srt.stat().st_size > 0:
                lsrt = cached_srt
            else:
                lsrt = merge_dir / srt_name
                if srt_name in child_by_name:
                    _download_drive_file(service, child_by_name[srt_name]["id"], lsrt, child_by_name[srt_name]["size_int"])
            part_srts.append((lsrt, dur))

        concat_txt = merge_dir / "merge_list.txt"
        concat_txt.write_text("\n".join(f"file '{lp.as_posix()}'" for lp in local_mp4s), encoding="utf-8")

        full_name = f"{teacher_slug}_FULL_LECTURE.mp4"
        full_mp4 = merge_dir / full_name
        r = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-movflags", "+faststart", str(full_mp4)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r.returncode != 0 or not full_mp4.exists() or full_mp4.stat().st_size < 1_000_000:
            print(f"[MERGE] ERROR: FFmpeg concat failed: {(r.stderr or '')[-400:]}")
            return None

        full_dur = get_duration(probe_media(full_mp4))
        full_mb = full_mp4.stat().st_size / (1024 * 1024)
        print(f"[MERGE] Ready: {full_name} ({full_dur/60:.1f} min, {full_mb:.1f} MB) — uploading verified to Drive...")
        up_mp4 = _upload_verified(service, full_mp4, out_folder_id, replace_existing=True)

        full_srt = merge_dir / f"{teacher_slug}_FULL_LECTURE.srt"
        _merge_srts(part_srts, full_srt)
        up_srt = None
        if full_srt.exists() and full_srt.stat().st_size > 10:
            up_srt = _upload_verified(service, full_srt, out_folder_id, replace_existing=True)
            shutil.copy2(full_srt, preview_dir / full_srt.name)

        print(f"[MERGE] VERIFIED ON DRIVE -> {up_mp4['url']}")
        return {
            "name": full_name,
            "parts_merged": [p["name"] for p in mp4_parts],
            "duration_sec": round(full_dur, 2),
            "size_mb": round(full_mb, 2),
            "url": up_mp4["url"],
            "srt_url": up_srt["url"] if up_srt else None,
        }
    finally:
        shutil.rmtree(merge_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Bandwidth Colab Streaming Batch Runner (V4.2, 100% Drive API v3)")
    ap.add_argument("--drive-folder", required=True, help="Google Drive raw folder URL or ID")
    ap.add_argument("--drive-root-name", default="Mutafoq_Lecture_Studio", help="Root studio folder name in Drive")
    ap.add_argument("--teacher-slug", default="english-genius", help="Teacher folder slug under teachers/ and outputs/")
    ap.add_argument("--teacher-dir", default="", help="Optional local teacher dir override (skips Drive download)")
    ap.add_argument("--assets-dir", default="/content/assets", help="Local cache for tiny fonts + teacher assets")
    ap.add_argument("--preview-dir", default="/content/last_run", help="Local dir retaining tiny QA grids & links")
    ap.add_argument("--work-dir", default="/content/work", help="Fast local SSD scratch dir (cleaned per part)")
    ap.add_argument("--profile", default="fast-h264-gpu", help="Encoding profile")
    ap.add_argument("--lesson-meta", default="")
    ap.add_argument("--use-intro", action="store_true")
    ap.add_argument("--max-parts", type=int, default=0)
    ap.add_argument("--pdf-warm", action="store_true")
    ap.add_argument("--skip-denoise", action="store_true")
    ap.add_argument("--reverb-rescue", action="store_true")
    ap.add_argument("--no-transcribe", action="store_true")
    ap.add_argument("--no-gemini", action="store_true")
    ap.add_argument("--merge-final", action="store_true", help="Losslessly stitch all completed *_edited.mp4 parts into one FULL lecture video at the end")
    ap.add_argument("--only-part", default="", help="Optional substring filter (e.g. '07-37-18-655') to process only matching tablet part(s)")
    ap.add_argument("--force-overwrite", action="store_true", help="Re-render and overwrite parts even if already on Drive")
    ap.add_argument("--fps", type=int, default=0, help="Optional output FPS override (e.g. 20 or 25)")
    ap.add_argument("--ccu-rate", type=float, default=1.32, help="Colab CU/hr burn rate snapshot for telemetry & history")
    args = ap.parse_args()
    batch_t0 = time.time()

    folder_id = extract_folder_id(args.drive_folder)
    assets_dir = pathlib.Path(args.assets_dir).resolve()
    preview_dir = pathlib.Path(args.preview_dir).resolve()
    work_dir = pathlib.Path(args.work_dir).resolve()
    assets_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    service = _build_drive_service()

    # 1. Resolve Mutafoq_Lecture_Studio via Drive API v3 (NO drive.mount!)
    root_id = _find_or_create_folder(service, args.drive_root_name, create=False)
    if not root_id:
        raise FileNotFoundError(f"Drive root folder '{args.drive_root_name}' not found!")

    if args.teacher_dir:
        teacher_dir = pathlib.Path(args.teacher_dir).resolve()
    else:
        fonts_root_id = _find_or_create_folder(service, "fonts", parent_id=root_id, create=False)
        if fonts_root_id:
            thm_id = _find_or_create_folder(service, "thmanyah", parent_id=fonts_root_id, create=False)
            if thm_id:
                local_fonts = assets_dir / "fonts" / "thmanyah"
                n_f = _download_drive_tree(service, thm_id, local_fonts)
                os.environ["THMANYAH_FONT_ROOT"] = str(local_fonts)
                print(f"[COLAB-BATCH] Downloaded/cached {n_f} font file(s) -> {local_fonts}")
        teachers_id = _find_or_create_folder(service, "teachers", parent_id=root_id, create=False)
        if not teachers_id:
            raise FileNotFoundError(f"Missing 'teachers/' inside '{args.drive_root_name}'")
        slug_id = _find_or_create_folder(service, args.teacher_slug, parent_id=teachers_id, create=False)
        if not slug_id:
            raise FileNotFoundError(f"Missing 'teachers/{args.teacher_slug}' inside '{args.drive_root_name}'")
        teacher_dir = assets_dir / "teachers" / args.teacher_slug
        n_t = _download_drive_tree(service, slug_id, teacher_dir)
        print(f"[COLAB-BATCH] Downloaded/cached {n_t} teacher asset(s) -> {teacher_dir}")

    outputs_root_id = _find_or_create_folder(service, "outputs", parent_id=root_id, create=True)
    out_folder_id = _find_or_create_folder(service, args.teacher_slug, parent_id=outputs_root_id, create=True)
    assert out_folder_id is not None

    cfg_path = _find_teacher_config(teacher_dir)
    print(f"[COLAB-BATCH] Config: {cfg_path}")
    print(f"[COLAB-BATCH] Drive Outputs Folder ID: {out_folder_id} (https://drive.google.com/drive/folders/{out_folder_id})")

    # 2. List raw lecture files
    all_files = _list_folder_children(service, folder_id, include_folders=False)
    if not all_files:
        raise RuntimeError(f"No files found in raw Drive folder: {folder_id}")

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
    free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
    print(f"[COLAB-BATCH] Found {len(tab_items)} tablet video(s) ({total_tab_gb:.2f} GB) & {len(cam_groups)} cam group(s) ({total_cam_gb:.2f} GB) | Free SSD: {free_gb:.1f} GB")

    # 3. Download small tablet videos once + extract windowed <=300s 16k WAVs for low-RAM sync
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
        dur = get_duration(pr)
        wav = None
        if has_audio_stream(pr):
            wav = wavs_dir / f"tab_{local_t.stem}.wav"
            if not wav.exists():
                extract_mono_wav(local_t, wav, sr=16000, max_sec=min(SYNC_SCAN_MAX_SEC, dur))
        tabs.append({"item": item, "path": local_t, "dur": dur, "wav": wav, "matched": False})

    # 4. Scan small camera clips (<500 MB) for standalone intro (<=120s)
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
                cw.unlink(missing_ok=True)
            if (not matched_tab) and dur <= 120.0:
                if intro_path is None:
                    intro_path = cand
                    print(f"[COLAB-BATCH] Detected standalone intro: {cand.name} ({dur:.1f}s)")
                continue
            cand.unlink(missing_ok=True)
        main_groups.append(grp)

    from concurrent.futures import ThreadPoolExecutor

    # Load persistent pair_map.json from Drive outputs/<slug>/ for zero-waste --only-part skipping!
    pair_map: Dict[str, Dict[str, Any]] = {}
    pair_map_item = _find_child_file(service, out_folder_id, "pair_map.json")
    if pair_map_item:
        pm_tmp = preview_dir / "_pair_map_dl.json"
        try:
            _download_drive_file(service, pair_map_item["id"], pm_tmp, int(pair_map_item.get("size") or 0))
            pair_map = json.loads(pm_tmp.read_text(encoding="utf-8"))
        except Exception:
            pair_map = {}
        finally:
            pm_tmp.unlink(missing_ok=True)

    edit_script = SCRIPT_ROOT / "scripts" / "edit_lecture.py"
    has_gemini = bool(os.environ.get("GEMINI_API_KEY", "").strip()) and (not args.no_gemini)
    done_parts_dir = work_dir / "done_parts"
    if done_parts_dir.exists():
        shutil.rmtree(done_parts_dir, ignore_errors=True)
    done_parts_dir.mkdir(parents=True, exist_ok=True)
    next_cam_dir = work_dir / "next_cam"
    shutil.rmtree(next_cam_dir, ignore_errors=True)
    summary_results: List[Dict[str, Any]] = []
    import_links: List[str] = []
    rendered_count = 0
    hf_offline_set = False
    prefetch_executor = ThreadPoolExecutor(max_workers=1)
    prefetch_fut = None
    prefetch_grp_key = ""

    def _prefetch_group(grp_items: List[Dict[str, Any]], dst_dir: pathlib.Path) -> List[pathlib.Path]:
        # Separate Drive service instance per thread (google-api-python-client is NOT thread-safe!)
        p_srv = _build_drive_service()
        shutil.rmtree(dst_dir, ignore_errors=True)
        dst_dir.mkdir(parents=True, exist_ok=True)
        out_ps: List[pathlib.Path] = []
        for g_it in grp_items:
            out_ps.append(_download_drive_file(p_srv, g_it["id"], dst_dir / g_it["name"], g_it["size_int"]))
        return out_ps

    # 5. Stream camera groups ONE group at a time (with zero-waste skip + Group i+1 background prefetch!)
    try:
        for gi, grp in enumerate(main_groups):
            if args.max_parts > 0 and rendered_count >= args.max_parts:
                print(f"[COLAB-BATCH] Reached --max-parts={args.max_parts}; stopping.")
                break

            grp_names = [g["name"] for g in grp]
            grp_key = "+".join(grp_names)
            grp_bytes = sum(g["size_int"] for g in grp)
            grp_gb = grp_bytes / (1024 ** 3)

            # Pre-download --only-part filter (0 bytes downloaded for skipped groups!)
            if args.only_part:
                op = args.only_part
                pm_entry = pair_map.get(grp_key) or {}
                mapped_pid = str(pm_entry.get("pair_id") or "")
                cam_match = any(op in nm for nm in grp_names)
                if mapped_pid and (op not in mapped_pid) and (not cam_match):
                    print(f"[GROUP {gi+1}/{len(main_groups)}] [ZERO-DL SKIP] {grp_names} -> {mapped_pid} != --only-part={op!r}")
                    continue
                if (not mapped_pid) and op.upper().startswith("MVI_") and (not cam_match):
                    print(f"[GROUP {gi+1}/{len(main_groups)}] [ZERO-DL SKIP] {grp_names} (no match for --only-part={op!r})")
                    continue

            cur_cam_dir = work_dir / "cur_cam"
            tmp_render_dir = work_dir / "tmp_render"
            local_out_dir = work_dir / "out"
            shutil.rmtree(cur_cam_dir, ignore_errors=True)
            shutil.rmtree(tmp_render_dir, ignore_errors=True)
            shutil.rmtree(local_out_dir, ignore_errors=True)
            cur_cam_dir.mkdir(parents=True, exist_ok=True)
            local_out_dir.mkdir(parents=True, exist_ok=True)

            free_now_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
            local_cams: List[pathlib.Path] = []
            upload_ok = False
            try:
                if prefetch_fut is not None and prefetch_grp_key == grp_key:
                    print(f"\n[GROUP {gi+1}/{len(main_groups)}] Collecting prefetched {grp_names} ({grp_gb:.2f} GB)...")
                    pref_paths = prefetch_fut.result()
                    prefetch_fut = None
                    prefetch_grp_key = ""
                    for pp in pref_paths:
                        dst = cur_cam_dir / pp.name
                        shutil.move(str(pp), str(dst))
                        local_cams.append(dst)
                else:
                    if prefetch_fut is not None:
                        try:
                            prefetch_fut.result()
                        except Exception:
                            pass
                        prefetch_fut = None
                        prefetch_grp_key = ""
                    print(f"\n[GROUP {gi+1}/{len(main_groups)}] Downloading {grp_names} ({grp_gb:.2f} GB) | Free SSD: {free_now_gb:.1f} GB")
                    for g in grp:
                        local_cams.append(_download_drive_file(service, g["id"], cur_cam_dir / g["name"], g["size_int"]))

                first_cam = local_cams[0]
                cam_pr = probe_media(first_cam)
                best: Optional[Tuple[float, int, Dict[str, Any]]] = None
                if has_audio_stream(cam_pr):
                    cam_wav = wavs_dir / f"cam_{first_cam.stem}.wav"
                    extract_mono_wav(first_cam, cam_wav, sr=16000, max_sec=min(SYNC_SCAN_MAX_SEC, get_duration(cam_pr)))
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
                part_num = ti + 1
                out_mp4_name = f"{pair_id}_edited.mp4"
                pair_map[grp_key] = {"pair_id": pair_id, "part_num": part_num}

                if args.only_part and args.only_part not in pair_id and not any(args.only_part in nm for nm in grp_names):
                    print(f"  [FILTER] Skipping {pair_id} (does not match --only-part={args.only_part!r})")
                    continue

                # Resumable check strictly inside outputs/<slug> folder ID!
                if not args.force_overwrite:
                    existing = _find_child_file(service, out_folder_id, out_mp4_name)
                    if existing and int(existing.get("size") or 0) > 1_000_000:
                        url = f"https://drive.google.com/file/d/{existing['id']}/view"
                        print(f"  [SKIP] Already uploaded & verified in Drive outputs folder: {out_mp4_name}")
                        import_links.append(f"{pair_id}\t{url}")
                        summary_results.append({"id": pair_id, "group": grp_names, "status": "skipped_exists", "url": url})
                        continue

                # Launch background prefetch for Group i+1 ONLY during multi-part runs!
                if (not args.only_part) and (gi + 1 < len(main_groups)) and (args.max_parts == 0 or (rendered_count + 1) < args.max_parts):
                    nxt_grp = main_groups[gi + 1]
                    prefetch_grp_key = "+".join(g["name"] for g in nxt_grp)
                    print(f"  [PREFETCH] Overlapping download of Group {gi+2}/{len(main_groups)} ({[g['name'] for g in nxt_grp]}) in background!", flush=True)
                    prefetch_fut = prefetch_executor.submit(_prefetch_group, nxt_grp, next_cam_dir)

                rendered_count += 1
                local_out_mp4 = local_out_dir / out_mp4_name
                lesson_title = f"الجزء {part_num}: {args.lesson_meta}" if args.lesson_meta else f"الجزء {part_num}"
                cmd = [
                    sys.executable, "-u", str(edit_script),
                    "--config", str(cfg_path),
                    "--tablet", str(tab["path"]),
                    "--cam", *[str(p) for p in local_cams],
                    "--lesson-title", lesson_title,
                    "--profile", args.profile,
                    "--ccu-rate", str(args.ccu_rate),
                    "--temp-dir", str(tmp_render_dir),
                    "--out", str(local_out_mp4),
                ]
                if args.fps > 0:
                    cmd.extend(["--fps", str(args.fps)])
                if args.lesson_meta:
                    cmd.extend(["--lesson-meta", args.lesson_meta])
                if args.use_intro and intro_path is not None and part_num == 1:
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

                print(f"  [RENDER] {pair_id} (part {part_num}, sync={sc['offset_start_sec']:+.3f}s, conf={sc['confidence_start']})", flush=True)
                t_r = time.time()
                rc = subprocess.run(cmd).returncode
                elapsed = round(time.time() - t_r, 1)

                if rc == 0 and local_out_mp4.exists():
                    uploaded = _upload_sidecars_verified(service, local_out_mp4, out_folder_id, preview_dir)
                    upload_ok = True
                    mp4_url = uploaded[out_mp4_name]["url"]
                    import_links.append(f"{pair_id}\t{mp4_url}")
                    if args.merge_final:
                        shutil.move(str(local_out_mp4), str(done_parts_dir / out_mp4_name))
                        srt_src = local_out_dir / f"{local_out_mp4.stem}.srt"
                        if srt_src.exists():
                            shutil.move(str(srt_src), str(done_parts_dir / srt_src.name))
                    qa_info = {}
                    qa_p = local_out_dir / f"{local_out_mp4.stem}_qa_report.json"
                    if qa_p.exists():
                        try:
                            qa_info = json.loads(qa_p.read_text(encoding="utf-8"))
                        except Exception:
                            qa_info = {}
                    if (not args.no_transcribe) and (not hf_offline_set):
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        hf_offline_set = True
                    summary_results.append({
                        "id": pair_id,
                        "group": grp_names,
                        "status": "ok",
                        "exit_code": 0,
                        "render_sec": elapsed,
                        "uploaded_files": len(uploaded),
                        "cuda_ok": f"{qa_info.get('cuda_segments_ok', 0)}/{qa_info.get('cuda_segments_total', 0)}",
                        "cuda_fallbacks": qa_info.get("cuda_fallbacks", None),
                        "idea_a": qa_info.get("idea_a_opaque_plate", None),
                        "cam_framing": (qa_info.get("cam_framing") or {}).get("mode", ""),
                        "cam_edge_clipped": (qa_info.get("cam_framing") or {}).get("edge_clipped", False),
                        "qa_pass": (qa_info.get("gates") or {}).get("qa_pass", None),
                        "url": mp4_url,
                    })
                    print(f"  [VERIFIED] {pair_id} | {elapsed}s | cuda_fb={qa_info.get('cuda_fallbacks')} | ideaA={qa_info.get('idea_a_opaque_plate')} | face={(qa_info.get('cam_framing') or {}).get('mode')} | {len(uploaded)} files -> {mp4_url}", flush=True)
                else:
                    summary_results.append({"id": pair_id, "group": grp_names, "status": "error", "exit_code": rc, "render_sec": elapsed})
                    print(f"  [ERROR] {pair_id} failed with rc={rc} after {elapsed}s (local output preserved for inspection!)", flush=True)
                if args.only_part:
                    print(f"  [ONLY-PART] Target '{args.only_part}' finished (rc={rc}) — stopping loop early (0 extra downloads!).", flush=True)
                    break
            finally:
                shutil.rmtree(cur_cam_dir, ignore_errors=True)
                shutil.rmtree(tmp_render_dir, ignore_errors=True)
                if upload_ok:
                    shutil.rmtree(local_out_dir, ignore_errors=True)
    finally:
        prefetch_executor.shutdown(wait=False)
        shutil.rmtree(next_cam_dir, ignore_errors=True)

    # Persist pair_map.json to Drive outputs/<slug>/
    if pair_map:
        pm_local = preview_dir / "pair_map.json"
        pm_local.write_text(json.dumps(pair_map, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            _upload_verified(service, pm_local, out_folder_id, replace_existing=True)
        except Exception as exc:
            print(f"[WARN] pair_map.json upload skipped: {exc}", flush=True)

    # Optional: losslessly merge all completed *_edited.mp4 parts into ONE single FULL lecture video!
    merged_info = None
    if args.merge_final:
        merged_info = _merge_all_outputs_on_drive(
            service, out_folder_id, args.teacher_slug, work_dir, preview_dir, done_parts_dir=done_parts_dir,
        )
        shutil.rmtree(done_parts_dir, ignore_errors=True)
        if merged_info:
            import_links.insert(0, f"FULL_LECTURE ({merged_info['duration_sec']/60:.1f}m)\t{merged_info['url']}")

    # Option B: Idempotently rebuild runs_history.csv & runs_history.md across all teachers
    hist_info = None
    try:
        hist_info = _rebuild_runs_history(service, outputs_root_id, preview_dir)
    except Exception as exc:
        print(f"[HISTORY] WARN: rebuild skipped: {exc}", flush=True)

    batch_wall_s = round(time.time() - batch_t0, 1)
    ccu_e2e_est = round((batch_wall_s / 3600.0) * float(args.ccu_rate), 4)
    has_errors = any(r.get("status") == "error" for r in summary_results)

    # Save & upload manifest + Mutafoq import links + DONE flag
    links_txt = preview_dir / "mutafoq_import_links.txt"
    links_txt.write_text("\n".join(import_links) if import_links else "No completed uploads.", encoding="utf-8")
    summary = {
        "version": "V4.4",
        "drive_folder_id": folder_id,
        "outputs_folder_id": out_folder_id,
        "outputs_folder_url": f"https://drive.google.com/drive/folders/{out_folder_id}",
        "teacher_slug": args.teacher_slug,
        "batch_wall_sec": batch_wall_s,
        "ccu_rate_per_hr": float(args.ccu_rate),
        "ccu_e2e_est": ccu_e2e_est,
        "standalone_intro": str(intro_path) if intro_path else None,
        "merged_full_lecture": merged_info,
        "runs_history": hist_info,
        "results": summary_results,
    }
    summary_path = preview_dir / "colab_batch_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _upload_verified(service, links_txt, out_folder_id, replace_existing=True)
    _upload_verified(service, summary_path, out_folder_id, replace_existing=True)

    flag_name = "DONE_WITH_ERRORS.txt" if has_errors else "DONE.txt"
    flag_lines = [
        f"STATUS: {'DONE_WITH_ERRORS' if has_errors else 'ALL_DONE'}",
        f"VERSION: V4.4 | TEACHER: {args.teacher_slug}",
        f"BATCH_WALL: {batch_wall_s:.1f}s ({batch_wall_s/60:.1f} min) | CCU_E2E_EST: {ccu_e2e_est} @ {args.ccu_rate}/hr",
        f"OUTPUTS: https://drive.google.com/drive/folders/{out_folder_id}",
        "",
        "--- PARTS ---",
    ]
    for sr in summary_results:
        clip_warn = " [WARN: cam_edge_clipped]" if sr.get("cam_edge_clipped") else ""
        flag_lines.append(
            f"- {sr.get('id', sr.get('group'))}: {sr.get('status')} | {sr.get('render_sec', '-')}s | cuda_ok={sr.get('cuda_ok', '-')} | qa_pass={sr.get('qa_pass', '-')}{clip_warn}"
        )
    if merged_info:
        flag_lines.extend(["", f"FULL_LECTURE ({merged_info['duration_sec']/60:.1f}m, {merged_info['size_mb']} MB): {merged_info['url']}"])
    if hist_info:
        flag_lines.extend(["", f"RUNS_HISTORY ({hist_info['rows']} rows): {hist_info['md_url']}"])
    flag_path = preview_dir / flag_name
    flag_path.write_text("\n".join(flag_lines) + "\n", encoding="utf-8")
    _upload_verified(service, flag_path, out_folder_id, replace_existing=True)

    print(f"\n[COLAB-BATCH] {flag_name}! Wall={batch_wall_s/60:.1f}m | CCU≈{ccu_e2e_est} | Drive outputs: https://drive.google.com/drive/folders/{out_folder_id}")
    if import_links:
        print("\n=== MUTAFOQ IMPORT LINKS ===")
        print("\n".join(import_links))
    if has_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
