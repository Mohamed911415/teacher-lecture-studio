"""Render V3 Single Punch-Out Frame overlays (frame_ch{i}.png with real transparent alpha cutouts
for webcam & tablet), dynamic chapter typography inside custom Nano Banana / Figma plates,
and teacher Intro/Outro PNGs via headless Chrome — zero 4x PNG re-decoding, zero alphamerge!"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


def resolve_chrome() -> str:
    env_bin = os.environ.get("CHROME_BIN", "").strip()
    if env_bin and pathlib.Path(env_bin).exists():
        return env_bin
    for cand in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(cand)
        if found:
            return found
    win_default = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    return win_default


def _resolve_font_dirs() -> Tuple[pathlib.Path, pathlib.Path]:
    script_dir = pathlib.Path(__file__).resolve().parent
    roots: List[pathlib.Path] = []
    env_root = os.environ.get("THMANYAH_FONT_ROOT", "").strip()
    if env_root:
        roots.append(pathlib.Path(env_root))
    roots.extend([
        script_dir.parent / "assets" / "fonts" / "thmanyah",
        pathlib.Path("/content/drive/MyDrive/Mutafoq_Lecture_Studio/fonts/thmanyah"),
        pathlib.Path(r"D:\gemini\assets\fonts\thmanyah"),
    ])
    for root in roots:
        sans_a = root / "fonts" / "thmanyah-sans" / "woff2"
        serif_a = root / "fonts" / "thmanyah-serif-display" / "woff2"
        if sans_a.exists() or serif_a.exists():
            return sans_a, serif_a
        sans_b = root / "thmanyah-sans" / "woff2"
        serif_b = root / "thmanyah-serif-display" / "woff2"
        if sans_b.exists() or serif_b.exists():
            return sans_b, serif_b
    fallback_root = roots[-1]
    return (
        fallback_root / "fonts" / "thmanyah-sans" / "woff2",
        fallback_root / "fonts" / "thmanyah-serif-display" / "woff2",
    )


CHROME_DEFAULT = resolve_chrome()
FONT_DIR, SERIF_FONT_DIR = _resolve_font_dirs()

# Single Source of Truth default geometry (1920x1080)
CANVAS_W = 1920
CANVAS_H = 1080
CAM_BOX = {"x": 22, "y": 20, "w": 382, "h": 242, "r": 18}
TAB_BOX = {"x": 426, "y": 20, "w": 1472, "h": 1034, "r": 18}
TEXT_SLOT_DEFAULT = {"x": 22, "y": 366, "w": 382, "h": 686}
PROGRESS_RAIL_DEFAULT = {"x": 0, "y": 1074, "w": 1920, "h": 6, "color": "#38BDF8"}


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def get_layout_boxes(cfg: Dict[str, Any], pdf_warm: bool = False) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, Any], str]:
    """Return (cam_box, tab_box, text_slot, progress_rail, tab_bg_hex) from design_pack or defaults."""
    dp = cfg.get("design_pack") or {}
    theme = cfg.get("theme") or {}
    cam_box = dict(CAM_BOX)
    tab_box = dict(TAB_BOX)
    text_slot = dict(TEXT_SLOT_DEFAULT)
    prog_rail = dict(PROGRESS_RAIL_DEFAULT)
    prog_rail["color"] = theme.get("accent", "#38BDF8")

    if isinstance(dp.get("cam_box"), dict):
        for k in ("x", "y", "w", "h", "r"):
            if k in dp["cam_box"]:
                cam_box[k] = int(dp["cam_box"][k])
    if isinstance(dp.get("tab_box"), dict):
        for k in ("x", "y", "w", "h", "r"):
            if k in dp["tab_box"]:
                tab_box[k] = int(dp["tab_box"][k])
    if isinstance(dp.get("text_slot"), dict):
        for k in ("x", "y", "w", "h"):
            if k in dp["text_slot"]:
                text_slot[k] = int(dp["text_slot"][k])
    if isinstance(dp.get("progress_rail"), dict):
        for k in ("x", "y", "w", "h"):
            if k in dp["progress_rail"]:
                prog_rail[k] = int(dp["progress_rail"][k])
        if dp["progress_rail"].get("color"):
            prog_rail["color"] = str(dp["progress_rail"]["color"])

    # Ensure even cutout widths/heights for crisp YUV420p alignment
    cam_box["w"] = max(2, (cam_box["w"] // 2) * 2)
    cam_box["h"] = max(2, (cam_box["h"] // 2) * 2)
    tab_box["w"] = max(2, (tab_box["w"] // 2) * 2)
    tab_box["h"] = max(2, (tab_box["h"] // 2) * 2)

    tab_bg = str(dp.get("tab_bg") or ("#F3EFE6" if pdf_warm else theme.get("board_bg", "#090E1A")))
    return cam_box, tab_box, text_slot, prog_rail, tab_bg


def _font_css() -> Tuple[str, bool]:
    sans_dir, serif_dir = _resolve_font_dirs()
    faces = []
    sans_weights = [
        ("thmanyah-sans-Light.woff2", 300),
        ("thmanyah-sans-Regular.woff2", 400),
        ("thmanyah-sans-Medium.woff2", 500),
        ("thmanyah-sans-Bold.woff2", 700),
        ("thmanyah-sans-Black.woff2", 900),
    ]
    for fname, w in sans_weights:
        p = sans_dir / fname
        if p.exists():
            faces.append(
                f"@font-face {{ font-family: 'Thmanyah'; src: url('{p.as_uri()}') format('woff2'); font-weight: {w}; }}"
            )
    serif_weights = [
        ("thmanyah-serif-display-Light.woff2", 300),
        ("thmanyah-serif-display-Regular.woff2", 400),
        ("thmanyah-serif-display-Medium.woff2", 500),
        ("thmanyah-serif-display-Bold.woff2", 700),
        ("thmanyah-serif-display-Black.woff2", 900),
    ]
    for fname, w in serif_weights:
        p = serif_dir / fname
        if p.exists():
            faces.append(
                f"@font-face {{ font-family: 'Thmanyah Serif Display'; src: url('{p.as_uri()}') format('woff2'); font-weight: {w}; }}"
            )
    return "\n".join(faces), len(faces) > 0


def _teacher_logo_html(cfg: Dict[str, Any], size: int = 46, stacked: bool = False) -> str:
    theme = cfg.get("theme", {})
    dp = cfg.get("design_pack", {})
    accent = _esc(theme.get("accent", "#38BDF8"))
    accent2 = _esc(theme.get("accent2", "#FBBF24"))
    brand_raw = cfg.get("brand_name") or cfg.get("teacher_name") or "منصة المدرس"
    sub_raw = f"{cfg.get('teacher_name', '')} • {cfg.get('subject', '')}".strip(" •")
    brand = _esc(brand_raw)
    sub = _esc(sub_raw)
    logo_path = cfg.get("logo_path") or ""
    has_logo = bool(logo_path and pathlib.Path(logo_path).exists())
    is_svg = has_logo and pathlib.Path(logo_path).suffix.lower() == ".svg"
    hide_brand_txt = bool(dp.get("hide_brand_text_with_logo", is_svg))

    if has_logo:
        uri = pathlib.Path(logo_path).as_uri()
        pad = "2px 4px" if hide_brand_txt else "4px 8px"
        max_w = int(size * (4.1 if stacked else 2.8))
        icon = (
            f'<img src="{uri}" style="height:{size}px;width:auto;max-width:{max_w}px;'
            f'flex-shrink:0;object-fit:contain;border-radius:8px;padding:{pad};"/>'
        )
    else:
        raw_t = (cfg.get("teacher_name") or brand_raw).strip()
        for pfx in ("أ.", "د.", "م.", "أ/", "د/", "م/", "مستر ", "الأستاذ "):
            if raw_t.startswith(pfx):
                raw_t = raw_t[len(pfx):].strip()
        initial = _esc(raw_t[:1] or brand_raw[:1] or "م")
        icon = f"""
        <svg width="{size}" height="{size}" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
          <defs>
            <linearGradient id="tlGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="{accent}"/>
              <stop offset="100%" stop-color="{accent2}"/>
            </linearGradient>
          </defs>
          <rect width="48" height="48" rx="14" fill="url(#tlGrad)" opacity="0.22"/>
          <rect x="1.5" y="1.5" width="45" height="45" rx="13" fill="none" stroke="{accent}" stroke-width="2" opacity="0.72"/>
          <text x="24" y="31" text-anchor="middle" fill="#FFFFFF" font-family="Thmanyah, sans-serif" font-size="22" font-weight="900">{initial}</text>
        </svg>"""

    if stacked:
        brand_line = "" if (has_logo and hide_brand_txt) else f'<div style="font-size:20px;font-weight:900;color:#F8FAFC;margin-top:6px;">{brand}</div>'
        return f"""
        <div style="display:flex;flex-direction:column;align-items:center;text-align:center;direction:rtl;gap:4px;">
          {icon}
          {brand_line}
          <div style="font-size:15px;font-weight:600;color:#CBD5E1;line-height:1.35;">{sub}</div>
        </div>
        """

    if has_logo and hide_brand_txt:
        return f"""
        <div style="display:flex;align-items:center;gap:12px;direction:rtl;min-width:0;">
          {icon}
          <div style="font-size:15px;font-weight:600;color:#CBD5E1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;border-right:1.5px solid rgba(255,255,255,0.2);padding-right:12px;">{sub}</div>
        </div>
        """

    return f"""
    <div style="display:flex;align-items:center;gap:12px;direction:rtl;min-width:0;">
      {icon}
      <div style="line-height:1.22;min-width:0;overflow:hidden;">
        <div style="font-size:21px;font-weight:900;color:#F8FAFC;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{brand}</div>
        <div style="font-size:16px;font-weight:500;color:#94A3B8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{sub}</div>
      </div>
    </div>
    """


def _chrome_shot(
    html_text: str,
    html_path: pathlib.Path,
    png_path: pathlib.Path,
    w: int = CANVAS_W,
    h: int = CANVAS_H,
    transparent: bool = False,
    chrome_exe: str = CHROME_DEFAULT,
) -> None:
    html_path.write_text(html_text, encoding="utf-8")
    cmd = [
        chrome_exe,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        f"--window-size={w},{h}",
        "--allow-file-access-from-files",
    ]
    if sys.platform != "win32":
        cmd.extend(["--no-sandbox", "--disable-dev-shm-usage"])
    if transparent:
        cmd.append("--default-background-color=00000000")
    cmd.extend([f"--screenshot={png_path}", html_path.as_uri()])
    res = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not png_path.exists():
        raise RuntimeError(f"Chrome screenshot failed (rc={res.returncode}) for {png_path.name}: {(res.stderr or res.stdout)[-400:]}")


def _chapters_list_html(
    chapters: List[Dict[str, Any]],
    active_idx: int,
    accent: str,
    compact: bool = False,
) -> str:
    max_show = 5 if compact else 6
    start_i = max(0, min(active_idx - 2, len(chapters) - max_show))
    visible = list(enumerate(chapters))[start_i : start_i + max_show]
    items = []
    fs = "15px" if compact else "17px"
    bsz = "22px" if compact else "28px"
    pad = "5px 7px" if compact else "7px 9px"
    for idx, ch in visible:
        num_bg = "rgba(255,255,255,0.09)"
        num_fg = "#CBD5E1"
        txt_fg = "#A6BDB9" if compact else "#94A3B8"
        fw = "500"
        badge = str(idx + 1)
        row_bg = "transparent"
        border = "1px solid transparent"
        if idx < active_idx:
            num_bg = "rgba(112,216,197,0.18)"
            num_fg = accent
            txt_fg = "#CBD5E1" if compact else "#94A3B8"
            badge = "✓"
        elif idx == active_idx:
            num_bg = accent
            num_fg = "#062320"
            txt_fg = "#FFFFFF"
            fw = "800"
            row_bg = f"{accent}22"
            border = f"1px solid {accent}55"
        items.append(
            f'<div style="display:flex;align-items:center;gap:8px;font-size:{fs};font-weight:{fw};color:{txt_fg};'
            f'padding:{pad};border-radius:8px;background:{row_bg};border:{border};">'
            f'<span style="width:{bsz};height:{bsz};border-radius:6px;display:inline-flex;align-items:center;'
            f'justify-content:center;font-size:12px;font-weight:900;background:{num_bg};color:{num_fg};flex-shrink:0;">{badge}</span>'
            f'<span dir="auto" style="flex:1;min-width:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;'
            f'overflow:hidden;line-height:1.22;text-align:start;">{_esc(ch.get("title", ""))}</span>'
            f'</div>'
        )
    return "".join(items)


def _bidi_title_html(text: str) -> str:
    """Split mixed 'Unit 1: مراجعة الكلمات' titles into clean LTR badge + RTL headline to prevent bidi colon bugs."""
    raw = str(text or "").strip()
    if ":" in raw:
        left, right = [p.strip() for p in raw.split(":", 1)]
        has_l_en = bool(re.search(r"[A-Za-z]", left))
        has_r_ar = bool(re.search(r"[\u0600-\u06FF]", right))
        has_l_ar = bool(re.search(r"[\u0600-\u06FF]", left))
        has_r_en = bool(re.search(r"[A-Za-z]", right))
        if (has_l_en and not has_l_ar and has_r_ar) or (has_l_ar and not has_l_en and has_r_en):
            en_part, ar_part = (left, right) if has_l_en else (right, left)
            return (
                f'<span dir="ltr" style="display:block;font-size:15px;font-weight:800;letter-spacing:0.04em;'
                f'color:#D6C29F;text-align:right;margin-bottom:2px;font-family:\'Thmanyah\',sans-serif;">{_esc(en_part)}</span>'
                f'<span dir="rtl" style="display:block;text-align:right;">{_esc(ar_part)}</span>'
            )
    return f'<span dir="auto" style="display:block;text-align:start;">{_esc(raw)}</span>'


def _render_plate_frame_html(
    cfg: Dict[str, Any],
    plate_path: pathlib.Path,
    cam_box: Dict[str, int],
    tab_box: Dict[str, int],
    text_slot: Dict[str, int],
    prog_rail: Dict[str, Any],
    pdf_warm: bool,
    lesson_title: str,
    lesson_meta: str,
    base_css: str,
    tablet_only: bool,
    chapters: Optional[List[Dict[str, Any]]],
    active_chapter_idx: int,
    defer_chrome_bar: bool = False,
) -> str:
    theme = cfg.get("theme", {})
    defs = cfg.get("defaults", {})
    accent = _esc(theme.get("accent", "#70D8C5"))
    champagne = _esc(theme.get("champagne", "#D6C29F"))
    grade = _esc(cfg.get("grade", ""))
    pinned_label = _esc(defs.get("pinned_label", "الوحدة الحالية"))
    pinned_law = defs.get("pinned_law", "")
    pinned_sub = defs.get("pinned_law_sub", "")

    if chapters and 0 <= active_chapter_idx < len(chapters):
        ch = chapters[active_chapter_idx]
        if ch.get("pinned_law"):
            pinned_law = ch["pinned_law"]
        if ch.get("pinned_law_sub"):
            pinned_sub = ch["pinned_law_sub"]

    cam_hole = ""
    if not tablet_only:
        cam_hole = (
            f'<rect x="{cam_box["x"]}" y="{cam_box["y"]}" width="{cam_box["w"]}" height="{cam_box["h"]}" '
            f'rx="{cam_box["r"]}" ry="{cam_box["r"]}" fill="#000000"/>'
        )
    tab_hole = (
        f'<rect x="{tab_box["x"]}" y="{tab_box["y"]}" width="{tab_box["w"]}" height="{tab_box["h"]}" '
        f'rx="{tab_box["r"]}" ry="{tab_box["r"]}" fill="#000000"/>'
    )
    prog_hole = "" if defer_chrome_bar else (
        f'<rect x="{int(prog_rail["x"])}" y="{int(prog_rail["y"])}" '
        f'width="{int(prog_rail["w"])}" height="{int(prog_rail["h"])}" rx="4" ry="4" fill="#000000"/>'
    )
    warm_glaze = ""
    if pdf_warm:
        warm_glaze = (
            f'<rect x="{tab_box["x"]}" y="{tab_box["y"]}" width="{tab_box["w"]}" height="{tab_box["h"]}" '
            f'rx="{tab_box["r"]}" ry="{tab_box["r"]}" fill="rgba(235,220,175,0.07)"/>'
        )

    if chapters and not defer_chrome_bar:
        active_title = _esc(chapters[active_chapter_idx].get("title", "")) if 0 <= active_chapter_idx < len(chapters) else ""
        mid_html = f"""
        <div style="margin-top:8px;border-top:1px solid rgba(214,194,159,0.28);padding-top:8px;">
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:13px;font-weight:700;color:{champagne};margin-bottom:5px;font-family:'Thmanyah Serif Display','Thmanyah',sans-serif;">
            <span>فصول الحصة</span>
            <span dir="ltr" style="color:{accent};font-weight:900;font-family:'Thmanyah',sans-serif;">{active_chapter_idx + 1} / {len(chapters)}</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            {_chapters_list_html(chapters, active_chapter_idx, accent, compact=True)}
          </div>
        </div>
        """
        meta_block = f'<div dir="auto" style="font-size:13px;font-weight:700;color:{accent};margin-top:4px;line-height:1.3;max-height:36px;overflow:hidden;">{active_title}</div>'
    elif pinned_law:
        sub_div = f'<div dir="auto" style="font-size:12px;color:#CBD5E1;margin-top:4px;">{_esc(pinned_sub)}</div>' if pinned_sub else ""
        mid_html = f"""
        <div style="margin-top:12px;background:rgba(0,0,0,0.22);border:1px solid rgba(214,194,159,0.32);border-radius:12px;padding:11px 10px;text-align:center;">
          <div style="font-size:13px;font-weight:700;color:{champagne};font-family:'Thmanyah Serif Display','Thmanyah',sans-serif;">{pinned_label}</div>
          <div dir="auto" style="font-size:16px;font-weight:800;color:#FFFFFF;margin-top:5px;line-height:1.35;">{_esc(pinned_law)}</div>
          {sub_div}
        </div>
        """
        meta_block = f'<div style="font-size:13px;font-weight:500;color:#CBD5E1;margin-top:5px;line-height:1.4;">{_esc(lesson_meta)}</div>'
    else:
        mid_html = ""
        meta_block = f'<div style="font-size:14px;font-weight:500;color:#CBD5E1;margin-top:6px;line-height:1.4;">{_esc(lesson_meta)}</div>'

    dp = cfg.get("design_pack") or {}
    if dp.get("checklist_mode") == "horizontal_strikethrough":
        logo_path = cfg.get("logo_path") or ""
        logo_size = int(dp.get("logo_size") or 62)
        logo_html = ""
        if logo_path and pathlib.Path(logo_path).exists():
            logo_html = (
                f'<img src="{pathlib.Path(logo_path).as_uri()}" '
                f'style="height:{logo_size}px;width:auto;max-width:{int(logo_size * 2.8)}px;object-fit:contain;flex-shrink:0;"/>'
            )
        t_name = _esc(cfg.get("teacher_name", ""))
        t_sub = _esc(f"{cfg.get('grade', '')} • {cfg.get('subject', '')}".strip(" •"))
        cam_badge = "" if tablet_only else f"""
        <div style="position:absolute;left:{cam_box['x'] + 16}px;top:{cam_box['y'] + cam_box['h'] - 92}px;
             width:{cam_box['w'] - 32}px;height:78px;border-radius:14px;padding:8px 14px;
             background:rgba(12,24,22,0.84);border:1px solid rgba(214,194,159,0.48);
             display:flex;align-items:center;justify-content:space-between;gap:10px;direction:rtl;">
          <div style="min-width:0;overflow:hidden;">
            <div style="font-family:'Thmanyah Serif Display','Thmanyah',sans-serif;font-size:20px;font-weight:900;color:#FFFFFF;line-height:1.15;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{t_name}</div>
            <div style="font-size:13px;font-weight:600;color:{champagne};margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{t_sub}</div>
          </div>
          {logo_html}
        </div>"""

        if chapters and not defer_chrome_bar:
            max_show = 5
            start_i = max(0, min(active_chapter_idx - 2, len(chapters) - max_show))
            visible = list(enumerate(chapters))[start_i : start_i + max_show]
            pills = []
            for idx, ch in visible:
                if idx < active_chapter_idx:
                    bg, bd, fg, fw = "rgba(112,216,197,0.07)", "rgba(112,216,197,0.20)", "#8CA39E", "600"
                    bbg, bfg, btxt = "rgba(112,216,197,0.22)", accent, "✓"
                    deco = f"text-decoration:line-through;text-decoration-color:{accent};text-decoration-thickness:2px;"
                elif idx == active_chapter_idx:
                    bg, bd, fg, fw = "rgba(112,216,197,0.18)", f"1.5px solid {accent}", "#FFFFFF", "800"
                    bbg, bfg, btxt = accent, "#062320", str(idx + 1)
                    deco = ""
                else:
                    bg, bd, fg, fw = "rgba(255,255,255,0.03)", "1px solid rgba(255,255,255,0.10)", "#7E8D89", "500"
                    bbg, bfg, btxt = "rgba(255,255,255,0.08)", "#7E8D89", str(idx + 1)
                bd_css = bd if bd.startswith("1") else f"1px solid {bd}"
                pills.append(
                    f'<div style="display:flex;align-items:center;gap:7px;padding:7px 11px;border-radius:10px;'
                    f'background:{bg};border:{bd_css};font-size:15px;font-weight:{fw};color:{fg};'
                    f'flex:1;min-width:0;justify-content:center;">'
                    f'<span style="width:21px;height:21px;border-radius:6px;display:inline-flex;align-items:center;'
                    f'justify-content:center;font-size:12px;font-weight:900;background:{bbg};color:{bfg};flex-shrink:0;">{btxt}</span>'
                    f'<span dir="auto" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;{deco}">{_esc(ch.get("title", ""))}</span>'
                    f'</div>'
                )
            counter_html = f'<div dir="ltr" style="font-size:13px;font-weight:800;color:{accent};background:rgba(112,216,197,0.12);border:1px solid rgba(112,216,197,0.35);padding:2px 10px;border-radius:999px;">{active_chapter_idx + 1} / {len(chapters)}</div>'
            body_html = f'<div style="display:flex;align-items:center;justify-content:space-between;gap:9px;">{"".join(pills)}</div>'
        else:
            counter_html = f'<div style="font-size:13px;font-weight:700;color:{accent};">{grade}</div>'
            body_html = (
                f'<div style="display:flex;align-items:center;justify-content:center;gap:14px;'
                f'background:rgba(112,216,197,0.09);border:1px solid rgba(112,216,197,0.28);border-radius:10px;padding:8px 16px;">'
                f'<span dir="auto" style="font-size:18px;font-weight:800;color:#FFFFFF;">{_esc(lesson_title)}</span>'
                f'<span style="color:rgba(214,194,159,0.45);">•</span>'
                f'<span dir="auto" style="font-size:15px;font-weight:600;color:{champagne};">{_esc(lesson_meta or pinned_law)}</span>'
                f'</div>'
            )

        return f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8"><style>{base_css}
        html,body {{ width:{CANVAS_W}px; height:{CANVAS_H}px; background:transparent; overflow:hidden; }}
        .stage {{ position:relative; width:{CANVAS_W}px; height:{CANVAS_H}px; background:transparent; }}
        .chk-slot {{
          position:absolute; left:{text_slot['x']}px; top:{text_slot['y']}px;
          width:{text_slot['w']}px; height:{text_slot['h']}px;
          padding:10px 22px 18px 22px; display:flex; flex-direction:column; justify-content:space-between;
          direction:rtl; overflow:hidden;
        }}
        </style></head><body><div class="stage">
          <svg width="{CANVAS_W}" height="{CANVAS_H}" viewBox="0 0 {CANVAS_W} {CANVAS_H}" xmlns="http://www.w3.org/2000/svg"
               style="position:absolute;left:0;top:0;">
            <defs>
              <mask id="cutout">
                <rect x="0" y="0" width="{CANVAS_W}" height="{CANVAS_H}" fill="#FFFFFF"/>
                {cam_hole}
                {tab_hole}
                {prog_hole}
              </mask>
            </defs>
            <image href="{plate_path.as_uri()}" x="0" y="0" width="{CANVAS_W}" height="{CANVAS_H}"
                   preserveAspectRatio="none" mask="url(#cutout)"/>
            {warm_glaze}
          </svg>
          {cam_badge}
          {"" if defer_chrome_bar else f'''<div class="chk-slot">
            <div style="display:flex;align-items:center;justify-content:space-between;line-height:1;">
              <div style="display:flex;align-items:center;gap:9px;">
                <span style="font-family:'Thmanyah Serif Display','Thmanyah',sans-serif;font-size:15px;font-weight:900;color:{champagne};">خريطة الحصة</span>
                <span style="color:rgba(214,194,159,0.45);font-size:13px;">•</span>
                <span dir="auto" style="font-size:14px;font-weight:700;color:#E2E8F0;">{_esc(pinned_law or lesson_title)}</span>
              </div>
              {counter_html}
            </div>
            {body_html}
          </div>'''}
        </div></body></html>"""

    return f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8"><style>{base_css}
    html,body {{ width:{CANVAS_W}px; height:{CANVAS_H}px; background:transparent; overflow:hidden; }}
    .stage {{ position:relative; width:{CANVAS_W}px; height:{CANVAS_H}px; background:transparent; }}
    .slot {{
      position:absolute; left:{text_slot['x']}px; top:{text_slot['y']}px;
      width:{text_slot['w']}px; height:{text_slot['h']}px;
      padding:12px 12px 10px 12px; display:flex; flex-direction:column; justify-content:space-between;
      direction:rtl; text-align:right; overflow:hidden;
    }}
    .pill {{
      display:inline-block; align-self:flex-start;
      background:rgba(214,194,159,0.14); border:1px solid rgba(214,194,159,0.48);
      color:{champagne}; padding:3px 11px; border-radius:999px; font-size:13px; font-weight:700;
      font-family:'Thmanyah Serif Display','Thmanyah',sans-serif;
    }}
    </style></head><body><div class="stage">
      <svg width="{CANVAS_W}" height="{CANVAS_H}" viewBox="0 0 {CANVAS_W} {CANVAS_H}" xmlns="http://www.w3.org/2000/svg"
           style="position:absolute;left:0;top:0;">
        <defs>
          <mask id="cutout">
            <rect x="0" y="0" width="{CANVAS_W}" height="{CANVAS_H}" fill="#FFFFFF"/>
            {cam_hole}
            {tab_hole}
            {prog_hole}
          </mask>
        </defs>
        <image href="{plate_path.as_uri()}" x="0" y="0" width="{CANVAS_W}" height="{CANVAS_H}"
               preserveAspectRatio="none" mask="url(#cutout)"/>
        {warm_glaze}
      </svg>
      <div class="slot">
        <div>
          <div class="pill">{grade}</div>
          <div style="font-size:20px;font-weight:900;color:#FFFFFF;line-height:1.25;margin-top:8px;
               font-family:'Thmanyah Serif Display','Thmanyah',sans-serif;">{_bidi_title_html(lesson_title)}</div>
          {meta_block}
          {mid_html}
        </div>
        <div style="border-top:1px solid rgba(214,194,159,0.28);padding-top:8px;">
          {_teacher_logo_html(cfg, size=58, stacked=True)}
        </div>
      </div>
    </div></body></html>"""


def _render_fallback_frame_html(
    cfg: Dict[str, Any],
    cam_box: Dict[str, int],
    tab_box: Dict[str, int],
    lesson_title: str,
    lesson_meta: str,
    base_css: str,
    tablet_only: bool,
    chapters: Optional[List[Dict[str, Any]]],
    active_chapter_idx: int,
    defer_chrome_bar: bool = False,
) -> str:
    """Built-in Bento fallback — ALSO outputs a Single Punch-Out transparent-cutout frame_ch{i}.png!"""
    theme = cfg.get("theme", {})
    defs = cfg.get("defaults", {})
    accent = _esc(theme.get("accent", "#38BDF8"))
    accent2 = _esc(theme.get("accent2", "#FBBF24"))
    bg_dark = _esc(theme.get("bg_dark", "#070B14"))
    bg_mid = _esc(theme.get("bg_mid", "#0D1528"))
    frame_style = theme.get("frame_style", "brackets")
    grade = _esc(cfg.get("grade", ""))
    subject = _esc(cfg.get("subject", ""))
    pinned_label = _esc(defs.get("pinned_label", "الوحدة / الفكرة"))
    pinned_law = defs.get("pinned_law", "")
    pinned_sub = defs.get("pinned_law_sub", "")

    if chapters and 0 <= active_chapter_idx < len(chapters):
        ch = chapters[active_chapter_idx]
        if ch.get("pinned_law"):
            pinned_law = ch["pinned_law"]
        if ch.get("pinned_law_sub"):
            pinned_sub = ch["pinned_law_sub"]

    cam_hole = ""
    cam_rim = ""
    if not tablet_only:
        cam_hole = (
            f'<rect x="{cam_box["x"]}" y="{cam_box["y"]}" width="{cam_box["w"]}" height="{cam_box["h"]}" '
            f'rx="{cam_box["r"]}" ry="{cam_box["r"]}" fill="#000000"/>'
        )
        if frame_style == "glow":
            cam_rim = (
                f'<div style="position:absolute;left:{cam_box["x"]}px;top:{cam_box["y"]}px;width:{cam_box["w"]}px;height:{cam_box["h"]}px;'
                f'border-radius:{cam_box["r"]}px;border:2.5px solid {accent}99;pointer-events:none;"></div>'
            )
        else:
            cam_rim = (
                f'<div style="position:absolute;left:{cam_box["x"]}px;top:{cam_box["y"]}px;width:{cam_box["w"]}px;height:{cam_box["h"]}px;'
                f'border-radius:{cam_box["r"]}px;border:1.5px solid rgba(255,255,255,0.22);pointer-events:none;"></div>'
                f'<div style="position:absolute;left:{cam_box["x"]-5}px;top:{cam_box["y"]-5}px;width:40px;height:40px;'
                f'border-top:4px solid {accent};border-left:4px solid {accent};border-top-left-radius:18px;"></div>'
                f'<div style="position:absolute;left:{cam_box["x"]+cam_box["w"]-35}px;top:{cam_box["y"]+cam_box["h"]-35}px;width:40px;height:40px;'
                f'border-bottom:4px solid {accent2};border-right:4px solid {accent2};border-bottom-right-radius:18px;"></div>'
            )

    ribbon_top = cam_box["y"] + cam_box["h"] + 16
    cards_top = ribbon_top + (0 if tablet_only else 84)
    cards_h = CANVAS_H - 28 - cards_top

    pinned_html = ""
    if pinned_law:
        sub_div = f'<div style="font-size:16px;color:#CBD5E1;margin-top:6px;direction:ltr;unicode-bidi:isolate;">{_esc(pinned_sub)}</div>' if pinned_sub else ""
        pinned_html = f"""
        <div style="background:linear-gradient(160deg,{accent}1D 0%,rgba(15,23,42,0.88) 100%);
             border:1.5px solid {accent}5A;border-radius:18px;padding:16px;direction:rtl;text-align:right;">
          <div style="font-size:15px;font-weight:800;color:{accent};">{pinned_label}</div>
          <div style="direction:ltr;unicode-bidi:isolate;text-align:center;font-size:22px;font-weight:900;color:#FFFFFF;
               background:rgba(7,11,20,0.72);border-radius:12px;padding:10px 8px;margin-top:8px;">{_esc(pinned_law)}</div>
          {sub_div}
        </div>"""

    if chapters and not defer_chrome_bar:
        lower_card = f"""
        <div style="flex:1;border-radius:18px;padding:18px;background:rgba(15,23,42,0.78);
             border:1px solid rgba(148,163,184,0.16);display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div style="font-size:16px;font-weight:800;color:#CBD5E1;margin-bottom:8px;">خريطة الحصة • {grade}</div>
            <div style="display:flex;flex-direction:column;gap:6px;">{_chapters_list_html(chapters, active_chapter_idx, accent, compact=False)}</div>
          </div>
          <div style="border-top:1px solid rgba(148,163,184,0.16);padding-top:10px;display:flex;justify-content:space-between;font-size:15px;color:#CBD5E1;">
            <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:215px;">{_esc(lesson_title)}</span>
            <span style="color:{accent2};font-weight:900;">{active_chapter_idx + 1} / {len(chapters)}</span>
          </div>
        </div>"""
    else:
        lower_card = f"""
        <div style="flex:1;border-radius:18px;padding:22px;background:rgba(15,23,42,0.86);
             border:1px solid rgba(148,163,184,0.18);display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div style="display:inline-block;background:{accent}22;border:1.5px solid {accent}60;color:{accent};padding:5px 14px;border-radius:999px;font-size:15px;font-weight:800;">{grade or subject}</div>
            <div style="font-size:30px;font-weight:900;color:#FFFFFF;line-height:1.3;margin-top:18px;">{_esc(lesson_title)}</div>
            <div style="font-size:18px;color:#CBD5E1;margin-top:10px;line-height:1.45;">{_esc(lesson_meta)}</div>
          </div>
          <div style="font-size:18px;font-weight:800;color:#F8FAFC;">{subject}</div>
        </div>"""

    ribbon_html = "" if tablet_only else f"""
    <div style="position:absolute;left:{cam_box['x']}px;top:{ribbon_top}px;width:{cam_box['w']}px;
         padding:12px 14px;border-radius:14px;background:rgba(15,23,42,0.88);
         border:1px solid rgba(148,163,184,0.18);display:flex;align-items:center;justify-content:space-between;">
      {_teacher_logo_html(cfg, size=42)}
      <div style="width:9px;height:9px;border-radius:50%;background:{accent};flex-shrink:0;"></div>
    </div>"""

    return f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8"><style>{base_css}
    html,body {{ width:{CANVAS_W}px; height:{CANVAS_H}px; background:transparent; overflow:hidden; }}
    .stage {{ position:relative; width:{CANVAS_W}px; height:{CANVAS_H}px; background:transparent; }}
    </style></head><body><div class="stage">
      <svg width="{CANVAS_W}" height="{CANVAS_H}" viewBox="0 0 {CANVAS_W} {CANVAS_H}" xmlns="http://www.w3.org/2000/svg"
           style="position:absolute;left:0;top:0;">
        <defs>
          <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="{bg_dark}"/>
            <stop offset="55%" stop-color="{bg_mid}"/>
            <stop offset="100%" stop-color="{bg_dark}"/>
          </linearGradient>
          <mask id="cutout">
            <rect x="0" y="0" width="{CANVAS_W}" height="{CANVAS_H}" fill="#FFFFFF"/>
            {cam_hole}
            <rect x="{tab_box['x']}" y="{tab_box['y']}" width="{tab_box['w']}" height="{tab_box['h']}"
                  rx="{tab_box['r']}" ry="{tab_box['r']}" fill="#000000"/>
          </mask>
        </defs>
        <rect x="0" y="0" width="{CANVAS_W}" height="{CANVAS_H}" fill="url(#bgGrad)" mask="url(#cutout)"/>
      </svg>
      {cam_rim}
      <div style="position:absolute;left:{tab_box['x']}px;top:{tab_box['y']}px;width:{tab_box['w']}px;height:{tab_box['h']}px;
           border-radius:{tab_box['r']}px;border:1.5px solid rgba(148,163,184,0.24);"></div>
      {ribbon_html}
      <div style="position:absolute;left:{cam_box['x']}px;top:{cards_top}px;width:{cam_box['w']}px;height:{cards_h}px;
           display:flex;flex-direction:column;gap:14px;">
        {pinned_html}
        {lower_card}
      </div>
    </div></body></html>"""


def render_assets(
    cfg: Dict[str, Any],
    lesson_title: str,
    lesson_meta: str,
    out_dir: pathlib.Path,
    tablet_only: bool = False,
    pdf_warm: bool = False,
    chapters: Optional[List[Dict[str, Any]]] = None,
    chrome_exe: str = "",
    render_intro_outro: bool = True,
    max_workers: Optional[int] = None,
    defer_chrome_bar: bool = False,
) -> Dict[str, Any]:
    chrome_exe = chrome_exe or resolve_chrome()
    if not chrome_exe or not pathlib.Path(chrome_exe).exists():
        raise FileNotFoundError(f"Chrome/Chromium executable not found at: {chrome_exe}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cam_box, tab_box, text_slot, prog_rail, tab_bg = get_layout_boxes(cfg, pdf_warm=pdf_warm)
    dp = cfg.get("design_pack") or {}
    plate_str = dp.get("plate_path") or ""
    plate_path = pathlib.Path(plate_str) if (plate_str and pathlib.Path(plate_str).exists()) else None

    theme = cfg.get("theme", {})
    accent = _esc(theme.get("accent", "#38BDF8"))
    accent2 = _esc(theme.get("accent2", "#FBBF24"))
    bg_dark = _esc(theme.get("bg_dark", "#070B14"))
    bg_mid = _esc(theme.get("bg_mid", "#0D1528"))
    font_css, has_thmanyah = _font_css()
    if not has_thmanyah:
        s_dir, _ = _resolve_font_dirs()
        print(f"[WARN] Thmanyah fonts not found in {s_dir}; falling back to system sans-serif.")

    base_css = f"""
    {font_css}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    html,body {{ width:{CANVAS_W}px; height:{CANVAS_H}px; overflow:hidden;
      font-family:'Thmanyah','Segoe UI',system-ui,sans-serif; -webkit-font-smoothing:antialiased; }}
    """

    n_frames = len(chapters) if chapters else 1
    frame_jobs: List[Tuple[int, str, pathlib.Path, pathlib.Path]] = []
    for ch_idx in range(n_frames):
        if plate_path is not None:
            f_html = _render_plate_frame_html(
                cfg, plate_path, cam_box, tab_box, text_slot, prog_rail, pdf_warm,
                lesson_title, lesson_meta, base_css, tablet_only, chapters, ch_idx,
                defer_chrome_bar=defer_chrome_bar,
            )
        else:
            f_html = _render_fallback_frame_html(
                cfg, cam_box, tab_box, lesson_title, lesson_meta, base_css, tablet_only, chapters, ch_idx,
                defer_chrome_bar=defer_chrome_bar,
            )
        frame_jobs.append((ch_idx, f_html, out_dir / f"frame_ch{ch_idx}.html", out_dir / f"frame_ch{ch_idx}.png"))

    def _run_job(job: Tuple[int, str, pathlib.Path, pathlib.Path]) -> pathlib.Path:
        _, h_txt, h_path, p_path = job
        _chrome_shot(h_txt, h_path, p_path, transparent=True, chrome_exe=chrome_exe)
        return p_path

    # Render progress-bar sprites via Pillow (2 ms, 0 Chromium instances!) with Chrome fallback
    extra_jobs: List[Tuple[str, str, pathlib.Path, pathlib.Path, bool, int, int]] = []
    pw_e = max(2, (int(prog_rail["w"]) // 2) * 2)
    ph_e = max(2, (int(prog_rail["h"]) // 2) * 2)
    p_col = _esc(prog_rail.get("color", "#70D8C5"))
    pillow_pbar: Dict[str, pathlib.Path] = {}
    try:
        from PIL import Image as _PILImage

        for nm, hx in (("pbar_fill", str(prog_rail.get("color", "#70D8C5"))), ("pbar_cover", "#4A4535")):
            out_p = out_dir / f"{nm}.png"
            _PILImage.new("RGB", (pw_e, ph_e), hx).save(out_p, format="PNG")
            pillow_pbar[nm] = out_p
    except Exception:
        extra_jobs.append((
            "pbar_fill",
            f'<!doctype html><html><head><meta charset="utf-8"><style>*{{margin:0;padding:0;}}html,body{{width:{pw_e}px;height:{ph_e}px;background:{p_col};overflow:hidden;}}</style></head><body></body></html>',
            out_dir / "pbar_fill.html", out_dir / "pbar_fill.png", False, pw_e, ph_e,
        ))
        extra_jobs.append((
            "pbar_cover",
            f'<!doctype html><html><head><meta charset="utf-8"><style>*{{margin:0;padding:0;}}html,body{{width:{pw_e}px;height:{ph_e}px;background:#4A4535;overflow:hidden;}}</style></head><body></body></html>',
            out_dir / "pbar_cover.html", out_dir / "pbar_cover.png", False, pw_e, ph_e,
        ))
    # Intro Lower-Third Nameplate (shown cleanly at 00:02-00:08 on real intro video!)
    teacher_nm = _esc(cfg.get("teacher_name", ""))
    subj_nm = _esc(cfg.get("subject", ""))
    grd_nm = _esc(cfg.get("grade", ""))
    lt_logo = ""
    lp = cfg.get("logo_path") or ""
    if lp and pathlib.Path(lp).exists():
        lt_logo = f'<img src="{pathlib.Path(lp).as_uri()}" style="height:56px;width:auto;max-width:165px;object-fit:contain;flex-shrink:0;"/>'
    lt_html = f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8"><style>{base_css}
    html,body {{ width:{CANVAS_W}px; height:{CANVAS_H}px; background:transparent; overflow:hidden; }}
    .lt {{
      position:absolute; right:44px; bottom:38px;
      display:flex; align-items:center; gap:20px;
      background:rgba(7,35,32,0.92);
      border:1.5px solid rgba(214,194,159,0.72);
      border-right:6px solid {p_col};
      border-radius:16px; padding:15px 24px 15px 28px;
      box-shadow:0 16px 40px rgba(0,0,0,0.52);
    }}
    .lt-vignette {{
      position:absolute; left:0; right:0; bottom:0; height:180px;
      background:linear-gradient(to top, rgba(4,20,18,0.55), rgba(4,20,18,0));
    }}
    </style></head><body>
      <div class="lt-vignette"></div>
      <div class="lt">
        {lt_logo}
        <div style="border-right:1px solid rgba(214,194,159,0.35);padding-right:18px;line-height:1.28;">
          <div style="font-size:30px;font-weight:900;color:#FFFFFF;font-family:'Thmanyah Serif Display','Thmanyah',sans-serif;">{teacher_nm}</div>
          <div style="font-size:18px;font-weight:600;color:#D6C29F;margin-top:2px;">{grd_nm} • {subj_nm}</div>
        </div>
      </div>
    </body></html>"""
    extra_jobs.append(("intro_lower_third", lt_html, out_dir / "intro_lower_third.html", out_dir / "intro_lower_third.png", True, CANVAS_W, CANVAS_H))

    if render_intro_outro:
        grade = _esc(cfg.get("grade", ""))
        subject = _esc(cfg.get("subject", ""))
        cta = _esc(cfg.get("outro_cta", "تابع باقي دروس المنهج على المنصة"))
        intro_bg = (
            f"url('{plate_path.as_uri()}') center/cover no-repeat" if plate_path
            else f"linear-gradient(145deg, {bg_dark}, {bg_mid})"
        )
        intro_cover = dp.get("intro_cover_png") or ""
        if intro_cover and pathlib.Path(intro_cover).exists():
            intro_html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{base_css}</style></head>
            <body><img src="{pathlib.Path(intro_cover).as_uri()}" style="width:{CANVAS_W}px;height:{CANVAS_H}px;object-fit:cover;"/></body></html>"""
        else:
            intro_html = f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8"><style>{base_css}
            body {{ background:{intro_bg}; display:flex; align-items:center; justify-content:center; color:#FFFFFF; }}
            .card {{ position:relative; width:1280px; padding:76px 88px; border-radius:28px;
                     background:rgba(7,35,32,0.94); border:1.5px solid rgba(214,194,159,0.58);
                     box-shadow:0 36px 90px rgba(0,0,0,0.58); text-align:center; direction:rtl; }}
            .pill {{ display:inline-block; background:rgba(214,194,159,0.16); border:1px solid rgba(214,194,159,0.55);
                     color:#D6C29F; padding:8px 22px; border-radius:999px; font-size:22px; font-weight:700; margin-top:22px;
                     font-family:'Thmanyah Serif Display','Thmanyah',sans-serif; }}
            h1 {{ font-size:66px; font-weight:900; line-height:1.25; margin-top:22px; color:#FFFFFF;
                  font-family:'Thmanyah Serif Display','Thmanyah',sans-serif; }}
            p {{ font-size:28px; font-weight:500; color:#CBD5E1; margin-top:14px; }}
            </style></head><body>
              <div class="card">
                <div style="display:flex;justify-content:center;">{_teacher_logo_html(cfg, size=74)}</div>
                <div class="pill">{grade} • {subject}</div>
                <h1 dir="auto">{_esc(lesson_title)}</h1>
                <p>{_esc(lesson_meta)}</p>
              </div>
            </body></html>"""
        extra_jobs.append(("intro", intro_html, out_dir / "intro.html", out_dir / "intro.png", False, CANVAS_W, CANVAS_H))

        outro_cover = dp.get("outro_cover_png") or ""
        if outro_cover and pathlib.Path(outro_cover).exists():
            outro_html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{base_css}</style></head>
            <body><img src="{pathlib.Path(outro_cover).as_uri()}" style="width:{CANVAS_W}px;height:{CANVAS_H}px;object-fit:cover;"/></body></html>"""
        else:
            outro_html = f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8"><style>{base_css}
            body {{ background:{intro_bg}; display:flex; align-items:center; justify-content:center; color:#FFFFFF; }}
            .card {{ position:relative; width:1240px; padding:80px 84px; border-radius:28px;
                     background:rgba(7,35,32,0.94); border:1.5px solid rgba(214,194,159,0.58);
                     box-shadow:0 36px 90px rgba(0,0,0,0.58); text-align:center; direction:rtl; }}
            h1 {{ font-size:58px; font-weight:900; margin-top:28px; color:#FFFFFF;
                  font-family:'Thmanyah Serif Display','Thmanyah',sans-serif; }}
            p {{ font-size:28px; font-weight:500; color:#CBD5E1; margin-top:16px; }}
            .line {{ width:220px; height:5px; border-radius:99px; margin:28px auto 0 auto;
                     background:linear-gradient(90deg, {accent}, #D6C29F); }}
            </style></head><body>
              <div class="card">
                <div style="display:flex;justify-content:center;">{_teacher_logo_html(cfg, size=76)}</div>
                <h1>أحسنت يا بطل! خلّصنا الحصة</h1>
                <p>{cta}</p>
                <div class="line"></div>
              </div>
            </body></html>"""
        extra_jobs.append(("outro", outro_html, out_dir / "outro.html", out_dir / "outro.png", False, CANVAS_W, CANVAS_H))

    frame_paths: List[pathlib.Path] = [j[3] for j in frame_jobs]
    result: Dict[str, Any] = {
        "frame": frame_paths[0],
        "frames": frame_paths,
        "used_plate": plate_path is not None,
        "cam_box": cam_box,
        "tab_box": tab_box,
        "text_slot": text_slot,
        "progress_rail": prog_rail,
        "tab_bg": tab_bg,
        "has_thmanyah": has_thmanyah,
    }

    result.update(pillow_pbar)
    workers = min(max_workers or 4, max(1, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_job, j) for j in frame_jobs]
        e_futs = {
            name: ex.submit(_chrome_shot, h_txt, h_p, p_p, ew, eh, trans, chrome_exe)
            for name, h_txt, h_p, p_p, trans, ew, eh in extra_jobs
        }
        for f in futs:
            f.result()
        for name, ef in e_futs.items():
            ef.result()
            result[name] = out_dir / f"{name}.png"

    # Idea A (V4.3): Pre-bake opaque RGB plate + tiny cam corner-ring RGBA sprite (2ms via Pillow!)
    # Eliminates 1920x1080 full-canvas yuva420p alpha blending on every frame (22.4x fewer alpha px!).
    try:
        from PIL import Image as _PILImage

        bg_hex = tab_bg.lstrip("#")[:6]
        bg_rgb = tuple(int(bg_hex[j : j + 2], 16) for j in (0, 2, 4)) if len(bg_hex) == 6 else (243, 239, 230)
        frames_opaque: List[pathlib.Path] = []
        cam_rings: List[Optional[pathlib.Path]] = []
        for idx, fp in enumerate(frame_paths):
            with _PILImage.open(fp) as im_rgba:
                rgba = im_rgba.convert("RGBA")
                canvas = _PILImage.new("RGBA", rgba.size, (*bg_rgb, 255))
                opaque = _PILImage.alpha_composite(canvas, rgba).convert("RGB")
                op_p = out_dir / f"frame_opaque_ch{idx}.png"
                opaque.save(op_p, format="PNG")
                frames_opaque.append(op_p)
                if not tablet_only:
                    cx, cy, cw, ch = int(cam_box["x"]), int(cam_box["y"]), int(cam_box["w"]), int(cam_box["h"])
                    ring = rgba.crop((cx, cy, cx + cw, cy + ch))
                    ring_p = out_dir / f"cam_ring_ch{idx}.png"
                    ring.save(ring_p, format="PNG")
                    cam_rings.append(ring_p)
                else:
                    cam_rings.append(None)
        result["frames_opaque"] = frames_opaque
        result["cam_rings"] = cam_rings
    except Exception as exc:
        print(f"[WARN] Idea A opaque plate bake skipped: {exc}")

    return result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lesson-title", required=True)
    ap.add_argument("--lesson-meta", default="")
    ap.add_argument("--chapters", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tablet-only", action="store_true")
    ap.add_argument("--pdf-warm", action="store_true")
    args = ap.parse_args()
    cfg_data = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8-sig"))
    ch_data = json.loads(pathlib.Path(args.chapters).read_text(encoding="utf-8-sig")) if args.chapters else None
    res = render_assets(
        cfg_data, args.lesson_title, args.lesson_meta, pathlib.Path(args.out_dir),
        tablet_only=args.tablet_only, pdf_warm=args.pdf_warm, chapters=ch_data,
    )
    print(json.dumps({k: ([str(x) for x in v] if isinstance(v, list) else (str(v) if isinstance(v, pathlib.Path) else v)) for k, v in res.items()}, ensure_ascii=False, indent=2))
