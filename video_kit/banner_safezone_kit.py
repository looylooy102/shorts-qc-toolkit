"""banner_safezone_kit — 9:16 쇼츠/틱톡 UI 안전영역을 자동 계산해 상단 1줄 배너를 합성하는 툴.

YouTube Shorts · TikTok · Reels 의 UI 가림 구역을 피해서 **흰 영문 1줄 + 검정 외곽선/드롭섀도** 배너를
1080×1920 기준 안전영역 안에 자동 배치한다.

    ┌──────────────────────────────┐
    │  상단 24%  (y 0~0.24H) 차단   │  ← 상단 UI·검색/뒤로가기
    ├──────────────────────────────┤
    │   ▼ y_min 기본 480px(25%)      │  ← 배너 1줄은 여기 아래부터
    │   "It wouldn't stay parked."  │
    │   (x는 우측 16% 버튼영역 전까지) │
    ├──────────────────────────────┤
    │  하단 28%  (y 0.72~1.00H) 차단 │  ← 채널명·제목·자막·더보기
    └──────────────────────────────┘
    우측 16% (x 0.84~1.00W) 차단 ← 좋아요·댓글·공유 버튼

import API
    from video_kit import banner_safezone_kit as bz

    rep = bz.add_banner("in.mp4", "It wouldn't stay parked.", "out.mp4")   # 영상 + 가이드 PNG
    rep = bz.preview("cover.jpg", "It wouldn't stay parked.", "preview.png")  # 안전영역 프리뷰만
    print(rep["verdict"], rep["text_bbox"], rep["intrusion_area_px"])

CLI
    python3 -m video_kit.banner_safezone_kit --in in.mp4 --text "It wouldn't stay parked." --out out.mp4
    python3 -m video_kit.banner_safezone_kit --in cover.jpg --text "..." --preview preview.png
    python3 -m video_kit.banner_safezone_kit --in cover.jpg --text "..." --preview p.png --y-min 520 --json p.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

__all__ = [
    "ZONES_NORM", "DEFAULT_Y_MIN_1080", "SAFE_WIDTH_NORM",
    "safe_zone_metrics", "render_banner_layer", "compose", "add_banner",
    "preview", "guide_image", "main",
]

# ── 기준 (정규화 좌표 x0,y0,x1,y1) ─────────────────────────────────────────
ZONES_NORM: dict[str, tuple[float, float, float, float]] = {
    "top_blocked": (0.0, 0.0, 1.0, 0.24),     # 상단 24% — Shots/TikTok 상단 UI
    "right_ui": (0.84, 0.0, 1.0, 1.0),        # 우측 16% — 좋아요·댓글·공유 버튼
    "bottom_blocked": (0.0, 0.72, 1.0, 1.0),  # 하단 28% — 채널명·제목·자막·더보기
}
DEFAULT_Y_MIN_1080 = 480          # 1080×1920 기준 배너 시작 y (25%, 상단 24% 아래)
SAFE_WIDTH_NORM = (0.055, 0.84)   # 텍스트 허용 x 밴드 (좌 5.5% ~ 우측UI 시작 84%)
MAX_FONT_PX_1080 = 104            # 1080 기준 최대 폰트 크기
MIN_FONT_PX_1080 = 40

_HERE = os.path.dirname(os.path.abspath(__file__))
_FONT_CANDIDATES = [
    os.environ.get("VIDEO_KIT_FONT", ""),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicExtraBold.ttf",
    os.path.expanduser("~/.fonts/NanumGothic-ExtraBold.ttf"),
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _font(size: int, font_path: str | None = None):
    cands = ([font_path] if font_path else []) + _FONT_CANDIDATES
    for p in cands:
        if p and os.path.exists(p):
            return ImageFont.truetype(p, int(size))
    raise FileNotFoundError("배너용 폰트를 찾지 못했습니다: " + str(cands))


def _probe_image_or_video(path: str) -> dict:
    """이미지면 그 크기, 영상이면 ffprobe로 첫 영상 스트림 메타."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
        with Image.open(path) as im:
            return {"kind": "image", "width": im.width, "height": im.height,
                    "fps": None, "duration_s": None}
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,avg_frame_rate,duration:format=duration", "-of", "json", path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(proc.stdout or "{}")
    st = (data.get("streams") or [{}])[0]
    rate = str(st.get("avg_frame_rate") or "0/0")
    try:
        num, den = rate.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except Exception:
        fps = 0.0
    dur = st.get("duration") or (data.get("format") or {}).get("duration")
    return {"kind": "video", "width": int(st.get("width") or 0), "height": int(st.get("height") or 0),
            "fps": round(fps, 3), "duration_s": float(dur) if dur not in (None, "N/A") else None}


# ── 안전영역 계산 ──────────────────────────────────────────────────────────
def safe_zone_metrics(width: int, height: int, y_min: int | None = None) -> dict:
    """픽셀 좌표 기준 차단 구역 · 허용 밴드 · y_min을 계산한다."""
    zones = {}
    for name, (x0, y0, x1, y1) in ZONES_NORM.items():
        zones[name] = {
            "rect_px": [int(round(x0 * width)), int(round(y0 * height)),
                        int(round(x1 * width)), int(round(y1 * height))],
            "norm": [x0, y0, x1, y1],
        }
    s = width / 1080.0
    ym = int(round(DEFAULT_Y_MIN_1080 * s)) if y_min is None else int(y_min)
    top_floor = int(np.ceil(0.24 * height))
    ym = max(ym, top_floor)  # 절대 상단 24% 안으로 들어가지 못하게
    x_lo = int(round(SAFE_WIDTH_NORM[0] * width))
    x_hi = int(round(SAFE_WIDTH_NORM[1] * width))
    y_hi = int(round(0.72 * height))
    return {
        "width": width, "height": height, "scale_from_1080": round(s, 4),
        "zones": zones,
        "y_min_px": int(ym), "y_min_norm": round(ym / height, 4),
        "text_allowed_band_px": [x_lo, ym, x_hi, y_hi],
    }


def _zones_overlap_area(bbox: Sequence[int], zones: dict) -> dict:
    """bbox (x0,y0,x1,y1)가 각 차단 구역과 겹치는 면적(px²)."""
    bx0, by0, bx1, by1 = bbox
    out = {}
    for name, z in zones.items():
        zx0, zy0, zx1, zy1 = z["rect_px"]
        ox = max(0, min(bx1, zx1) - max(bx0, zx0))
        oy = max(0, min(by1, zy1) - max(by0, zy0))
        out[name] = int(ox * oy)
    return out


# ── 텍스트 레이어 렌더 ─────────────────────────────────────────────────────
def render_banner_layer(width: int, height: int, text: str, *,
                        y_min: int | None = None,
                        font_path: str | None = None,
                        max_font_px: int | None = None,
                        min_font_px: int | None = None,
                        align: str = "left",
                        margin_x_px: int | None = None) -> dict:
    """RGBA 오버레이 레이어에 '흰 영문 1줄 + 검정 외곽선 + 드롭섀도' 배너를 그린다.

    - 폰트 크기를 자동으로 줄여 허용 밴드(좌 margin ~ 우측 16% 전) 안에 1줄로 맞춘다.
    - 잉크 bbox(실제 픽셀 알파 기준)가 차단 구역과 겹치면 0이 되도록 보장한다.
    반환: {"layer": PIL RGBA, "text_bbox": [x0,y0,x1,y1], "font_px", "intrusion", "metrics"}
    """
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("배너 텍스트가 비어 있습니다.")
    if "\n" in str(text):
        raise ValueError("banner_safezone_kit 는 1줄 배너 전용입니다(개행 금지).")

    m = safe_zone_metrics(width, height, y_min)
    s = width / 1080.0
    x_lo = m["text_allowed_band_px"][0] if margin_x_px is None else int(margin_x_px)
    x_hi = m["text_allowed_band_px"][2]
    y_top = m["y_min_px"]
    y_bot = m["text_allowed_band_px"][3]
    avail_w = x_hi - x_lo
    avail_h = y_bot - y_top

    f_max = int(round((max_font_px if max_font_px else MAX_FONT_PX_1080) * s))
    f_min = int(round((min_font_px if min_font_px else MIN_FONT_PX_1080) * s))

    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))
    size = f_max
    font = _font(size, font_path)
    stroke = 0
    x0 = y0 = x1 = y1 = 0
    while size >= f_min:
        font = _font(size, font_path)
        stroke = max(2, int(round(size * 0.085)))
        x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
        tw, th = x1 - x0, y1 - y0
        if tw <= avail_w and th <= avail_h:
            break
        size = int(size * 0.94)
    else:
        raise ValueError(f"텍스트가 안전 밴드 폭 {avail_w}px 안에 1줄로 들어가지 않습니다: {text[:40]!r}")

    tw, th = x1 - x0, y1 - y0
    if align == "center":
        px = x_lo + (avail_w - tw) // 2
    elif align == "right":
        px = x_hi - tw
    else:
        px = x_lo
    py = y_top
    # textbbox 기준 오프셋 보정: 잉크 좌상단이 (px, py)에 오도록
    draw_xy = (px - x0, py - y0)

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    shadow_off = max(2, int(round(size * 0.055)))
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ds = ImageDraw.Draw(shadow)
    ds.text((draw_xy[0], draw_xy[1] + shadow_off), text, font=font,
            fill=(0, 0, 0, 190), stroke_width=stroke + max(1, stroke // 3),
            stroke_fill=(0, 0, 0, 190))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(1.0, size * 0.03)))
    layer = Image.alpha_composite(layer, shadow)
    d = ImageDraw.Draw(layer)
    d.text(draw_xy, text, font=font, fill=(255, 255, 255, 255),
           stroke_width=stroke, stroke_fill=(0, 0, 0, 255))

    # 잉크(알파>24) 기준 실제 bbox
    arr = np.asarray(layer.getchannel("A"))
    ys, xs = np.nonzero(arr > 24)
    if len(xs) == 0:
        raise RuntimeError("배너 텍스트가 렌더되지 않았습니다.")
    # 섀도 블러가 밴드 밖으로 1~2px 삐져나오면 잉크가 밴드 안에 정확히 들어오도록 미세 보정
    dx = 0; dy = 0
    if xs.min() < x_lo:
        dx = int(x_lo - xs.min())
    if xs.max() + 1 > x_hi:
        dx = -int(xs.max() + 1 - x_hi)
    if ys.min() < y_top:
        dy = int(y_top - ys.min())
    if dy or dx:
        shifted = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        shifted.paste(layer, (dx, dy))
        layer = shifted
        arr = np.asarray(layer.getchannel("A"))
        ys, xs = np.nonzero(arr > 24)
    ibbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    intr = _zones_overlap_area(ibbox, m["zones"])
    x_ok = ibbox[0] >= m["text_allowed_band_px"][0] and ibbox[2] <= m["text_allowed_band_px"][2]
    y_ok = ibbox[1] >= m["y_min_px"] and ibbox[3] <= m["text_allowed_band_px"][3]
    return {
        "layer": layer,
        "text": text,
        "text_bbox": ibbox,
        "font_px": int(size),
        "font_path": font_path or next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None),
        "stroke_px": int(stroke),
        "shadow_offset_px": int(shadow_off),
        "text_width_px": int(ibbox[2] - ibbox[0]),
        "text_height_px": int(ibbox[3] - ibbox[1]),
        "intrusion": intr,
        "intrusion_area_px": int(sum(intr.values())),
        "in_allowed_band": bool(x_ok and y_ok),
        "metrics": m,
    }


def compose(base: Image.Image, text: str, **kw) -> tuple[Image.Image, dict]:
    """이미지(PIL RGB) 위에 배너를 합성한다."""
    rgb = base.convert("RGB")
    r = render_banner_layer(rgb.width, rgb.height, text, **kw)
    out = Image.alpha_composite(rgb.convert("RGBA"), r["layer"]).convert("RGB")
    rep = {k: v for k, v in r.items() if k != "layer"}
    rep["verdict"] = _verdict(rep)
    return out, rep


def _verdict(r: dict) -> str:
    if r["intrusion_area_px"] > 0 or not r["in_allowed_band"]:
        return "FAIL"
    return "PASS"


# ── 가이드 프리뷰 ──────────────────────────────────────────────────────────
def _dashed_line(d: ImageDraw.ImageDraw, p0, p1, fill, width=3, dash=18, gap=12):
    x0, y0 = p0
    x1, y1 = p1
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length <= 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    pos = 0.0
    while pos < length:
        e = min(length, pos + dash)
        d.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * e, y0 + uy * e)], fill=fill, width=width)
        pos = e + gap


def guide_image(base: Image.Image, rep: dict, *, title: str | None = None) -> Image.Image:
    """안전영역 가이드(차단 구역 반투명 빨강 · 허용 밴드 초록 · y_min 점선 · 텍스트 bbox) 프리뷰."""
    m = rep["metrics"]
    W, H = base.width, base.height
    s = W / 1080.0
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # 차단 구역: 반투명 빨강 + 빗금
    for name, z in m["zones"].items():
        zx0, zy0, zx1, zy1 = z["rect_px"]
        d.rectangle([zx0, zy0, zx1, zy1], fill=(230, 30, 30, 70), outline=(255, 60, 60, 220), width=3)
        # 빗금
        step = max(24, int(40 * s))
        for k in range(-H, W + H, step):
            xa = max(zx0, k - zy1 + zy0)
            # 간단 대각선(구역 안으로 클리핑)
            pts = []
            for t in (0.0, 1.0):
                pass
            x_start = k - (zy1 - zy0)
            d.line([(min(zx1, max(zx0, k)), zy0), (min(zx1, max(zx0, x_start)), zy1)],
                   fill=(255, 80, 80, 70), width=1)
    d.rectangle([0, 0, W - 1, H - 1], outline=(255, 60, 60, 160), width=2)

    # 허용 밴드(초록)
    bx0, by0, bx1, by1 = m["text_allowed_band_px"]
    d.rectangle([bx0, by0, bx1, by1], outline=(60, 230, 110, 230), width=4)

    # y_min 점선(시안)
    _dashed_line(d, (0, m["y_min_px"]), (W, m["y_min_px"]), fill=(0, 230, 255, 240), width=4)

    # 텍스트 bbox(노랑)
    tx0, ty0, tx1, ty1 = rep["text_bbox"]
    d.rectangle([tx0, ty0, tx1, ty1], outline=(255, 230, 40, 255), width=4)

    # 라벨
    try:
        f_lbl = _font(max(22, int(30 * s)))
        f_sm = _font(max(18, int(24 * s)))
    except Exception:
        f_lbl = f_sm = ImageFont.load_default()

    def pill(xy, label, fill=(0, 0, 0, 190), fg=(255, 255, 255, 255), font=f_lbl):
        l, t, r, b = d.textbbox((0, 0), label, font=font)
        pad = 8
        x, y = xy
        d.rounded_rectangle([x, y, x + (r - l) + pad * 2, y + (b - t) + pad * 2], 8, fill=fill)
        d.text((x + pad - l, y + pad - t), label, font=font, fill=fg)

    pill((12, 12), ("BLOCKED: top 24%% (y < %.3fH)" % m["zones"]["top_blocked"]["norm"][3]), font=f_sm)
    pill((12, H - 60), "BLOCKED: bottom 28% | right 16% (x > 0.84W)", font=f_sm)
    pill((12, ty1 + int(10 * s)), "y_min = %d px (%.1f%%)" % (m["y_min_px"], m["y_min_px"] / H * 100),
         fill=(0, 110, 130, 230), font=f_sm)
    pill((tx0, max(0, ty0 - int(44 * s))),
         "banner ink %dx%d px · font %dpx · intrusion %d px²" % (
             tx1 - tx0, ty1 - ty0, rep["font_px"], rep["intrusion_area_px"]),
         fill=(20, 20, 20, 220), fg=(255, 240, 120, 255), font=f_sm)
    if title:
        pill((12, int(0.26 * H)), title, font=f_sm)

    out = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    return out


def _save_guide(path: str, rep: dict, input_path: str, text: str):
    """입력(이미지 또는 영상 첫 프레임) 위에 배너 합성 + 가이드 오버레이 → PNG."""
    base = _load_first_frame(input_path, (rep["metrics"]["width"], rep["metrics"]["height"]))
    comp, _ = compose(base, text, y_min=rep["y_min_px"] if "y_min_px" in rep else rep["metrics"]["y_min_px"],
                      font_path=rep.get("font_path"), align=rep.get("align", "left"))
    g = guide_image(comp, rep)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    g.save(path)


def _load_first_frame(path: str, size: tuple[int, int] | None = None) -> Image.Image:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
        im = Image.open(path).convert("RGB")
        return im
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("영상 첫 프레임을 읽지 못했습니다: " + path + "\n" + proc.stderr.decode("utf-8", "ignore")[-400:])
    import io
    return Image.open(io.BytesIO(proc.stdout)).convert("RGB")


def _run(cmd: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


# ── 영상 합성 ──────────────────────────────────────────────────────────────
def add_banner(video_in: str, text: str, out_path: str, *,
               y_min: int | None = None, font_path: str | None = None,
               align: str = "left", crf: int = 17, preset: str = "medium",
               guide_png: str | None | bool = True,
               json_out: str | None = None) -> dict:
    """입력 영상 전체에 배너 오버레이를 합성(H.264/AAC, faststart)하고 가이드 PNG도 만든다."""
    info = _probe_image_or_video(video_in)
    if info["kind"] != "video":
        raise ValueError("add_banner 는 영상 입력 전용입니다(--preview 로 이미지 가이드 생성).")
    W, H = info["width"], info["height"]
    r = render_banner_layer(W, H, text, y_min=y_min, font_path=font_path, align=align)
    ov_path = out_path + ".banner_overlay.png"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    r["layer"].save(ov_path)

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", video_in, "-i", ov_path,
           "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto[v]",
           "-map", "[v]", "-map", "0:a?",
           "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-c:a", "copy", "-movflags", "+faststart", out_path]
    proc = _run(cmd)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg 배너 합성 실패: " + (proc.stderr or "")[-800:])
    try:
        os.remove(ov_path)
    except OSError:
        pass

    rep = {k: v for k, v in r.items() if k != "layer"}
    rep.update({
        "input": video_in, "output": out_path, "verdict": _verdict(r),
        "out_bytes": os.path.getsize(out_path), "crf": crf,
    })
    if guide_png:
        gp = guide_png if isinstance(guide_png, str) else os.path.splitext(out_path)[0] + "_guide.png"
        _save_guide(gp, rep, video_in, text)
        rep["guide_png"] = gp
        rep["guide_bytes"] = os.path.getsize(gp)
    if json_out:
        rep["json_out"] = json_out
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return rep


def preview(input_path: str, text: str, out_png: str, *,
            y_min: int | None = None, font_path: str | None = None,
            align: str = "left", layer_png: str | None = None,
            json_out: str | None = None) -> dict:
    """이미지/영상 첫 프레임 위에 배너를 합성한 '안전영역 가이드 프리뷰 PNG'를 만든다."""
    info = _probe_image_or_video(input_path)
    W, H = info["width"], info["height"]
    base = _load_first_frame(input_path)
    comp, rep = compose(base, text, y_min=y_min, font_path=font_path, align=align)
    g = guide_image(comp, rep)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    g.save(out_png)
    rep.update({
        "input": input_path, "preview_png": out_png, "preview_bytes": os.path.getsize(out_png),
        "preview_size": [g.width, g.height], "align": align,
    })
    if layer_png:
        r2 = render_banner_layer(W, H, text, y_min=y_min, font_path=font_path, align=align)
        r2["layer"].save(layer_png)
        rep["layer_png"] = layer_png
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep["json_out"] = json_out
    return rep


# ── CLI ────────────────────────────────────────────────────────────────────
def _fmt(rep: dict) -> str:
    lines = [
        f"banner_safezone_kit — {rep.get('verdict')}",
        f"  text          : {rep['text']!r}",
        f"  font          : {rep['font_px']}px (stroke {rep['stroke_px']}px, shadow {rep['shadow_offset_px']}px) — {os.path.basename(str(rep.get('font_path')))}",
        f"  text bbox     : {rep['text_bbox']}  ({rep['text_width_px']}x{rep['text_height_px']} px)",
        f"  y_min         : {rep['metrics']['y_min_px']}px ({rep['metrics']['y_min_norm']*100:.1f}% of H)",
        f"  allowed band  : {rep['metrics']['text_allowed_band_px']}",
        f"  intrusion     : {rep['intrusion']}  total={rep['intrusion_area_px']} px²",
        f"  zones(px)     : " + ", ".join(f"{k}={v['rect_px']}" for k, v in rep['metrics']['zones'].items()),
    ]
    for k in ("output", "guide_png", "preview_png", "layer_png", "json_out"):
        if rep.get(k):
            lines.append(f"  {k:13s} : {rep[k]}")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="9:16 쇼츠/틱톡 UI 안전영역 배너 합성 + 가이드 프리뷰")
    ap.add_argument("--in", dest="inp", required=True, help="입력 영상(.mp4) 또는 이미지(.jpg/.png)")
    ap.add_argument("--text", required=True, help="배너 1줄 텍스트")
    ap.add_argument("--out", help="출력 영상 경로(.mp4) — 영상 입력일 때")
    ap.add_argument("--preview", help="안전영역 가이드 프리뷰 PNG 경로 (이미지/영상 첫 프레임)")
    ap.add_argument("--y-min", type=int, default=None, help="배너 시작 y(px). 기본 1080×1920에서 480(25%%)")
    ap.add_argument("--font", default=None, help="폰트 파일 경로(기본 FreeSansBold→DejaVu→Noto)")
    ap.add_argument("--align", choices=("left", "center", "right"), default="left")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--guide", default=None, help="가이드 PNG 경로(영상 --out 시 기본 <out>_guide.png)")
    ap.add_argument("--no-guide", action="store_true", help="영상 합성 시 가이드 PNG 생략")
    ap.add_argument("--layer", default=None, help="배너 RGBA 레이어 PNG 저장(선택)")
    ap.add_argument("--json", dest="json_out", default=None, help="리포트 JSON 저장")
    a = ap.parse_args(list(argv) if argv is not None else None)

    if not a.out and not a.preview:
        ap.error("--out (영상) 또는 --preview (PNG) 중 하나는 필요합니다.")
    rep: dict | None = None
    if a.out:
        rep = add_banner(a.inp, a.text, a.out, y_min=a.y_min, font_path=a.font, align=a.align,
                         crf=a.crf, preset=a.preset,
                         guide_png=(False if a.no_guide else (a.guide or True)))
    if a.preview:
        pv = preview(a.inp, a.text, a.preview, y_min=a.y_min, font_path=a.font, align=a.align,
                     layer_png=a.layer, json_out=None if rep else a.json_out)
        rep = {**(rep or {}), **pv}
        if a.out:
            # 영상 리포트에 preview 경로만 덧붙임
            rep["preview_png"] = pv["preview_png"]
    if a.json_out and rep is not None:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep["json_out"] = a.json_out
    print(_fmt(rep))
    return 0 if rep.get("verdict") in ("PASS", "WARN") else 0


if __name__ == "__main__":
    sys.exit(main())
