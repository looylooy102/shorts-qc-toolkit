"""ocr_garble_qc — 소품·배경·표시창의 '깨진 글자/숫자/로고/워터마크' 의심 영역 검출기.

AI 생성 이미지·영상에서 흔한 **의사(疑似)문자·깨진 간판·워터마크**를 찾아낸다.

  · OCR 백엔드가 있으면(tesseract / easyocr / rapidocr) 실제로 읽어 신뢰도·문자열 품질로 판정
  · 없으면 **휴리스틱 fallback**으로 명시: 고대비 글리프 후보(adaptive threshold CC) →
    같은 높이·같은 베이스라인으로 가로 묶어 '텍스트 줄' 후보 생성 →
    글리프 수·높이 일관성·베이스라인·수직/수평 방향 코히런스·엣지 밀도로 점수화
  · `--allow-banner-region` : 상단 배너(기본 상단 24%) 안의 의도된 캡션은 검사에서 제외
  · `--banner-rect x0,y0,x1,y1` 로 허용 영역 직접 지정 가능

import API
    from video_kit import ocr_garble_qc as og

    rep = og.analyze("cover.jpg", allow_banner=True)
    print(rep["verdict"], rep["engine"], rep["frames"][0]["candidates"])

CLI
    python3 -m video_kit.ocr_garble_qc -i cover.jpg --allow-banner-region --json out.json
    python3 -m video_kit.ocr_garble_qc -i video.mp4 --frames 6 --json out.json --sheet qc.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from .video_upscale_fps_kit import probe_video
except Exception:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from video_upscale_fps_kit import probe_video

__all__ = [
    "DEFAULTS", "detect_backend", "glyph_components", "group_text_lines",
    "score_candidate", "analyze_frame", "analyze", "save_sheet", "main",
]

DEFAULTS = {
    "work_max": 960,
    "frames": 6,
    "banner_top_frac": 0.24,     # --allow-banner-region 기본 허용 밴드(상단 24%)
    "min_glyphs": 5,             # 텍스트 줄 후보 최소 글리프 수
    "min_aspect": 1.8,           # 줄 박스 가로/세로 비
    "min_glyph_h_ratio": 0.50,   # 글리프 높이 / 줄 높이
    "max_hcv": 0.30,             # 글리프 높이 변동계수
    "max_base_cv": 0.28,         # 베이스라인 흔들림
    "min_coherence": 0.62,       # 수직/수평 그라디언트 코히런스
    "min_density": 0.10,         # 박스 내 엣지 밀도
    "min_margin_frac": 0.004,    # 프레임 가장자리 접촉 제외 여백
    "fail_glyphs": 8, "fail_hcv": 0.20,   # 강한 깨짐 의심(휴리스틱)
    "ocr_min_conf": 60.0,
}

_FONTS = [
    os.environ.get("VIDEO_KIT_FONT", ""),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    os.path.expanduser("~/.fonts/NanumGothic-Bold.ttf"),
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]


def _font(size: int):
    for p in _FONTS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ── OCR 백엔드 탐지 ────────────────────────────────────────────────────────
_BACKEND_CACHE: dict[str, Any] = {}


def detect_backend(prefer: str = "auto") -> str:
    """'tesseract' | 'easyocr' | 'rapidocr' | 'heuristic' 중 사용 가능한 것."""
    if prefer != "auto" and prefer in _BACKEND_CACHE:
        return _BACKEND_CACHE[prefer]
    def _has_tess() -> bool:
        if not shutil.which("tesseract"):
            return False
        try:
            import pytesseract  # noqa: F401
            return True
        except Exception:
            return False
    def _has_mod(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False
    order = [prefer] if prefer != "auto" else ["tesseract", "easyocr", "rapidocr"]
    got = "heuristic"
    for name in order:
        if name == "tesseract" and _has_tess():
            got = "tesseract"; break
        if name == "easyocr" and _has_mod("easyocr"):
            got = "easyocr"; break
        if name == "rapidocr" and (_has_mod("rapidocr_onnxruntime") or _has_mod("rapidocr")):
            got = "rapidocr"; break
    _BACKEND_CACHE[prefer] = got
    return got


def _ocr_crop(bgr: np.ndarray, backend: str) -> dict | None:
    """후보 크롭을 실제 OCR. 백엔드 없으면 None."""
    if backend == "heuristic":
        return None
    try:
        if backend == "tesseract":
            import pytesseract
            data = pytesseract.image_to_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), output_type=pytesseract.Output.DICT)
            words, confs = [], []
            for t, c in zip(data.get("text", []), data.get("conf", [])):
                t = (t or "").strip()
                if t:
                    words.append(t)
                    try:
                        confs.append(float(c))
                    except Exception:
                        pass
            if not words:
                return {"text": "", "conf": 0.0, "words": 0}
            return {"text": " ".join(words), "conf": float(np.mean(confs)) if confs else 0.0, "words": len(words)}
        if backend == "easyocr":
            import easyocr
            reader = _BACKEND_CACHE.get("_reader")
            if reader is None:
                reader = easyocr.Reader(["en", "ko"], gpu=False, verbose=False)
                _BACKEND_CACHE["_reader"] = reader
            res = reader.readtext(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if not res:
                return {"text": "", "conf": 0.0, "words": 0}
            return {"text": " ".join(x[1] for x in res), "conf": float(np.mean([x[2] for x in res]) * 100.0), "words": len(res)}
        if backend == "rapidocr":
            try:
                from rapidocr_onnxruntime import RapidOCR
            except Exception:
                from rapidocr import RapidOCR
            eng = _BACKEND_CACHE.get("_rapid")
            if eng is None:
                eng = RapidOCR()
                _BACKEND_CACHE["_rapid"] = eng
            res = eng(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            items = res[0] if isinstance(res, tuple) else res
            if not items:
                return {"text": "", "conf": 0.0, "words": 0}
            return {"text": " ".join(str(x[1]) for x in items),
                    "conf": float(np.mean([float(x[2]) for x in items]) * 100.0), "words": len(items)}
    except Exception as e:  # pragma: no cover
        return {"error": str(e)[:200]}
    return None


# ── 휴리스틱: 글리프 후보 → 텍스트 줄 ──────────────────────────────────────
def glyph_components(gray: np.ndarray) -> list[tuple[int, int, int, int, int, float]]:
    """adaptive threshold(밝은 글자·어두운 글자 양극성) → 작은 연결성분(글리프 후보) 목록."""
    h, w = gray.shape
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    out: list[tuple[int, int, int, int, int, float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for mode in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, 31, 12)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            if bh < 0.008 * h or bh > 0.09 * h:
                continue
            if bw < 0.10 * bh or bw > 2.5 * bh:
                continue
            fill = area / max(1, bw * bh)
            if fill < 0.15 or fill > 0.95:
                continue
            key = (x // 3, y // 3, bw // 3, bh // 3)
            if key in seen:
                continue
            seen.add(key)
            out.append((x, y, bw, bh, area, float(fill)))
    return out


def group_text_lines(comps: list, gray: np.ndarray, p: dict) -> list[dict]:
    """같은 높이·베이스라인으로 가로 묶어 텍스트 줄 후보를 만들고 품질 필터를 통과시킨다."""
    n = len(comps)
    if n < p["min_glyphs"]:
        return []
    h, w = gray.shape
    cx = np.array([c[0] + c[2] / 2 for c in comps])
    cy = np.array([c[1] + c[3] / 2 for c in comps])
    hh = np.array([c[3] for c in comps], float)
    ww = np.array([c[2] for c in comps], float)
    bot = np.array([c[1] + c[3] for c in comps], float)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            par[b] = a

    for i in range(n):
        for j in range(i + 1, n):
            hr = hh[i] / hh[j]
            if hr < 0.62 or hr > 1.6:
                continue
            if abs(cy[i] - cy[j]) > 0.35 * max(hh[i], hh[j]):
                continue
            gap = abs(cx[i] - cx[j]) - (ww[i] + ww[j]) / 2
            if gap < -0.4 * min(ww[i], ww[j]) or gap > 1.3 * max(hh[i], hh[j]):
                continue
            union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    m = p["min_margin_frac"]
    lines = []
    for _, idx in groups.items():
        if len(idx) < p["min_glyphs"]:
            continue
        xs = [comps[i][0] for i in idx]
        ys = [comps[i][1] for i in idx]
        xe = [comps[i][0] + comps[i][2] for i in idx]
        ye = [comps[i][1] + comps[i][3] for i in idx]
        x0, y0, x1, y1 = min(xs), min(ys), max(xe), max(ye)
        if x0 < m * w or y0 < m * h or x1 > w * (1 - m) or y1 > h * (1 - m):
            continue  # 프레임 가장자리에 잘린 조각은 제외
        H, W = y1 - y0, x1 - x0
        hs = hh[idx]
        hmed = float(np.median(hs))
        hcv = float(hs.std() / (hs.mean() + 1e-6))
        base_cv = float(bot[idx].std() / (hmed + 1e-6))
        if W < p["min_aspect"] * H or hmed / H < p["min_glyph_h_ratio"]:
            continue
        sx = gx[y0:y1, x0:x1]
        sy = gy[y0:y1, x0:x1]
        mag = np.hypot(sx, sy)
        ang = np.degrees(np.arctan2(sy, sx)) % 90.0
        coh = float((mag * ((ang < 35) | (ang > 55))).sum() / (mag.sum() + 1e-6))
        ed = cv2.Canny(gray[y0:y1, x0:x1], 50, 150) > 0
        dens = float(ed.mean())
        if coh < p["min_coherence"] or base_cv > p["max_base_cv"] or dens < p["min_density"]:
            continue
        fills = np.array([comps[i][5] for i in idx], float)
        cand = {
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "glyphs": int(len(idx)), "width": int(W), "height": int(H),
            "glyph_h": round(hmed, 1), "hcv": round(hcv, 3), "base_cv": round(base_cv, 3),
            "coherence": round(coh, 3), "edge_density": round(dens, 3),
            "fill_cv": round(float(fills.std() / (fills.mean() + 1e-6)), 3),
            "area_frac": round(W * H / (w * h), 5),
        }
        lines.append(cand)
    lines.sort(key=lambda c: -c["glyphs"])
    return lines


def score_candidate(cand: dict, ocr: dict | None, p: dict) -> dict:
    """후보의 '깨진 글자' 의심 점수(0~1)와 판정."""
    n = cand["glyphs"]
    sc = 0.40 * min(1.0, n / float(p["fail_glyphs"])) \
        + 0.25 * min(1.0, cand["hcv"] / max(p["fail_hcv"], 1e-6)) \
        + 0.20 * min(1.0, cand["area_frac"] / 0.01) \
        + 0.15 * min(1.0, cand["fill_cv"] / 0.5)
    basis = "heuristic-stroke"
    text = None
    conf = None
    if ocr and "error" not in ocr:
        basis = "ocr"
        text = ocr.get("text", "")
        conf = ocr.get("conf", 0.0)
        alnum = sum(ch.isalnum() for ch in text)
        ratio = alnum / max(1, len(text))
        # 신뢰도 낮음·문자 비율 이상·짧은 무의미 문자열 → 의심
        if text and (conf < p["ocr_min_conf"] or ratio < 0.5):
            sc = max(sc, 0.75)
        elif text:
            sc = min(sc, 0.35)
    cand = dict(cand)
    cand.update({"suspicion": round(float(min(1.0, sc)), 3), "basis": basis,
                 "ocr_text": text, "ocr_conf": None if conf is None else round(float(conf), 1)})
    if sc >= 0.70:
        cand["level"] = "FAIL"
    elif sc >= 0.40:
        cand["level"] = "WARN"
    else:
        cand["level"] = "INFO"
    return cand


def _in_allowed(box: list[int], w: int, h: int, p: dict, banner_rect: list[float] | None) -> bool:
    if banner_rect:
        bx0, by0, bx1, by1 = [banner_rect[0] * w, banner_rect[1] * h, banner_rect[2] * w, banner_rect[3] * h]
    else:
        bx0, by0, bx1, by1 = 0, 0, w, p["banner_top_frac"] * h
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return bx0 <= cx <= bx1 and by0 <= cy <= by1


def analyze_frame(bgr: np.ndarray, p: dict, *, allow_banner: bool = False,
                  banner_rect: list[float] | None = None, backend: str = "heuristic") -> dict:
    h0, w0 = bgr.shape[:2]
    sc = p["work_max"] / max(h0, w0)
    if sc < 1.0:
        bgr = cv2.resize(bgr, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    comps = glyph_components(gray)
    lines = group_text_lines(comps, gray, p)
    cands = []
    for c in lines:
        box = c["bbox"]
        if allow_banner and _in_allowed(box, w, h, p, banner_rect):
            c = dict(c); c["ignored_banner"] = True
            cands.append(c)
            continue
        ocr = None
        if backend != "heuristic":
            pad = 6
            crop = bgr[max(0, box[1] - pad):min(h, box[3] + pad), max(0, box[0] - pad):min(w, box[2] + pad)]
            crop = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            ocr = _ocr_crop(crop, backend)
        cands.append(score_candidate(c, ocr, p))
    active = [c for c in cands if not c.get("ignored_banner")]
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    if not active:
        verdict = "PASS"
        reasons = ["글자유사 의심 영역 없음"]
    else:
        worst = max(active, key=lambda c: order.get(c["level"], 0))
        verdict = {"INFO": "PASS", "WARN": "WARN", "FAIL": "FAIL"}.get(worst["level"], "PASS")
        if verdict == "PASS":
            verdict = "WARN"
        reasons = [f"의심 영역 {len(active)}개 · 최고 점수 {max(c['suspicion'] for c in active):.2f} ({worst['level']}) · "
                   f"basis={worst['basis']}"]
    return {
        "work_size": [w, h], "orig_size": [w0, h0],
        "glyph_components": len(comps),
        "candidates": cands,
        "active_count": len(active),
        "verdict": verdict,
        "reasons": reasons,
    }


# ── 입력/집계 ──────────────────────────────────────────────────────────────
def _is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def _read_video_frames(path: str, n_frames: int):
    meta = probe_video(path)
    fps = float(meta.get("fps") or 24.0)
    total = int(meta.get("frames") or 0) or int(round((meta.get("duration_s") or 0) * fps))
    total = max(1, total)
    idxs = sorted(set(int(round(x)) for x in np.linspace(0, max(0, total - 1), max(1, n_frames))))
    out = []
    cap = cv2.VideoCapture(path)
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok:
            out.append((i / fps, fr))
    cap.release()
    if not out:
        raise RuntimeError(f"영상 프레임을 읽지 못했습니다: {path}")
    return out, meta


def analyze(input_path: str, *, json_out: str | None = None, sheet_png: str | None = None,
            allow_banner: bool = False, banner_rect: list[float] | None = None,
            frames: int | None = None, engine: str = "auto", **opts) -> dict:
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    p = dict(DEFAULTS)
    if frames is not None:
        p["frames"] = frames
    for k in list(DEFAULTS):
        if k in opts and opts[k] is not None:
            p[k] = opts[k]
    backend = detect_backend(engine)
    if _is_image(input_path):
        im = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"이미지를 읽지 못했습니다: {input_path}")
        items, meta = [(None, im)], None
    else:
        items, meta = _read_video_frames(input_path, int(p["frames"]))
    results = []
    for t, fr in items:
        r = analyze_frame(fr, p, allow_banner=allow_banner, banner_rect=banner_rect, backend=backend)
        r["time_s"] = None if t is None else round(float(t), 3)
        results.append(r)
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    verdict = max((r["verdict"] for r in results), key=lambda v: order[v]) if results else "PASS"
    rep: dict[str, Any] = {
        "tool": "ocr_garble_qc",
        "input": input_path,
        "kind": "image" if meta is None else "video",
        "video": None if meta is None else {k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration_s")},
        "engine": backend,
        "engine_note": ("실제 OCR 백엔드 사용" if backend != "heuristic"
                        else "OCR 백엔드 없음(tesseract/easyocr/rapidocr 미설치) → 고대비 글리프 스트로크 휴리스틱 fallback"),
        "allow_banner_region": bool(allow_banner),
        "banner_rect": banner_rect,
        "params": {k: p[k] for k in ("work_max", "frames", "banner_top_frac", "min_glyphs", "min_aspect",
                                      "min_glyph_h_ratio", "max_hcv", "min_coherence", "fail_glyphs", "fail_hcv")},
        "verdict": verdict,
        "frames": results,
    }
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)) or ".", exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep["json_out"] = json_out
    if sheet_png:
        save_sheet(rep, sheet_png, [fr for _, fr in items])
        rep["sheet_png"] = sheet_png
    return rep


def save_sheet(rep: dict, out_png: str, frames_bgr: list[np.ndarray]) -> None:
    n = len(frames_bgr)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    tw = 420
    h0, w0 = frames_bgr[0].shape[:2]
    th = int(round(h0 * tw / w0))
    pad, head = 12, 76
    W = max(900, pad + cols * (tw + pad))
    H = head + rows * (th + pad) + 8
    sheet = Image.new("RGB", (W, H), (18, 20, 24))
    d = ImageDraw.Draw(sheet)
    f_t, f_s = _font(22), _font(15)
    col = {"PASS": (70, 220, 120), "WARN": (255, 190, 60), "FAIL": (255, 90, 90)}[rep["verdict"]]
    d.text((pad, 8), f"ocr_garble_qc — {rep['verdict']}   engine={rep['engine']}", font=f_t, fill=col)
    d.text((pad, 44), os.path.basename(rep["input"]) + f"   allow_banner_region={rep['allow_banner_region']}",
           font=f_s, fill=(170, 170, 170))
    for i, (fr, r) in enumerate(zip(frames_bgr, rep["frames"])):
        cx = pad + (i % cols) * (tw + pad)
        cy = head + (i // cols) * (th + pad)
        thumb = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.LANCZOS)
        sheet.paste(thumb, (cx, cy))
        dd = ImageDraw.Draw(sheet)
        sx = tw / fr.shape[1]
        sy = th / fr.shape[0]
        for c in r["candidates"]:
            bx0, by0, bx1, by1 = c["bbox"]
            if c.get("ignored_banner"):
                cc = (110, 110, 110)
            else:
                cc = {"INFO": (90, 160, 255), "WARN": (255, 190, 60), "FAIL": (255, 80, 80)}[c["level"]]
            dd.rectangle([cx + bx0 * sx, cy + by0 * sy, cx + bx1 * sx, cy + by1 * sy], outline=cc, width=3)
        vcol = {"PASS": (70, 220, 120), "WARN": (255, 190, 60), "FAIL": (255, 90, 90)}[r["verdict"]]
        dd.rectangle([cx, cy, cx + tw - 1, cy + th - 1], outline=vcol, width=3)
        label = r["verdict"] + ("" if r.get("time_s") is None else f" t={r['time_s']:.2f}s")
        dd.rectangle([cx + 4, cy + 4, cx + 150, cy + 28], fill=(0, 0, 0))
        dd.text((cx + 8, cy + 6), label, font=f_s, fill=vcol)
        dd.text((cx, cy + th + 2), f"candidates {len(r['candidates'])} (active {r['active_count']}) · " +
                (r["reasons"][0] if r["reasons"] else ""), font=_font(13), fill=(210, 210, 210))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    sheet.save(out_png)


def _fmt(rep: dict) -> str:
    lines = [f"ocr_garble_qc — {rep['verdict']}   engine={rep['engine']} ({rep['engine_note']})",
             f"  input : {rep['input']} ({rep['kind']})  allow_banner={rep['allow_banner_region']}"]
    for i, r in enumerate(rep["frames"]):
        t = "" if r.get("time_s") is None else f" t={r['time_s']:.2f}s"
        lines.append(f"  [{i}]{t} {r['verdict']}  glyph_comps={r['glyph_components']}  text_lines={len(r['candidates'])} (active {r['active_count']})")
        for c in r["candidates"][:8]:
            tag = "IGNORED(banner)" if c.get("ignored_banner") else c.get("level", "")
            lines.append(f"       · {c['bbox']} glyphs={c['glyphs']} hcv={c['hcv']:.2f} coh={c['coherence']:.2f} "
                         f"dens={c['edge_density']:.2f} susp={c.get('suspicion', 0):.2f} {tag}" +
                         (f" ocr={c['ocr_text']!r}@{c['ocr_conf']}" if c.get("ocr_text") else ""))
    for k in ("json_out", "sheet_png"):
        if rep.get(k):
            lines.append(f"  {k:11s} : {rep[k]}")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="소품·배경 깨진 글자/로고/워터마크 의심 영역 검출")
    ap.add_argument("-i", "--in", dest="inp", required=True, help="이미지 또는 영상")
    ap.add_argument("--allow-banner-region", action="store_true", help="상단 24%% 배너 영역은 검사 제외")
    ap.add_argument("--banner-rect", default=None, help="허용 영역 x0,y0,x1,y1 (정규화 0~1)")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--sheet", dest="sheet", default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--engine", choices=("auto", "tesseract", "easyocr", "rapidocr", "none"), default="auto")
    a = ap.parse_args(list(argv) if argv is not None else None)
    rect = None
    if a.banner_rect:
        rect = [float(x) for x in a.banner_rect.split(",")]
        if len(rect) != 4:
            ap.error("--banner-rect 는 x0,y0,x1,y1 형식")
    rep = analyze(a.inp, json_out=a.json_out, sheet_png=a.sheet, allow_banner=a.allow_banner_region,
                  banner_rect=rect, frames=a.frames, engine=a.engine)
    if a.json_out and rep.get("sheet_png"):
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    print(_fmt(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
