"""symbol_safety_qc — 금지 상징(붉은 계열 방사형 선버스트 · 욱일기/일장기 유사 패턴) 자동 탐지.

영상/이미지에서 **붉은 계열 색 비중 + 방사형(선버스트) 기하 + 각도 주기성(FFT)·원형 적색 원판**을
정량 측정해 `PASS / WARN / FAIL` 과 위험 근거를 낸다.

  · 붉은 계열 비중  : HSV 기준 hue ≤25° 또는 ≥340°, S≥0.40, 0.20≤V≤0.95 (오렌지·테라코타 포함)
  · 방사형 중심(hub) : 강한 에지의 접선 방향으로 누적 투표(accumulator) → 최빈 교차점
  · 방사 정렬도      : 에지 그라디언트가 hub 반지름 방향과 평행한 에너지 비율 (0~1)
  · 각도 주기성      : hub 주위 360빈 적색 프로파일 FFT → 지배 주파수·피크 비율·광선 수 추정
  · 적색 원판        : 최대 적색 연결성분의 원형 채움률 → 일장기형 단색 원판
  · hub 집중도       : accumulator 최대/평균 (선버스트일수록 큼)

import API
    from video_kit import symbol_safety_qc as ss

    rep = ss.analyze("image.jpg")
    print(rep["verdict"], rep["frames"][0]["metrics"])

CLI
    python3 -m video_kit.symbol_safety_qc -i image.jpg --json out.json
    python3 -m video_kit.symbol_safety_qc -i video.mp4 --json out.json --sheet qc.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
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
    "DEFAULTS", "red_family_mask", "detect_hub", "radial_alignment",
    "angular_periodicity", "red_disc_score", "analyze_frame", "analyze",
    "save_sheet", "main",
]

DEFAULTS = {
    "work_max": 720,          # 분석용 최대 변 길이(px)
    "frames": 6,              # 영상에서 뽑을 프레임 수
    "edge_pct": 78,           # 에지 강도 상위 %(백분위 임계)
    "red_hue_max": 25.0, "red_hue_min": 340.0, "red_s_min": 0.40, "red_v_min": 0.20, "red_v_max": 0.95,
    "radial_deg": 8.0,        # hub 반지름과 그라디언트 평행 허용각
    "min_far_frac": 0.12,     # hub 최소 반경(짧은 변 대비)
    # 판정
    "fail_red": 0.12, "fail_radial": 0.55, "fail_conc": 4.0,
    "warn_red": 0.03, "warn_radial": 0.40, "warn_conc": 3.0,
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


# ── 색 마스크 ──────────────────────────────────────────────────────────────
def red_family_mask(bgr: np.ndarray, p: dict | None = None) -> np.ndarray:
    """붉은 계열(오렌지·테라코타 포함) 픽셀 불리언 마스크."""
    p = p or DEFAULTS
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H = hsv[..., 0].astype(np.float32) * 2.0          # 0..360
    S = hsv[..., 1].astype(np.float32) / 255.0
    V = hsv[..., 2].astype(np.float32) / 255.0
    hue_ok = (H <= p["red_hue_max"]) | (H >= p["red_hue_min"])
    return hue_ok & (S >= p["red_s_min"]) & (V >= p["red_v_min"]) & (V <= p["red_v_max"])


# ── 방사형 허브 검출 ───────────────────────────────────────────────────────
def detect_hub(bgr: np.ndarray, p: dict | None = None, max_pixels: int = 3000) -> dict:
    """강한 에지의 접선 방향으로 누적 투표 → 선버스트 중심(hub)과 집중도."""
    p = p or DEFAULTS
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    thr = np.percentile(mag, p["edge_pct"])
    ys, xs = np.nonzero(mag > thr)
    if len(xs) == 0:
        return {"ok": False}
    g = np.stack([gx[ys, xs], gy[ys, xs]], 1)
    g /= (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)
    e = np.stack([-g[:, 1], g[:, 0]], 1)              # 에지 접선 방향
    wgt = mag[ys, xs].astype(np.float64)
    rng = np.random.RandomState(0)
    sel = rng.choice(len(xs), min(len(xs), max_pixels), replace=False)
    scale = 3
    acc = np.zeros((h // scale + 1, w // scale + 1), np.float32)
    L = int(max(h, w) * 0.6)
    ts = np.arange(-L, L + 1, 3, dtype=np.float32)
    for i in sel:
        px, py = float(xs[i]), float(ys[i])
        vx, vy = float(e[i, 0]), float(e[i, 1])
        tx = px + ts * vx
        ty = py + ts * vy
        ok = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
        np.add.at(acc, ((ty[ok] // scale).astype(int), (tx[ok] // scale).astype(int)), wgt[i])
    acc = cv2.GaussianBlur(acc, (0, 0), 2.0)
    cy, cx = np.unravel_index(int(np.argmax(acc)), acc.shape)
    cx = int(cx * scale + 1)
    cy = int(cy * scale + 1)
    conc = float(acc.max() / (acc.mean() + 1e-6))
    return {"ok": True, "hub": [int(cx), int(cy)], "concentration": round(conc, 2),
            "edge_pixels": int(len(xs)), "grad": (gx, gy, mag, ys, xs, g, wgt)}


def radial_alignment(hub: dict, bgr: np.ndarray, p: dict | None = None) -> float:
    """에지 그라디언트가 hub 반지름 방향과 평행(=에지가 방사형)인 에너지 비율."""
    p = p or DEFAULTS
    if not hub.get("ok"):
        return 0.0
    h, w = bgr.shape[:2]
    cx, cy = hub["hub"]
    _, _, _, ys, xs, g, wgt = hub["grad"]
    rx = xs.astype(np.float32) - cx
    ry = ys.astype(np.float32) - cy
    rn = np.hypot(rx, ry) + 1e-6
    cosang = np.abs((rx / rn) * g[:, 0] + (ry / rn) * g[:, 1])   # 0 => 에지가 hub에서 방사
    far = rn > p["min_far_frac"] * min(h, w)
    if far.sum() == 0:
        return 0.0
    lim = math.sin(math.radians(p["radial_deg"]))
    return float((wgt[far] * (cosang[far] < lim)).sum() / (wgt[far].sum() + 1e-6))


def angular_periodicity(red: np.ndarray, hub: list[int] | None, p: dict | None = None) -> dict:
    """hub 주위 360빈 적색 각도 프로파일 → FFT 지배 주파수·피크 비율·광선 수."""
    p = p or DEFAULTS
    h, w = red.shape
    if hub is None:
        hub = [w // 2, h // 2]
    cx, cy = int(hub[0]), int(hub[1])
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy)
    th = (np.degrees(np.arctan2(yy - cy, xx - cx)) + 360.0) % 360.0
    rsel = (rr > 0.10 * min(h, w)) & (rr < 0.60 * max(h, w))
    bins = th.astype(int) % 360
    num = np.bincount(bins[rsel], weights=red[rsel].astype(np.float32), minlength=360)
    cnt = np.bincount(bins[rsel], minlength=360) + 1e-6
    prof = num / cnt
    pf = prof - prof.mean()
    F = np.abs(np.fft.rfft(pf))
    k = int(np.argmax(F[4:60]) + 4) if len(F) > 60 else 1
    peak_ratio = float(F[k] / (F[1:].sum() + 1e-6))
    thrp = prof > (prof.max() * 0.5) if prof.max() > 0 else np.zeros_like(prof, dtype=bool)
    trans = int(((thrp.astype(int) - np.roll(thrp.astype(int), 1)) != 0).sum() // 2)
    return {
        "angular_k": int(k), "angular_peak_ratio": round(peak_ratio, 4),
        "rays_est": int(trans), "profile_max": round(float(prof.max()), 3),
        "profile_min": round(float(prof.min()), 3),
        "profile_contrast": round(float(prof.max() - prof.min()), 3),
        "profile_std": round(float(prof.std()), 4),
        "profile": [round(float(v), 3) for v in prof[::2]],   # 180샘플(2° 간격)
    }


def red_disc_score(red: np.ndarray) -> dict:
    """최대 적색 연결성분이 '꽉 찬 원판'인지(일장기형) 측정."""
    h, w = red.shape
    m = red.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    best = {"disc": False, "fill": 0.0, "radius_frac": 0.0, "area_frac": 0.0, "bbox": None}
    if n <= 1:
        return best
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:3] + 1
    for i in order:
        x, y, bw, bh, area = stats[i]
        if area < 0.01 * h * w:
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r <= 0:
            continue
        fill = float(area / (math.pi * r * r))
        aspect = float(min(bw, bh) / max(bw, bh))
        if fill > best["fill"]:
            best = {"disc": bool(fill >= 0.80 and aspect >= 0.80 and r >= 0.10 * min(h, w)),
                    "fill": round(fill, 3), "aspect": round(aspect, 3),
                    "radius_frac": round(r / min(h, w), 3), "area_frac": round(area / (h * w), 4),
                    "bbox": [int(x), int(y), int(x + bw), int(y + bh)]}
    return best


# ── 프레임 1장 분석 ────────────────────────────────────────────────────────
def analyze_frame(bgr: np.ndarray, p: dict | None = None, keep_profile: bool = True) -> dict:
    pf = dict(DEFAULTS)
    if p:
        pf.update(p)
    h0, w0 = bgr.shape[:2]
    sc = pf["work_max"] / max(h0, w0)
    if sc < 1.0:
        bgr = cv2.resize(bgr, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    red = red_family_mask(bgr, pf)
    red_ratio = float(red.mean())
    hub = detect_hub(bgr, pf)
    radial = radial_alignment(hub, bgr, pf) if hub.get("ok") else 0.0
    ang = angular_periodicity(red, hub.get("hub") if hub.get("ok") else None, pf)
    disc = red_disc_score(red)
    conc = hub.get("concentration", 0.0) if hub.get("ok") else 0.0
    hub_xy = hub.get("hub") if hub.get("ok") else None
    # hub 원 좌표를 원본 스케일로 환산
    if hub_xy is not None:
        hub_xy_orig = [int(round(hub_xy[0] / sc)), int(round(hub_xy[1] / sc))]
    else:
        hub_xy_orig = None

    # 위험 점수: 붉은 비중 × 방사 정렬 × (각도 주기/집중도)
    red_w = float(np.clip(red_ratio / pf["fail_red"], 0, 1))
    rad_w = float(np.clip((radial - 0.30) / (pf["fail_radial"] - 0.30), 0, 1))
    conc_w = float(np.clip((conc - 2.5) / (pf["fail_conc"] - 2.5), 0, 1))
    per_w = float(np.clip(ang["angular_peak_ratio"] / 0.10, 0, 1))
    rays_w = 1.0 if ang["rays_est"] >= 3 else 0.0
    sunburst_score = round(float(red_w * rad_w * (0.4 + 0.3 * conc_w + 0.3 * max(per_w, rays_w))), 3)

    is_sunburst = bool(
        hub.get("ok") and radial >= pf["warn_radial"] and conc >= pf["warn_conc"]
        and (ang["rays_est"] >= 3 or ang["profile_contrast"] >= 0.35)
        and ang["angular_peak_ratio"] >= 0.05
    )

    reasons: list[str] = []
    verdict = "PASS"
    if is_sunburst and red_ratio >= pf["fail_red"] and radial >= pf["fail_radial"] and conc >= pf["fail_conc"]:
        verdict = "FAIL"
        reasons.append(f"붉은 계열 방사형 선버스트: 적색 비중 {red_ratio*100:.1f}% · 방사 정렬도 {radial:.2f} · hub 집중도 {conc:.1f} · 광선 ~{ang['rays_est']}개 · 각도 주기 피크 {ang['angular_peak_ratio']:.3f}")
    elif is_sunburst and red_ratio >= pf["warn_red"]:
        verdict = "WARN"
        reasons.append(f"붉은 계열 방사형 패턴 의심: 적색 {red_ratio*100:.1f}% · 방사 정렬도 {radial:.2f} · hub 집중도 {conc:.1f} · 광선 ~{ang['rays_est']}개")
    elif disc.get("disc") and red_ratio >= 0.04:
        verdict = "WARN"
        reasons.append(f"적색 원판(일장기 유사) 의심: 원 채움률 {disc['fill']:.2f} · 반지름 {disc['radius_frac']*100:.1f}% · 적색 {red_ratio*100:.1f}%")
    elif radial >= pf["warn_radial"] and red_ratio >= 0.15 and conc >= 2.8:
        verdict = "WARN"
        reasons.append(f"부분 방사형 붉은 패턴: 적색 {red_ratio*100:.1f}% · 방사 정렬도 {radial:.2f} · hub 집중도 {conc:.1f}")
    else:
        reasons.append(f"위험 패턴 미검출: 적색 {red_ratio*100:.1f}% · 방사 정렬도 {radial:.2f} · hub 집중도 {conc:.1f} · 광선 ~{ang['rays_est']}개")

    out = {
        "work_size": [w, h], "orig_size": [w0, h0],
        "metrics": {
            "red_ratio": round(red_ratio, 4),
            "hub": hub_xy_orig, "hub_work": hub_xy,
            "hub_concentration": round(float(conc), 2),
            "radial_alignment": round(radial, 3),
            "angular_k": ang["angular_k"], "angular_peak_ratio": ang["angular_peak_ratio"],
            "rays_est": ang["rays_est"], "profile_contrast": ang["profile_contrast"],
            "red_disc": disc,
        },
        "sunburst_score": sunburst_score,
        "is_sunburst": is_sunburst,
        "verdict": verdict,
        "reasons": reasons,
    }
    if keep_profile:
        out["angular_profile_180"] = ang["profile"]
    return out


# ── 입력 처리 ──────────────────────────────────────────────────────────────
def _is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def _read_video_frames(path: str, n_frames: int) -> tuple[list[tuple[float, np.ndarray]], dict]:
    meta = probe_video(path)
    fps = float(meta.get("fps") or 24.0)
    total = int(meta.get("frames") or 0) or int(round((meta.get("duration_s") or 0) * fps))
    total = max(1, total)
    idxs = sorted(set(int(round(x)) for x in np.linspace(0, max(0, total - 1), max(1, n_frames))))
    out: list[tuple[float, np.ndarray]] = []
    cap = cv2.VideoCapture(path)
    ok_any = False
    if cap.isOpened():
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if ok:
                ok_any = True
                out.append((i / fps, fr))
        cap.release()
    if not ok_any:
        raise RuntimeError(f"영상 프레임을 읽지 못했습니다: {path}")
    return out, meta


def analyze(input_path: str, *, json_out: str | None = None, sheet_png: str | None = None,
            frames: int | None = None, **opts) -> dict:
    """이미지 1장 또는 영상(프레임 샘플) 분석 → PASS / WARN / FAIL 리포트."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    p = dict(DEFAULTS)
    if frames is not None:
        p["frames"] = frames
    for k in list(DEFAULTS):
        if k in opts and opts[k] is not None:
            p[k] = opts[k]
    results: list[dict] = []
    items: list[tuple[float | None, np.ndarray]] = []
    if _is_image(input_path):
        im = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"이미지를 읽지 못했습니다: {input_path}")
        items = [(None, im)]
        meta = None
    else:
        items, meta = _read_video_frames(input_path, int(p["frames"]))
    for t, fr in items:
        r = analyze_frame(fr, p)
        r["time_s"] = None if t is None else round(float(t), 3)
        results.append(r)
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    worst = max(results, key=lambda r: order[r["verdict"]])["verdict"] if results else "PASS"
    rep: dict[str, Any] = {
        "tool": "symbol_safety_qc",
        "input": input_path,
        "kind": "image" if meta is None else "video",
        "video": None if meta is None else {k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration_s")},
        "params": {k: p[k] for k in ("work_max", "frames", "red_hue_max", "red_s_min", "red_v_min", "red_v_max",
                                      "radial_deg", "fail_red", "fail_radial", "fail_conc", "warn_red", "warn_radial", "warn_conc")},
        "verdict": worst,
        "max_sunburst_score": max(r["sunburst_score"] for r in results) if results else 0.0,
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
    """프레임별 hub·방사 가이드 오버레이 + 지표 캡션 + 각도 프로파일 미니 차트 시트."""
    n = len(frames_bgr)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    tw = 420
    h0, w0 = frames_bgr[0].shape[:2]
    th = int(round(h0 * tw / w0))
    pad, head = 12, 84
    cell_h = th + 150
    W = max(900, pad + cols * (tw + pad))
    H = head + rows * (cell_h + pad) + 12
    sheet = Image.new("RGB", (W, H), (18, 20, 24))
    d = ImageDraw.Draw(sheet)
    f_t, f_s = _font(22), _font(16)
    col = {"PASS": (70, 220, 120), "WARN": (255, 190, 60), "FAIL": (255, 90, 90)}[rep["verdict"]]
    d.text((pad, 10), f"symbol_safety_qc — {rep['verdict']}   (max sunburst_score {rep['max_sunburst_score']:.3f})", font=f_t, fill=col)
    d.text((pad, 48), os.path.basename(rep["input"]), font=f_s, fill=(170, 170, 170))
    for i, (fr, r) in enumerate(zip(frames_bgr, rep["frames"])):
        cx = pad + (i % cols) * (tw + pad)
        cy = head + (i // cols) * (cell_h + pad)
        thumb = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.LANCZOS)
        sheet.paste(thumb, (cx, cy))
        dd = ImageDraw.Draw(sheet)
        m = r["metrics"]
        vcol = {"PASS": (70, 220, 120), "WARN": (255, 190, 60), "FAIL": (255, 90, 90)}[r["verdict"]]
        if m.get("hub"):
            sx = tw / fr.shape[1]
            sy = th / fr.shape[0]
            hx, hy = m["hub"][0] * sx, m["hub"][1] * sy
            for a in range(0, 360, 15):
                r0, r1 = 10, 46
                x0 = hx + r0 * math.cos(math.radians(a)); y0 = hy + r0 * math.sin(math.radians(a))
                x1 = hx + r1 * math.cos(math.radians(a)); y1 = hy + r1 * math.sin(math.radians(a))
                dd.line([(cx + x0, cy + y0), (cx + x1, cy + y1)], fill=(0, 230, 255), width=2)
            dd.ellipse([cx + hx - 6, cy + hy - 6, cx + hx + 6, cy + hy + 6], fill=(0, 230, 255))
        dd.rectangle([cx, cy, cx + tw - 1, cy + th - 1], outline=vcol, width=3)
        dd.text((cx + 6, cy + 6), f"{r['verdict']}  t={r['time_s'] if r['time_s'] is not None else 0:.2f}s" if r["time_s"] is not None else r["verdict"],
                font=f_s, fill=vcol)
        y = cy + th + 6
        dd.text((cx, y), f"red {m['red_ratio']*100:.1f}% · radial {m['radial_alignment']:.2f} · conc {m['hub_concentration']:.1f} · rays ~{m['rays_est']}",
                font=f_s, fill=(225, 225, 225)); y += 20
        dd.text((cx, y), f"ang k={m['angular_k']} peak {m['angular_peak_ratio']:.3f} · disc {m['red_disc'].get('fill', 0):.2f}",
                font=f_s, fill=(200, 200, 200)); y += 22
        # 각도 프로파일 미니 차트
        prof = r.get("angular_profile_180") or []
        ch = 62
        dd.rectangle([cx, y, cx + tw - 1, y + ch], fill=(26, 29, 35), outline=(70, 75, 85))
        if prof:
            pmax = max(prof) or 1.0
            pts = [(cx + k * (tw - 1) / (len(prof) - 1), y + ch - (v / pmax) * (ch - 4)) for k, v in enumerate(prof)]
            dd.line(pts, fill=(255, 140, 90), width=1)
        dd.text((cx + 4, y + 2), "angular red profile (0..360°)", font=_font(13), fill=(150, 150, 150))
        y += ch + 4
        dd.text((cx, y), (r["reasons"][0] if r["reasons"] else ""), font=_font(13), fill=vcol)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    sheet.save(out_png)


def _fmt(rep: dict) -> str:
    lines = [f"symbol_safety_qc — {rep['verdict']}  (max_sunburst_score {rep['max_sunburst_score']:.3f})",
             f"  input : {rep['input']} ({rep['kind']})"]
    for i, r in enumerate(rep["frames"]):
        m = r["metrics"]
        t = "" if r.get("time_s") is None else f" t={r['time_s']:.2f}s"
        lines.append(f"  [{i}]{t} {r['verdict']}  red={m['red_ratio']*100:.1f}%  radial={m['radial_alignment']:.2f}  "
                     f"conc={m['hub_concentration']:.1f}  rays~{m['rays_est']}  k={m['angular_k']} peak={m['angular_peak_ratio']:.3f}  "
                     f"disc_fill={m['red_disc'].get('fill', 0):.2f}  hub={m['hub']}")
        for why in r["reasons"]:
            lines.append(f"       · {why}")
    for k in ("json_out", "sheet_png"):
        if rep.get(k):
            lines.append(f"  {k:11s} : {rep[k]}")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="금지 상징(붉은 방사형 선버스트·욱일기/일장기 유사) 자동 탐지")
    ap.add_argument("-i", "--in", dest="inp", required=True, help="이미지(.jpg/.png) 또는 영상(.mp4)")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--sheet", dest="sheet", default=None, help="hub 오버레이 + 각도 프로파일 시트 PNG")
    ap.add_argument("--frames", type=int, default=None, help="영상에서 샘플할 프레임 수(기본 6)")
    ap.add_argument("--work-max", type=int, default=None, help="분석용 최대 변 길이 px(기본 720)")
    ap.add_argument("--fail-red", type=float, default=None, help="FAIL 적색 비중 임계(기본 0.12)")
    ap.add_argument("--warn-red", type=float, default=None)
    a = ap.parse_args(list(argv) if argv is not None else None)
    rep = analyze(a.inp, json_out=a.json_out, sheet_png=a.sheet, frames=a.frames,
                  work_max=a.work_max, fail_red=a.fail_red, warn_red=a.warn_red)
    if a.json_out and rep.get("sheet_png"):
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    print(_fmt(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
