"""loop_continuity_qc — 루프/연속성 자동 검수 (첫·끝 프레임 유사도 + 인접 프레임 급변 탐지).

쇼츠 루프 영상이 **끝 프레임이 첫 프레임으로 자연스럽게 이어지는지**, 그리고 영상 안에
**컷 튐 · 단발 글리치(플래시) · 오브젝트 팝인**이 있는지 정량 측정한다.

  1) 첫 프레임(f0) ↔ 끝 프레임(f_last)
       · SSIM (그레이스케일, 11×11 가우시안)
       · HSV 3D 히스토그램 상관계수
       · 평균 절대차(L1, 0~255)
  2) 인접 프레임 급변
       · 프레임별 MAD(평균절대차) → 로버스트 z-score 로 스파이크 탐지
       · 분류: cut(화면 대부분이 바뀐 컷) / flash(단발 글리치·왕복) / pop_in(국소 오브젝트 팝인)
  3) 판정 PASS / WARN / FAIL + JSON 보고 (+ 선택 MAD 그래프·f0/f_last 시트 PNG)

import API
    from video_kit import loop_continuity_qc as lq

    rep = lq.analyze("banner_1080.mp4", json_out="loop.json")
    print(rep["verdict"], rep["first_last"]["ssim"], rep["events"])

CLI
    python3 -m video_kit.loop_continuity_qc -i video.mp4 --json loop.json
    python3 -m video_kit.loop_continuity_qc -i video.mp4 --json loop.json --sheet loop_qc.png
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # 패키지로 실행(python3 -m video_kit.loop_continuity_qc) / 직접 실행 모두 지원
    from .video_upscale_fps_kit import probe_video
except Exception:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from video_upscale_fps_kit import probe_video

__all__ = [
    "DEFAULTS", "read_frames", "ssim_gray", "hist_correlation", "analyze",
    "save_sheet", "main",
]

DEFAULTS = {
    "sample_width": 270,     # 분석용 다운스케일 폭(px)
    "cut_z": 6.0,            # 인접 MAD 스파이크 z-score 임계
    "abs_floor": 4.5,        # 스파이크 최소 MAD (270px 폭 그레이 기준)
    "cut_area": 0.15,        # diff>25 픽셀 비율이 이 이상이면 'cut'(전체 화면 변화)
    "max_cuts": 8,           # 허용 컷 수(멀티컷 쇼츠 기본 8)
    "ssim_pass": 0.80, "ssim_warn": 0.55,
    "hist_pass": 0.90,
}

_HERE = os.path.dirname(os.path.abspath(__file__))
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


# ── 프레임 읽기 ────────────────────────────────────────────────────────────
def read_frames(path: str, width: int = 270) -> tuple[list[np.ndarray], float, float]:
    """(프레임 리스트[BGR], fps, duration_s). OpenCV 실패 시 ffmpeg rawvideo fallback."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    meta = probe_video(path)
    fps = float(meta.get("fps") or 24.0)
    dur = float(meta.get("duration_s") or 0.0)
    frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(path)
    ok_any = False
    if cap.isOpened():
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            ok_any = True
            h, w = fr.shape[:2]
            nh = max(2, int(round(h * width / w)))
            frames.append(cv2.resize(fr, (width, nh), interpolation=cv2.INTER_AREA))
        cap.release()
    if not ok_any:
        frames = _read_frames_ffmpeg(path, meta, width)
    if not frames:
        raise RuntimeError(f"프레임을 읽지 못했습니다: {path}")
    return frames, fps, dur


def _read_frames_ffmpeg(path: str, meta: dict, width: int) -> list[np.ndarray]:
    w0, h0 = int(meta["width"]), int(meta["height"])
    nh = max(2, int(round(h0 * width / w0 / 2)) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={width}:{nh}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    buf = proc.stdout
    n = len(buf) // (width * nh * 3)
    return [np.frombuffer(buf[i * width * nh * 3:(i + 1) * width * nh * 3], np.uint8).reshape(nh, width, 3).copy()
            for i in range(n)]


# ── 유사도 척도 ────────────────────────────────────────────────────────────
def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM (그레이 float32, 가우시안 11×11 σ1.5, C1/C2 표준)."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    k = (11, 11)
    s = 1.5
    mu1 = cv2.GaussianBlur(a, k, s)
    mu2 = cv2.GaussianBlur(b, k, s)
    m1 = mu1 * mu1
    m2 = mu2 * mu2
    m12 = mu1 * mu2
    s1 = cv2.GaussianBlur(a * a, k, s) - m1
    s2 = cv2.GaussianBlur(b * b, k, s) - m2
    s12 = cv2.GaussianBlur(a * b, k, s) - m12
    m = ((2 * m12 + c1) * (2 * s12 + c2)) / ((m1 + m2 + c1) * (s1 + s2 + c2))
    return float(np.clip(m.mean(), -1.0, 1.0))


def hist_correlation(a_bgr: np.ndarray, b_bgr: np.ndarray) -> float:
    """HSV 3D 히스토그램(16³) 상관계수."""
    ha = cv2.calcHist([a_bgr], [0, 1, 2], None, [16, 16, 16], [0, 256] * 3)
    hb = cv2.calcHist([b_bgr], [0, 1, 2], None, [16, 16, 16], [0, 256] * 3)
    ha = cv2.normalize(ha, ha).flatten().astype(np.float32)
    hb = cv2.normalize(hb, hb).flatten().astype(np.float32)
    return float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))


# ── 메인 분석 ──────────────────────────────────────────────────────────────
def analyze(video_path: str, *, json_out: str | None = None, sheet_png: str | None = None,
            sample_width: int | None = None, cut_z: float | None = None,
            abs_floor: float | None = None, cut_area: float | None = None,
            max_cuts: int | None = None,
            ssim_pass: float | None = None, ssim_warn: float | None = None,
            hist_pass: float | None = None) -> dict:
    p = dict(DEFAULTS)
    for k, v in (("sample_width", sample_width), ("cut_z", cut_z), ("abs_floor", abs_floor),
                 ("cut_area", cut_area), ("max_cuts", max_cuts), ("ssim_pass", ssim_pass),
                 ("ssim_warn", ssim_warn), ("hist_pass", hist_pass)):
        if v is not None:
            p[k] = v

    meta = probe_video(video_path)
    frames, fps, dur = read_frames(video_path, int(p["sample_width"]))
    n = len(frames)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    # 1) 첫 ↔ 끝
    f0, fl = frames[0], frames[-1]
    g0, gl = gray[0], gray[-1]
    ssim = ssim_gray(g0, gl)
    histc = hist_correlation(f0, fl)
    diff0 = np.abs(g0.astype(np.float32) - gl.astype(np.float32))
    l1 = float(diff0.mean())
    changed0 = float((diff0 > 25).mean())

    loop_ok = bool(ssim >= p["ssim_pass"] and histc >= p["hist_pass"])
    if loop_ok:
        loop_status = "PASS"
    elif ssim >= p["ssim_warn"]:
        loop_status = "WARN"
    else:
        loop_status = "FAIL"

    # 2) 인접 프레임 MAD
    mads = np.zeros(max(0, n - 1), dtype=np.float32)
    areas = np.zeros(max(0, n - 1), dtype=np.float32)
    for i in range(1, n):
        d = np.abs(gray[i].astype(np.float32) - gray[i - 1].astype(np.float32))
        mads[i - 1] = float(d.mean())
        areas[i - 1] = float((d > 25).mean())

    events: list[dict] = []
    med = float(np.median(mads)) if len(mads) else 0.0
    mad_of_mad = float(np.median(np.abs(mads - med)) * 1.4826) if len(mads) else 0.0
    thr = max(float(p["abs_floor"]), med + float(p["cut_z"]) * max(mad_of_mad, 0.25))
    if len(mads):
        idx = np.nonzero((mads > thr) & (mads > med * 1.8))[0]
        # 인접 스파이크(2프레임 이내)는 하나의 전환 그룹으로 묶는다
        groups: list[list[int]] = []
        for k in idx:
            k = int(k)
            if groups and k - groups[-1][-1] <= 2:
                groups[-1].append(k)
            else:
                groups.append([k])
        for g in groups:
            k_peak = g[int(np.argmax(mads[g]))]
            i = int(k_peak) + 1                 # 전환 후 프레임(피크 기준)
            m = float(mads[k_peak])
            prev_m = float(mads[k_peak - 1]) if k_peak - 1 >= 0 else 0.0
            next_m = float(mads[k_peak + 1]) if k_peak + 1 < len(mads) else 0.0
            area = float(areas[g].max())
            back_small = False
            if i + 1 < n:
                back = float(np.abs(gray[i + 1].astype(np.float32) - gray[i - 1].astype(np.float32)).mean())
                back_small = back < max(0.5 * m, p["abs_floor"] * 0.75)
            # 단발 글리치/플래시: 인접한 두 스파이크가 한 프레임을 끼고 있고, 그 전후 프레임이 서로 같아 돌아옴
            is_flash_pair = False
            if len(g) == 2 and g[1] - g[0] == 1 and g[0] >= 0 and (g[1] + 1) < n:
                ret = float(np.abs(gray[g[1] + 1].astype(np.float32) - gray[g[0]].astype(np.float32)).mean())
                is_flash_pair = ret < max(0.5 * m, p["abs_floor"] * 0.75)
            if is_flash_pair:
                etype = "flash"
            elif area >= p["cut_area"] or len(g) >= 2:
                etype = "cut"
            elif back_small:
                etype = "flash"
            else:
                etype = "pop_in"
            events.append({
                "frame": i, "frames": [int(k) + 1 for k in g],
                "time_s": round(i / fps, 3) if fps else None,
                "type": etype, "mad": round(m, 2), "area_frac": round(area, 3),
                "z": round((m - med) / max(mad_of_mad, 0.25), 1),
                "prev_mad": round(prev_m, 2), "next_mad": round(next_m, 2),
            })

    counts = {t: sum(1 for e in events if e["type"] == t) for t in ("cut", "flash", "pop_in")}

    # 3) 판정
    reasons: list[str] = []
    verdict = "PASS"
    def _downgrade(level: str, why: str):
        nonlocal verdict
        order = {"PASS": 0, "WARN": 1, "FAIL": 2}
        if order[level] > order[verdict]:
            verdict = level
        reasons.append(f"{level}: {why}")

    if loop_status == "FAIL":
        _downgrade("FAIL", f"첫↔끝 유사도 낮음 (SSIM {ssim:.3f} < {p['ssim_warn']})")
    elif loop_status == "WARN":
        _downgrade("WARN", f"첫↔끝 유사도 애매 (SSIM {ssim:.3f})")
    if histc < p["hist_pass"] and loop_status == "PASS":
        _downgrade("WARN", f"첫↔끝 히스토그램 상관 낮음 ({histc:.3f} < {p['hist_pass']})")
    if counts["flash"] >= 1:
        _downgrade("WARN", f"단발 글리치/플래시 {counts['flash']}건")
    if counts["flash"] >= 3:
        _downgrade("FAIL", f"단발 글리치 {counts['flash']}건 (≥3)")
    if counts["pop_in"] >= 1:
        _downgrade("WARN", f"국소 오브젝트 팝인 {counts['pop_in']}건")
    if counts["cut"] > int(p["max_cuts"]):
        _downgrade("WARN", f"컷 {counts['cut']}건 > 허용 {p['max_cuts']}건")
    if not reasons:
        reasons.append(f"PASS: 루프 유사도 양호 (SSIM {ssim:.3f}) · 컷 {counts['cut']}건(허용 {p['max_cuts']} 이내) · 글리치/팝인 0")

    rep: dict[str, Any] = {
        "tool": "loop_continuity_qc",
        "input": video_path,
        "video": {k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration_s", "codec", "has_audio", "bytes")},
        "analyzed": {"frames": n, "sample_width": int(p["sample_width"]), "analysis_fps": round(fps, 3)},
        "first_last": {
            "ssim": round(ssim, 4), "hist_corr": round(histc, 4),
            "l1_mean": round(l1, 2), "l1_norm": round(l1 / 255.0, 4),
            "changed_area_frac": round(changed0, 4),
            "ssim_pass": p["ssim_pass"], "ssim_warn": p["ssim_warn"], "hist_pass": p["hist_pass"],
            "status": loop_status,
        },
        "adjacent": {
            "mad_median": round(med, 2), "mad_p95": round(float(np.percentile(mads, 95)), 2) if len(mads) else 0.0,
            "mad_max": round(float(mads.max()), 2) if len(mads) else 0.0,
            "spike_threshold": round(thr, 2), "cut_z": p["cut_z"], "abs_floor": p["abs_floor"],
            "cut_area": p["cut_area"], "max_cuts": int(p["max_cuts"]),
            "mads": [round(float(x), 2) for x in mads],
        },
        "events": events,
        "counts": counts,
        "verdict": verdict,
        "reasons": reasons,
        "thresholds": p,
    }
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)) or ".", exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep["json_out"] = json_out
    if sheet_png:
        save_sheet(rep, sheet_png, frames[0], frames[-1])
        rep["sheet_png"] = sheet_png
    return rep


# ── 시트 PNG (선택) ────────────────────────────────────────────────────────
def save_sheet(rep: dict, out_png: str, f0_bgr: np.ndarray, fl_bgr: np.ndarray) -> None:
    """f0 | f_last 나란히 + 인접 MAD 막대그래프 + 판정 텍스트."""
    h, w = f0_bgr.shape[:2]
    tile_w = 300
    tile_h = int(round(h * tile_w / w))
    im0 = Image.fromarray(cv2.cvtColor(f0_bgr, cv2.COLOR_BGR2RGB)).resize((tile_w, tile_h), Image.LANCZOS)
    iml = Image.fromarray(cv2.cvtColor(fl_bgr, cv2.COLOR_BGR2RGB)).resize((tile_w, tile_h), Image.LANCZOS)
    W = 16 + tile_w + 12 + tile_w + 16
    head = 128
    chart_h = 300
    H = head + tile_h + 20 + chart_h + 70
    sheet = Image.new("RGB", (W, H), (18, 20, 24))
    d = ImageDraw.Draw(sheet)
    f_t = _font(26)
    f_s = _font(17)
    col = {"PASS": (70, 220, 120), "WARN": (255, 190, 60), "FAIL": (255, 80, 80)}[rep["verdict"]]
    d.text((16, 10), f"loop_continuity_qc — {rep['verdict']}", font=f_t, fill=col)
    flm = rep["first_last"]
    d.text((16, 46), f"SSIM(f0,f_last) {flm['ssim']:.4f} · hist {flm['hist_corr']:.4f} · L1 {flm['l1_mean']:.2f}",
           font=f_s, fill=(220, 220, 220))
    d.text((16, 68), f"cut {rep['counts']['cut']} · flash {rep['counts']['flash']} · pop_in {rep['counts']['pop_in']}",
           font=f_s, fill=(220, 220, 220))
    d.text((16, 92), f"{os.path.basename(rep['input'])}  ({rep['video']['width']}x{rep['video']['height']} · {rep['video']['fps']}fps · {rep['analyzed']['frames']}f)",
           font=f_s, fill=(150, 150, 150))
    sheet.paste(im0, (16, head))
    sheet.paste(iml, (16 + tile_w + 12, head))
    d.text((16, head - 22), "f0", font=f_s, fill=(120, 220, 255))
    d.text((16 + tile_w + 12, head - 22), "f_last", font=f_s, fill=(120, 220, 255))
    # MAD chart
    mads = rep["adjacent"]["mads"]
    cx0, cy0 = 16, head + tile_h + 30
    cw, ch = W - 32, chart_h - 30
    d.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], fill=(26, 29, 35), outline=(70, 75, 85))
    if mads:
        vmax = max(max(mads), rep["adjacent"]["spike_threshold"] * 1.15)
        bw = cw / len(mads)
        for i, v in enumerate(mads):
            hgt = (v / vmax) * (ch - 8)
            c = (90, 160, 255)
            if v > rep["adjacent"]["spike_threshold"]:
                c = (255, 90, 90)
            d.rectangle([cx0 + i * bw, cy0 + ch - hgt, cx0 + (i + 1) * bw - 0.5, cy0 + ch], fill=c)
        ty = cy0 + ch - (rep["adjacent"]["spike_threshold"] / vmax) * (ch - 8)
        d.line([(cx0, ty), (cx0 + cw, ty)], fill=(255, 210, 70), width=1)
        d.text((cx0 + 6, cy0 + 4), f"adjacent MAD (max {rep['adjacent']['mad_max']:.1f}, thr {rep['adjacent']['spike_threshold']:.1f})",
               font=f_s, fill=(200, 200, 200))
    y = head + tile_h + 20 + chart_h + 12
    for r in rep["reasons"][:2]:
        d.text((16, y), r[:120], font=f_s, fill=(210, 210, 210))
        y += 24
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    sheet.save(out_png)


def _fmt(rep: dict) -> str:
    fl = rep["first_last"]
    ad = rep["adjacent"]
    lines = [
        f"loop_continuity_qc — {rep['verdict']}",
        f"  input        : {rep['input']}  ({rep['video']['width']}x{rep['video']['height']} · {rep['video']['fps']}fps · {rep['analyzed']['frames']}f)",
        f"  first↔last   : SSIM {fl['ssim']:.4f} (pass≥{fl['ssim_pass']}, warn≥{fl['ssim_warn']}) · hist_corr {fl['hist_corr']:.4f} · L1 {fl['l1_mean']:.2f} → {fl['status']}",
        f"  adjacent MAD : median {ad['mad_median']:.2f} · p95 {ad['mad_p95']:.2f} · max {ad['mad_max']:.2f} · thr {ad['spike_threshold']:.2f}",
        f"  events       : cut={rep['counts']['cut']} flash={rep['counts']['flash']} pop_in={rep['counts']['pop_in']}",
    ]
    for e in rep["events"][:14]:
        lines.append(f"    f{e['frame']:>4d} t={e['time_s']:>6.2f}s {e['type']:<6s} mad={e['mad']:>5.2f} z={e['z']:>5.1f} area={e['area_frac']:.3f}")
    for r in rep["reasons"]:
        lines.append("  · " + r)
    for k in ("json_out", "sheet_png"):
        if rep.get(k):
            lines.append(f"  {k:12s} : {rep[k]}")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="루프 연속성 자동 검수 (첫↔끝 유사도 + 인접 프레임 급변)")
    ap.add_argument("-i", "--in", dest="inp", required=True, help="입력 영상(.mp4)")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--sheet", dest="sheet", default=None, help="MAD 그래프 + f0/f_last 시트 PNG")
    ap.add_argument("--sample-width", type=int, default=None, help="분석 다운스케일 폭(px, 기본 270)")
    ap.add_argument("--cut-z", type=float, default=None, help="급변 스파이크 z 임계(기본 6.0)")
    ap.add_argument("--abs-floor", type=float, default=None, help="스파이크 최소 MAD(기본 4.5)")
    ap.add_argument("--cut-area", type=float, default=None, help="'cut'으로 볼 변화 면적비(기본 0.15)")
    ap.add_argument("--max-cuts", type=int, default=None, help="허용 컷 수(기본 8)")
    ap.add_argument("--ssim-pass", type=float, default=None)
    ap.add_argument("--ssim-warn", type=float, default=None)
    ap.add_argument("--hist-pass", type=float, default=None)
    a = ap.parse_args(list(argv) if argv is not None else None)
    rep = analyze(a.inp, json_out=a.json_out, sheet_png=a.sheet, sample_width=a.sample_width,
                  cut_z=a.cut_z, abs_floor=a.abs_floor, cut_area=a.cut_area, max_cuts=a.max_cuts,
                  ssim_pass=a.ssim_pass, ssim_warn=a.ssim_warn, hist_pass=a.hist_pass)
    if a.json_out and rep.get("sheet_png"):
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    print(_fmt(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
