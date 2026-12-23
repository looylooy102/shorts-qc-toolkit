"""straightness_qc — 긴 직선 구조물의 'S자 꺾임 · 휘어짐' 자동 검수.

영상/이미지의 주요 프레임에서 **LSD 선분 → 연결 체인(장직선 구조)** 을 만들고,
전역 직선 피트 잔차·구간별 꺾임각·방향 변화폭을 재어 `PASS / WARN / FAIL` 로 판정한다.

  · 선분 검출   : OpenCV LSD(Line Segment Detector) — 길이 ≥ 4.5% max(W,H)
  · 구조(체인)  : 끝점 근접(≤0.7% maxdim)·각도차 ≤20° 로 잇고, 같은 선의 양쪽 에지(평행 중복)는 병합.
                  길이가 긴 선분(≥8%)이 ≤40° 로 꺾여 이어지면 '꺾임 연결'로 합쳐 S자·꺾임을 놓치지 않는다.
  · 잔차 지표   : 주축(t)에 대한 수직 잔차 r(t)에 로버스트 직선 피트 →
                  pp% = (p95−p5 잔차)/스팬, 최대 꺾임각(maxturn), 구간별 각도 변화폭(angRange)
  · 판정        : FAIL  pp% ≥ 5.0  또는 maxturn ≥ 20°  또는 angRange ≥ 20°
                  WARN  pp% ≥ 2.5  또는 maxturn ≥ 8°   또는 angRange ≥ 8°
  · 출력        : JSON 리포트 + 가이드 라인/잔차 그래프 시트 PNG(--out-sheet)

import API
    from video_kit import straightness_qc as stq

    rep = stq.analyze("video.mp4", out_sheet="qc.png", json_out="qc.json")
    print(rep["verdict"], rep["frames"][0]["structures"][0]["pp_pct"])

CLI
    python3 -m video_kit.straightness_qc -i video.mp4 --out-sheet qc.png --json out.json
    python3 -m video_kit.straightness_qc -i image.jpg --json out.json --frames 1
    python3 -m video_kit.straightness_qc -i video.mp4 --fps 1 --max-frames 24 --out-sheet qc.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
    "DEFAULTS", "detect_segments", "build_chains", "chain_metrics",
    "analyze_frame", "analyze", "save_sheet", "main",
]

DEFAULTS = {
    "work_max": 960,
    "frames": 8,                # 기본 주요 프레임 수(영상 균등 샘플)
    "fps": None,                # 지정 시 해당 fps 로 샘플(최대 max_frames)
    "max_frames": 24,
    "min_seg_frac": 0.045,      # 체인에 쓰는 최소 선분 길이(maxdim 대비)
    "gap_frac": 0.007,          # 끝점 연결 허용 간격
    "ang_join_deg": 20.0,       # 매끄러운 연결 허용 각도차
    "kink_join_deg": 25.0,      # 꺾임 연결 허용 각도차(긴 선분만; 방 모서리 오검출 방지용 기본값)
    "kink_min_seg_frac": 0.08,
    "kink_gap_frac": 0.012,
    "dup_off_px": 3.0, "dup_ang_deg": 5.0, "dup_overlap": 0.3,
    "min_tspan_frac": 0.18,     # 리포트할 구조의 최소 스팬
    "major_tspan_frac": 0.20,   # 판정에 쓰는 '주요 구조' 최소 스팬
    "top_k": 3,
    "warn_pct": 2.5, "fail_pct": 5.0,
    "warn_turn_deg": 8.0, "fail_turn_deg": 20.0,
    "warn_angrange": 8.0, "fail_angrange": 20.0,
}

_FONTS = [
    os.environ.get("VIDEO_KIT_FONT", ""),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    os.path.expanduser("~/.fonts/NanumGothic-Bold.ttf"),
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]
_VERDICT_ORDER = {"PASS": 0, "N/A": 0, "WARN": 1, "FAIL": 2}
_COL = {"PASS": (70, 220, 120), "N/A": (150, 150, 150), "WARN": (255, 190, 60), "FAIL": (255, 90, 90)}


def _font(size: int):
    for p in _FONTS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _ang_diff(a: np.ndarray | float, b: float) -> float:
    d = abs(float(a) - float(b)) % math.pi
    return min(d, math.pi - d)


# ── 1) LSD 선분 ────────────────────────────────────────────────────────────
def detect_segments(gray: np.ndarray, min_len_px: float) -> dict:
    lsd = cv2.createLineSegmentDetector()
    res = lsd.detect(gray)
    segs = res[0] if res is not None else None
    if segs is None:
        segs = np.zeros((0, 4), np.float32)
    segs = segs.reshape(-1, 4).astype(np.float64)
    p1 = segs[:, :2]
    p2 = segs[:, 2:4]
    vec = p2 - p1
    L = np.hypot(vec[:, 0], vec[:, 1])
    keep = L >= min_len_px
    p1, p2, vec, L = p1[keep], p2[keep], vec[keep], L[keep]
    ang = np.arctan2(vec[:, 1], vec[:, 0])
    return {"p1": p1, "p2": p2, "vec": vec, "L": L, "ang": ang, "total": int(len(segs))}


# ── 2) 체인(장직선 구조) 구성 ──────────────────────────────────────────────
def build_chains(seg: dict, maxd: int, p: dict) -> list[np.ndarray]:
    p1, p2, vec, L, ang = seg["p1"], seg["p2"], seg["vec"], seg["L"], seg["ang"]
    n = len(p1)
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

    gap = p["gap_frac"] * maxd
    kgap = p["kink_gap_frac"] * maxd
    a_join = math.radians(p["ang_join_deg"])
    a_kink = math.radians(p["kink_join_deg"])
    a_dup = math.radians(p["dup_ang_deg"])
    kmin = p["kink_min_seg_frac"] * maxd
    for i in range(n):
        for j in range(i + 1, n):
            ad = _ang_diff(ang[i], ang[j])
            if ad > a_kink:
                continue
            d = min(np.linalg.norm(p1[i] - p1[j]), np.linalg.norm(p1[i] - p2[j]),
                    np.linalg.norm(p2[i] - p1[j]), np.linalg.norm(p2[i] - p2[j]))
            link = False
            if ad <= a_join and d <= gap:
                link = True
            elif ad <= a_kink and d <= kgap and L[i] >= kmin and L[j] >= kmin:
                link = True       # 긴 선분끼리의 꺾임 연결
            elif ad <= a_dup:
                # 같은 선의 양쪽 에지(평행 중복) 병합
                if L[j] == 0 or L[i] == 0:
                    continue
                u = vec[j] / L[j]
                nrm = np.array([-u[1], u[0]])
                off = max(abs((p1[i] - p1[j]) @ nrm), abs((p2[i] - p1[j]) @ nrm))
                if off <= p["dup_off_px"]:
                    ti = sorted([0.0, float((p2[i] - p1[i]) @ u)])
                    tj = sorted([float((p1[j] - p1[i]) @ u), float((p2[j] - p1[i]) @ u)])
                    ov = min(ti[1], tj[1]) - max(ti[0], tj[0])
                    if ov > p["dup_overlap"] * min(L[i], L[j]):
                        link = True
            if link:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.array(v) for v in groups.values()]


def chain_metrics(idx: np.ndarray, seg: dict, maxd: int, p: dict) -> dict | None:
    p1, p2, L, ang = seg["p1"], seg["p2"], seg["L"], seg["ang"]
    # 모든 조각이 평행(각차 <3°)이면 같은 두께 선의 양쪽 에지·평행 중복으로 보고 가장 긴 선분만 사용.
    # (진짜 휘어짐·S자는 조각 간 각차가 누적해서 3°를 넘는다)
    if len(idx) >= 2:
        aa = np.degrees(ang[idx])
        max_ad = max(abs((aa[a] - aa[b] + 90.0) % 180.0 - 90.0) for a in range(len(idx)) for b in range(a + 1, len(idx)))
        if max_ad < 3.0:
            idx = idx[[int(np.argmax(L[idx]))]]
    P = np.concatenate([p1[idx], p2[idx]])
    c = P.mean(0)
    if len(idx) >= 2:
        cov = np.cov((P - c).T)
        ev, evec = np.linalg.eigh(cov)
        axis = evec[:, int(np.argmax(ev))]
    else:
        v = p2[idx][0] - p1[idx][0]
        axis = v / (np.linalg.norm(v) + 1e-9)
    nrm = np.array([-axis[1], axis[0]])
    t = (P - c) @ axis
    r = (P - c) @ nrm
    tspan = float(t.max() - t.min())
    if tspan <= 1e-6:
        return None
    coef = np.polyfit(t, r, 1)
    res = r - np.polyval(coef, t)
    for _ in range(2):
        mad = np.median(np.abs(res - np.median(res))) * 1.4826 + 1e-6
        inl = np.abs(res) <= max(3.0 * mad, 1.5)
        if inl.sum() < 4:
            break
        coef = np.polyfit(t[inl], r[inl], 1)
        res = r - np.polyval(coef, t)
    pp = float(np.percentile(res, 95) - np.percentile(res, 5))
    rms = float(np.sqrt((res ** 2).mean()))
    maxres = float(np.abs(res).max())
    # 꺾임각: 주축 방향으로 정렬한 선분들의 방향 차
    mids = ((p1[idx] + p2[idx]) / 2 - c) @ axis
    order = np.argsort(mids)
    as_ = np.degrees(ang[idx][order])
    turns = [abs((as_[k + 1] - as_[k] + 90.0) % 180.0 - 90.0) for k in range(len(as_) - 1)]
    maxturn = float(max(turns)) if turns else 0.0
    # 구간별(5등분) 국소 기울기 → 각도 변화폭
    tb = (t - t.min()) / tspan
    bangs = []
    for b in range(5):
        m = (tb >= b / 5.0) & (tb < (b + 1) / 5.0)
        if m.sum() >= 4:
            sl = np.polyfit(t[m], r[m], 1)[0]
            bangs.append(math.degrees(math.atan(float(sl))))
    angrange = float(max(bangs) - min(bangs)) if len(bangs) > 1 else 0.0

    # 잔차 프로파일(40빈) — 시트 그래프용
    nb = 40
    edges = np.linspace(t.min(), t.max(), nb + 1)
    bi = np.clip(np.digitize(t, edges) - 1, 0, nb - 1)
    prof = np.full(nb, np.nan)
    for b in range(nb):
        m = bi == b
        if m.sum() >= 1:
            prof[b] = float(res[m].mean())
    # 결측 보간
    if np.isnan(prof).any():
        ok = ~np.isnan(prof)
        if ok.sum() >= 2:
            prof = np.interp(np.arange(nb), np.arange(nb)[ok], prof[ok])
        else:
            prof = np.nan_to_num(prof)

    pp_pct = pp / tspan * 100.0
    verdict = "PASS"
    reasons = []
    # 꺾임각 허용치는 3조각 이상(누적 굽음)과 2조각(단일 꺾임)을 구분한다
    warn_turn = p["warn_turn_deg"] if len(idx) >= 3 else max(p["warn_turn_deg"], 25.0)
    fail_turn = p["fail_turn_deg"] if len(idx) >= 3 else max(p["fail_turn_deg"], 40.0)
    if pp_pct >= p["fail_pct"]:
        verdict = "FAIL"; reasons.append(f"직선 잔차 {pp_pct:.2f}% ≥ {p['fail_pct']}%")
    elif pp_pct >= p["warn_pct"]:
        verdict = "WARN"; reasons.append(f"직선 잔차 {pp_pct:.2f}% ≥ {p['warn_pct']}%")
    if maxturn >= fail_turn:
        verdict = "FAIL"; reasons.append(f"꺾임각 {maxturn:.1f}° ≥ {fail_turn:.0f}°")
    elif maxturn >= warn_turn and verdict != "FAIL":
        verdict = "WARN"; reasons.append(f"꺾임각 {maxturn:.1f}° ≥ {warn_turn:.0f}°")
    if angrange >= p["fail_angrange"]:
        verdict = "FAIL"; reasons.append(f"구간 각도변화 {angrange:.1f}° ≥ {p['fail_angrange']}°")
    elif angrange >= p["warn_angrange"] and verdict != "FAIL":
        verdict = "WARN"; reasons.append(f"구간 각도변화 {angrange:.1f}° ≥ {p['warn_angrange']}°")
    if not reasons:
        reasons.append(f"직선 유지 (잔차 {pp_pct:.2f}%, 꺾임각 {maxturn:.1f}°, 각도변화 {angrange:.1f}°)")

    return {
        "tspan_px": round(tspan, 1),
        "tspan_frac": round(tspan / maxd, 3),
        "n_segments": int(len(idx)),
        "length_px": round(float(L[idx].sum()), 1),
        "rms_px": round(rms, 2), "max_resid_px": round(maxres, 2),
        "pp_px": round(pp, 2), "pp_pct": round(pp_pct, 3),
        "maxturn_deg": round(maxturn, 2), "angrange_deg": round(angrange, 2),
        "angle_deg": round(math.degrees(math.atan2(axis[1], axis[0])), 1),
        "verdict": verdict, "reasons": reasons,
        # 내부용(시트/오버레이)
        "_geom": {"c": c, "axis": axis, "nrm": nrm, "coef": coef, "tmin": float(t.min()), "tmax": float(t.max())},
        "_profile": [round(float(v), 2) for v in prof],
        "_idx": idx,
    }


def _structure_order(s: dict) -> float:
    return s["tspan_px"]


# ── 3) 프레임 분석 ─────────────────────────────────────────────────────────
def analyze_frame(bgr: np.ndarray, p: dict) -> dict:
    h0, w0 = bgr.shape[:2]
    sc = p["work_max"] / max(h0, w0)
    if sc < 1.0:
        bgr = cv2.resize(bgr, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    maxd = max(h, w)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    seg = detect_segments(gray, max(p["min_seg_frac"] * maxd, 12.0))
    structures: list[dict] = []
    chains = build_chains(seg, maxd, p) if len(seg["p1"]) else []
    for idx in chains:
        m = chain_metrics(idx, seg, maxd, p)
        if m is None:
            continue
        if m["tspan_frac"] < p["min_tspan_frac"]:
            continue
        structures.append(m)
    structures.sort(key=_structure_order, reverse=True)
    structures = structures[: max(1, int(p["top_k"]))]

    major = [s for s in structures if s["tspan_frac"] >= p["major_tspan_frac"]]
    if major:
        frame_verdict = max((s["verdict"] for s in major), key=lambda v: _VERDICT_ORDER[v])
        reasons = []
        for s in major:
            if s["verdict"] != "PASS":
                reasons.extend(s["reasons"])
        if not reasons:
            reasons = [major[0]["reasons"][0]]
    elif structures:
        frame_verdict = "N/A"
        reasons = [f"주요 장직선 구조 없음(최장 스팬 {structures[0]['tspan_frac']*100:.1f}% < {p['major_tspan_frac']*100:.0f}%) — 판정 불가"]
    else:
        frame_verdict = "N/A"
        reasons = ["장직선 구조 미검출 — 판정 불가"]

    # JSON용: 내부 필드 제거
    public = []
    for s in structures:
        d = {k: v for k, v in s.items() if not k.startswith("_")}
        public.append(d)

    return {
        "work_size": [w, h], "orig_size": [w0, h0], "scale": round(sc, 4),
        "lsd_segments_total": seg["total"], "lsd_segments_used": int(len(seg["L"])),
        "structures": public,
        "_structures_full": structures,
        "_seg_p1": seg["p1"], "_seg_p2": seg["p2"],
        "verdict": frame_verdict, "reasons": reasons,
    }


# ── 입력 ───────────────────────────────────────────────────────────────────
def _is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def _read_video_frames(path: str, p: dict) -> tuple[list[tuple[float, np.ndarray]], dict]:
    meta = probe_video(path)
    fps = float(meta.get("fps") or 24.0)
    total = int(meta.get("frames") or 0) or int(round((meta.get("duration_s") or 0) * fps))
    total = max(1, total)
    dur = total / fps if fps else 0.0
    if p.get("fps"):
        step = max(1, int(round(fps / float(p["fps"]))))
        idxs = list(range(0, total, step))
        if len(idxs) > int(p["max_frames"]):
            pick = np.linspace(0, len(idxs) - 1, int(p["max_frames"])).round().astype(int)
            idxs = [idxs[i] for i in pick]
    else:
        n = max(1, int(p["frames"]))
        idxs = sorted(set(int(round(x)) for x in np.linspace(0, max(0, total - 1), n)))
    out: list[tuple[float, np.ndarray]] = []
    cap = cv2.VideoCapture(path)
    ok_any = False
    if cap.isOpened():
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if ok:
                ok_any = True
                out.append((i / fps if fps else 0.0, fr))
        cap.release()
    if not ok_any:
        raise RuntimeError(f"영상 프레임을 읽지 못했습니다: {path}")
    return out, meta


def analyze(input_path: str, *, out_sheet: str | None = None, json_out: str | None = None,
            frames: int | None = None, fps: float | None = None, **opts) -> dict:
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    p = dict(DEFAULTS)
    if frames is not None:
        p["frames"] = int(frames)
    if fps is not None:
        p["fps"] = float(fps)
    for k in list(DEFAULTS):
        if k in opts and opts[k] is not None:
            p[k] = opts[k]

    if _is_image(input_path):
        im = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"이미지를 읽지 못했습니다: {input_path}")
        items, meta = [(None, im)], None
    else:
        items, meta = _read_video_frames(input_path, p)

    results = []
    for t, fr in items:
        r = analyze_frame(fr, p)
        r["time_s"] = None if t is None else round(float(t), 3)
        results.append(r)

    judged = [r["verdict"] for r in results if r["verdict"] != "N/A"]
    if judged:
        verdict = max(judged, key=lambda v: _VERDICT_ORDER[v])
    else:
        verdict = "WARN"  # 어느 프레임에서도 장직선 구조를 찾지 못함 → 판정 불가
    worst_pp = max((s["pp_pct"] for r in results for s in r["structures"]), default=0.0)
    worst_turn = max((s["maxturn_deg"] for r in results for s in r["structures"]), default=0.0)
    rep: dict[str, Any] = {
        "tool": "straightness_qc",
        "input": input_path,
        "kind": "image" if meta is None else "video",
        "video": None if meta is None else {k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration_s")},
        "params": {k: p[k] for k in ("work_max", "frames", "fps", "min_seg_frac", "gap_frac", "ang_join_deg",
                                      "kink_join_deg", "min_tspan_frac", "major_tspan_frac", "top_k",
                                      "warn_pct", "fail_pct", "warn_turn_deg", "fail_turn_deg",
                                      "warn_angrange", "fail_angrange")},
        "verdict": verdict,
        "summary": {
            "frames": len(results),
            "frames_with_major": sum(1 for r in results if any(s["tspan_frac"] >= p["major_tspan_frac"] for s in r["structures"])),
            "worst_pp_pct": round(worst_pp, 3), "worst_maxturn_deg": round(worst_turn, 2),
            "structure_verdicts": {v: sum(1 for r in results for s in r["structures"] if s["verdict"] == v) for v in ("PASS", "WARN", "FAIL")},
        },
        "frames": [],
    }
    for r in results:
        rep["frames"].append({k: v for k, v in r.items() if not k.startswith("_")})

    if out_sheet:
        save_sheet(rep, results, items, out_sheet, p)
        rep["out_sheet"] = out_sheet
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)) or ".", exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep["json_out"] = json_out
    return rep


# ── 시트 PNG: 가이드 라인 + 잔차 그래프 ────────────────────────────────────
def save_sheet(rep: dict, results: list[dict], items: list[tuple[float | None, np.ndarray]],
               out_png: str, p: dict) -> None:
    n = len(results)
    cols = min(4, n) if n > 1 else 1
    rows = int(math.ceil(n / cols))
    tw = 380
    h0, w0 = items[0][1].shape[:2]
    th = int(round(h0 * tw / w0))
    strip_h = 96
    cap_h = 44
    cell_w = tw + 14
    cell_h = th + strip_h + cap_h + 10
    pad, head = 14, 74
    W = max(900, pad + cols * cell_w + pad)
    H = head + rows * cell_h + 10
    sheet = Image.new("RGB", (W, H), (16, 18, 22))
    d = ImageDraw.Draw(sheet)
    f_t, f_s, f_xs = _font(22), _font(14), _font(12)
    vc = rep["verdict"]
    d.text((pad, 8), f"straightness_qc — {vc}   worst pp {rep['summary']['worst_pp_pct']:.2f}%  ·  worst turn {rep['summary']['worst_maxturn_deg']:.1f}°",
           font=f_t, fill=_COL[vc])
    d.text((pad, 42), f"{os.path.basename(rep['input'])}  ·  frames {n} · structures {rep['summary']['structure_verdicts']}  ·  "
                      f"WARN pp≥{p['warn_pct']}% turn≥{p['warn_turn_deg']}°  FAIL pp≥{p['fail_pct']}% turn≥{p['fail_turn_deg']}°",
           font=f_s, fill=(165, 165, 165))

    for i, (r, (t, fr)) in enumerate(zip(results, items)):
        cx = pad + (i % cols) * cell_w
        cy = head + (i // cols) * cell_h
        orig = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        ow, oh = orig.size
        thumb = orig.resize((tw, th), Image.LANCZOS)
        dd = ImageDraw.Draw(thumb)
        sx, sy = tw / ow, th / oh
        for s in r.get("_structures_full", []):
            g = s["_geom"]
            colr = _COL[s["verdict"]]
            c, axis, nrm, coef = g["c"], g["axis"], g["nrm"], g["coef"]
            tt = np.linspace(g["tmin"], g["tmax"], 24)
            pts = [c + ti * axis + (coef[0] * ti + coef[1]) * nrm for ti in tt]
            pts_px = [(float(pt[0] * sx), float(pt[1] * sy)) for pt in pts]
            dd.line(pts_px, fill=colr, width=3)
            p1_w, p2_w = r["_seg_p1"], r["_seg_p2"]
            for k in s["_idx"]:
                p1w = (float(p1_w[k][0] * sx), float(p1_w[k][1] * sy))
                p2w = (float(p2_w[k][0] * sx), float(p2_w[k][1] * sy))
                dd.line([p1w, p2w], fill=(255, 255, 255), width=1)
        sheet.paste(thumb, (cx, cy))
        d.rectangle([cx, cy, cx + tw - 1, cy + th - 1], outline=_COL[r["verdict"]], width=2)
        tl = f"{r['verdict']}" + ("" if r.get("time_s") is None else f"  t={r['time_s']:.2f}s")
        d.rectangle([cx + 2, cy + 2, cx + 130, cy + 24], fill=(0, 0, 0))
        d.text((cx + 6, cy + 4), tl, font=f_s, fill=_COL[r["verdict"]])
        # 캡션
        y = cy + th + 3
        if r["structures"]:
            s0 = r["structures"][0]
            d.text((cx, y), f"#1 span {s0['tspan_px']:.0f}px ({s0['tspan_frac']*100:.0f}%) · pp {s0['pp_pct']:.2f}% · turn {s0['maxturn_deg']:.1f}° · {s0['n_segments']}seg · {s0['verdict']}",
                   font=f_xs, fill=_COL[s0["verdict"]])
        else:
            d.text((cx, y), "no long straight structure", font=f_xs, fill=(160, 160, 160))
        y += 18
        # 잔차 그래프 (상위 2개 구조)
        gx0, gy0, gw, gh = cx, y, tw, strip_h - 6
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=(26, 29, 35), outline=(70, 75, 85))
        full = r.get("_structures_full", [])
        if full:
            maxpp = max(s["pp_px"] for s in full[:2]) or 1.0
            ymax = max(maxpp * 1.2, 2.0)
            mid = gy0 + gh / 2
            d.line([(gx0, mid), (gx0 + gw, mid)], fill=(80, 85, 95), width=1)
            for j, s in enumerate(full[:2]):
                step = gw / len(s["_profile"])
                pts = [(gx0 + k * step, mid - (v / ymax) * (gh / 2 - 3)) for k, v in enumerate(s["_profile"])]
                if len(pts) > 1:
                    d.line(pts, fill=_COL[s["verdict"]] if j == 0 else (120, 200, 255), width=2 if j == 0 else 1)
            d.text((gx0 + 4, gy0 + 2), f"residual ±{ymax:.1f}px (pp {full[0]['pp_px']:.1f}px)", font=_font(11), fill=(170, 170, 170))
        else:
            d.text((gx0 + 4, gy0 + 2), "residual (no structure)", font=_font(11), fill=(140, 140, 140))
        # 판정 사유
        y2 = cy + th + strip_h + 22
        if r["reasons"]:
            d.text((cx, y2 - 20), r["reasons"][0][:68], font=_font(12), fill=_COL[r["verdict"]])

    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    sheet.save(out_png)


# (시트 오버레이는 각 프레임 결과의 _seg_p1/_seg_p2 를 사용한다)


def _fmt(rep: dict) -> str:
    sm = rep["summary"]
    lines = [f"straightness_qc — {rep['verdict']}",
             f"  input : {rep['input']} ({rep['kind']})  frames={sm['frames']} major={sm['frames_with_major']}  "
             f"worst_pp={sm['worst_pp_pct']}%  worst_turn={sm['worst_maxturn_deg']}°  structs={sm['structure_verdicts']}"]
    for i, r in enumerate(rep["frames"]):
        t = "" if r.get("time_s") is None else f" t={r['time_s']:.2f}s"
        lines.append(f"  [{i}]{t} {r['verdict']}  lsd={r['lsd_segments_total']} used={r['lsd_segments_used']}  structures={len(r['structures'])}")
        for j, s in enumerate(r["structures"]):
            lines.append(f"      #{j+1} {s['verdict']:4s} span={s['tspan_px']:.0f}px({s['tspan_frac']*100:.0f}%) nseg={s['n_segments']} "
                         f"pp={s['pp_pct']:.2f}% rms={s['rms_px']}px max={s['max_resid_px']}px turn={s['maxturn_deg']:.1f}° angRange={s['angrange_deg']:.1f}°")
            for why in s["reasons"]:
                lines.append(f"           · {why}")
        if not r["structures"]:
            lines.append(f"      · {r['reasons'][0]}")
    for k in ("out_sheet", "json_out"):
        if rep.get(k):
            lines.append(f"  {k:10s} : {rep[k]}")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="긴 직선 구조물 S자 꺾임·휘어짐 자동 검수")
    ap.add_argument("-i", "--in", dest="inp", required=True, help="영상(.mp4) 또는 이미지")
    ap.add_argument("--out-sheet", default=None, help="가이드 라인 + 잔차 그래프 시트 PNG 경로")
    ap.add_argument("--json", dest="json_out", default=None, help="리포트 JSON 경로")
    ap.add_argument("--frames", type=int, default=None, help="영상에서 균등 샘플할 프레임 수(기본 8)")
    ap.add_argument("--fps", type=float, default=None, help="지정 fps 로 샘플(최대 --max-frames)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--work-max", type=int, default=None)
    ap.add_argument("--minor-tspan", type=float, default=None, help="리포트 최소 스팬 비율(기본 0.18)")
    ap.add_argument("--major-tspan", type=float, default=None, help="판정 대상 최소 스팬 비율(기본 0.20)")
    ap.add_argument("--warn-pct", type=float, default=None)
    ap.add_argument("--fail-pct", type=float, default=None)
    ap.add_argument("--kink-join-deg", type=float, default=None,
                    help="긴 선분 꺾임 연결 허용 각도차(기본 25°; 50~60°로 올리면 급꺾임까지 결합해 FAIL 검출)")
    a = ap.parse_args(list(argv) if argv is not None else None)
    rep = analyze(a.inp, out_sheet=a.out_sheet, json_out=a.json_out, frames=a.frames, fps=a.fps,
                  max_frames=a.max_frames, work_max=a.work_max, min_tspan_frac=a.minor_tspan,
                  major_tspan_frac=a.major_tspan, warn_pct=a.warn_pct, fail_pct=a.fail_pct,
                  kink_join_deg=a.kink_join_deg)
    print(_fmt(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
