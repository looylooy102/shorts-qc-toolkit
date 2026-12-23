"""scene_cut_qc — PySceneDetect 기반 장면 전환 · 화면 튐 · 페이드 자동 검수.

영상의 **장면 전환(컷) · 갑작스러운 화면 튐(flash/jump) · 페이드 인/아웃**을 타임코드와 함께
JSON + 콘솔 요약으로 뽑는다. 챕터 합본 경계 검수와 AI 영상의 순간 글리치
검수에 사용한다.

  · 엔진: PySceneDetect 0.7.4 (`scenedetect`, BSD-3-Clause) — 설치 시 우선 사용
          미설치/강제 폴백 시 OpenCV 휴리스틱(HSV 히스토그램 + MAD) 자동 폴백
  · 감지기: content(ContentDetector) · adaptive(AdaptiveDetector) · threshold(ThresholdDetector) · all
  · 부가 검출: 페이드(프레임 평균 luma 램프) · 단발 튐/왕복 플래시(컷 목록에 안 잡힌 강한 변화 피크)

import API
    from video_kit import scene_cut_qc as sq

    rep = sq.analyze("video.mp4", detector="content", json_out="scene.json")
    print(rep["verdict"], rep["counts"], rep["cuts"])

CLI
    python3 -m video_kit.scene_cut_qc -i video.mp4 --json scene.json
    python3 -m video_kit.scene_cut_qc -i video.mp4 --detector adaptive --threshold 3.0 --json scene.json
    python3 -m video_kit.scene_cut_qc -i video.mp4 --detector threshold --json scene.json
    python3 -m video_kit.scene_cut_qc -i video.mp4 --detector all --json scene_all.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Iterable

import cv2
import numpy as np

try:  # 패키지로 실행(python3 -m video_kit.scene_cut_qc) / 직접 실행 모두 지원
    from .video_upscale_fps_kit import probe_video
except Exception:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from video_upscale_fps_kit import probe_video

# PySceneDetect (선택 설치). 미설치여도 OpenCV 폴백으로 동작한다.
try:
    import scenedetect as _scenedetect
    from scenedetect import (
        AdaptiveDetector,
        ContentDetector,
        SceneManager,
        ThresholdDetector,
        open_video,
    )
    from scenedetect.stats_manager import StatsManager

    HAVE_SCENEDETECT = True
    SCENEDETECT_VERSION = getattr(_scenedetect, "__version__", "unknown")
except Exception:  # pragma: no cover
    HAVE_SCENEDETECT = False
    SCENEDETECT_VERSION = None

__all__ = [
    "DEFAULTS", "DETECTOR_THRESHOLDS", "detect_fades", "analyze", "main",
    "HAVE_SCENEDETECT", "SCENEDETECT_VERSION",
]

DETECTOR_THRESHOLDS = {"content": 27.0, "adaptive": 3.0, "threshold": 12.0}

DEFAULTS: dict[str, Any] = {
    "detector": "content",      # content | adaptive | threshold | all
    "min_scene_len": 15,        # 프레임(기본 0.625s@24fps) — 이보다 짧은 장면은 병합
    "flash_max_frames": 8,      # 컷 목록 밖 강한 변화 피크 2개가 이 간격 이내면 flash(왕복)
    "min_ok_scene_s": 0.25,     # 이보다 짧은 장면 = 순간 튐 후보(WARN)
    "black_level": 16.0,        # 페이드 판정 어두운 기준(평균 luma 0~255)
    "fade_min_frames": 4,       # 페이드 램프 최소 길이(프레임)
    "fade_step": 1.5,           # 램프 프레임당 최소 평균 luma 변화
    "fade_span": 40,            # 램프 탐색 최대 프레임 수
    "flash_warn": 1,
    "flash_fail": 3,
    "jump_warn": 1,
    "jump_fail": 3,
    "max_cuts": 0,              # 0 = 무제한. 초과 시 WARN
    "strict_fade": False,       # True 면 페이드도 WARN 으로
    "luma_width": 64,           # 페이드 분석용 다운스케일 폭(px)
    # OpenCV 폴백 전용
    "fallback_min_scene_len": 12,
    "fallback_mad_cut": 12.0,   # 폴백: 이 MAD(mad*0.6+hist*90 점수) 이상이면 컷 후보
}


# ── 공통 유틸 ──────────────────────────────────────────────────────────────
def _tc(seconds: float, fps: float) -> str:
    """HH:MM:SS.mmm 타임코드."""
    if seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _r3(x: Any) -> float:
    try:
        return round(float(x), 3)
    except Exception:
        return 0.0


def _luma_profile(path: str, width: int = 64) -> tuple[list[float], float]:
    """프레임 평균 luma(0~255) 배열과 fps. OpenCV 우선, 실패 시 ffmpeg rawvideo gray 폴백."""
    luma: list[float] = []
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            nh = max(2, int(round(h * width / max(1, w))))
            small = cv2.resize(fr, (width, nh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            luma.append(float(gray.mean()))
        cap.release()
    if luma:
        return luma, fps
    # ffmpeg 폴백 (회색 rawvideo)
    import subprocess

    meta = probe_video(path)
    w0, h0 = int(meta["width"]), int(meta["height"])
    nh = max(2, int(round(h0 * width / max(1, w0) / 2)) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={width}:{nh}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    buf = subprocess.run(cmd, capture_output=True).stdout
    step = width * nh
    n = len(buf) // step
    luma = [float(np.frombuffer(buf[i * step:(i + 1) * step], np.uint8).mean()) for i in range(n)]
    return luma, float(meta.get("fps") or 24.0)


# ── 페이드 검출 ────────────────────────────────────────────────────────────
def detect_fades(luma: list[float], fps: float, black_level: float = 16.0,
                 fade_min_frames: int = 4, fade_step: float = 1.5,
                 fade_span: int = 40) -> list[dict[str, Any]]:
    """프레임 평균 luma 로 페이드 아웃/인 구간을 찾는다.

    - 어두운 구간(luma ≤ black_level)을 중심으로 앞쪽에서 luma 가 꾸준히 감소하면 fade_out,
      뒤쪽에서 꾸준히 증가하면 fade_in.
    - 어두운 구간이 없어도 luma 가 fade_step 이상씩 fade_min_frames 이상 단조 감소/증가하고
      총 변화량이 25 이상이면 fade_out/fade_in 으로 기록(중간 밝기 페이드).
    """
    n = len(luma)
    out: list[dict[str, Any]] = []
    if n < fade_min_frames + 1:
        return out
    used: set[int] = set()

    def _ramp_back(end_idx: int) -> int:
        """end_idx(가장 어두운 프레임)에서 뒤로 luma 가 꾸준히 오르는 구간의 시작을 찾는다."""
        s = end_idx
        while s - 1 >= 0 and (end_idx - (s - 1)) <= fade_span:
            if luma[s - 1] - luma[s] < 0.4:
                break
            s -= 1
        return s

    def _ramp_fwd(start_idx: int) -> int:
        """start_idx 에서 앞으로 luma 가 꾸준히 오르는 구간의 끝."""
        e = start_idx
        while e + 1 < n and (e + 1 - start_idx) <= fade_span:
            if luma[e + 1] - luma[e] < 0.4:
                break
            e += 1
        return e

    # 1) 어두운 구간 기반: 가장 어두운 프레임을 페이드 꼭지점으로 삼아 양쪽 램프를 잰다.
    i = 0
    while i < n:
        if luma[i] <= black_level:
            a = i
            while i + 1 < n and luma[i + 1] <= black_level:
                i += 1
            b = i  # dark run [a,b]
            m = min(range(a, b + 1), key=lambda k: luma[k])  # 가장 어두운(첫) 프레임
            # fade_out: m 에서 뒤로 탐색
            if m >= fade_min_frames:
                s = _ramp_back(m)
                length = m - s
                total = luma[s] - luma[m]
                if length >= fade_min_frames and total >= 8.0 and total / max(1, length) >= 0.5:
                    out.append({
                        "type": "fade_out", "start_frame": s, "end_frame": m,
                        "start_s": _r3(s / fps), "end_s": _r3(m / fps),
                        "duration_frames": length, "duration_s": _r3(length / fps),
                        "luma_from": _r3(luma[s]), "luma_to": _r3(luma[m]),
                        "over_black": True,
                    })
                    used.update(range(s, m + 1))
            # fade_in: 어두운 구간 안에서 상승이 시작되는 첫 지점(base)을 찾아 그 뒤로 탐색
            base = b
            for k in range(a + 1, b + 1):
                if luma[k] - luma[k - 1] >= 0.4:
                    base = k - 1
                    break
            if base + fade_min_frames + 1 < n:
                e = _ramp_fwd(base)
                length = e - base
                total = luma[e] - luma[base]
                if length >= fade_min_frames and total >= 8.0 and total / max(1, length) >= 0.5:
                    out.append({
                        "type": "fade_in", "start_frame": base, "end_frame": e + 1,
                        "start_s": _r3(base / fps), "end_s": _r3((e + 1) / fps),
                        "duration_frames": length, "duration_s": _r3(length / fps),
                        "luma_from": _r3(luma[base]), "luma_to": _r3(luma[e]),
                        "over_black": True,
                    })
                    used.update(range(base, e + 1))
        i += 1

    # 2) 어두운 구간에 안 닿는 중간 밝기 램프(긴 단조 감소/증가)
    min_run = max(fade_min_frames, int(round(fps * 0.25)))
    i = 1
    while i < n:
        if i in used or abs(luma[i] - luma[i - 1]) < 0.4:
            i += 1
            continue
        sign = 1 if (luma[i] - luma[i - 1]) > 0 else -1
        start = i - 1
        j = i
        while j + 1 < n and (j - start) < fade_span and (j + 1) not in used:
            dd = luma[j + 1] - luma[j]
            if dd * sign < 0.4:
                break
            j += 1
        end = j
        length = end - start + 1
        total = luma[end] - luma[start]
        if length >= min_run and abs(total) >= 25.0 and start >= 1:
            # 장면 컷 직후의 단순 밝기 점프는 제외: 램프 안 인접 프레임 급변(≥40)이 없어야 함
            diffs = [abs(luma[k] - luma[k - 1]) for k in range(start + 1, end + 1)]
            if diffs and max(diffs) < 40.0:
                out.append({
                    "type": "fade_out" if total < 0 else "fade_in",
                    "start_frame": start, "end_frame": end + 1,
                    "start_s": _r3(start / fps), "end_s": _r3((end + 1) / fps),
                    "duration_frames": end + 1 - start, "duration_s": _r3((end + 1 - start) / fps),
                    "luma_from": _r3(luma[start]), "luma_to": _r3(luma[end]),
                    "over_black": False,
                })
                used.update(range(start, end + 1))
        i = max(i + 1, end + 1)

    out.sort(key=lambda e: (e["start_frame"], 0 if e["type"] == "fade_out" else 1))
    for k, e in enumerate(out):
        e["timecode"] = _tc(e["start_s"], fps)
        e["index"] = k
    return out


# ── PySceneDetect 실행 ─────────────────────────────────────────────────────
def _build_detector(name: str, p: dict[str, Any], thresholds: dict[str, float]):
    if name == "content":
        return ContentDetector(threshold=float(thresholds["content"]), min_scene_len=int(p["min_scene_len"]))
    if name == "adaptive":
        return AdaptiveDetector(adaptive_threshold=float(thresholds["adaptive"]),
                                min_scene_len=int(p["min_scene_len"]), window_width=2, min_content_val=15.0)
    if name == "threshold":
        return ThresholdDetector(threshold=float(thresholds["threshold"]),
                                 min_scene_len=int(p["min_scene_len"]), fade_bias=float(p.get("fade_bias", 0.0)),
                                 add_final_scene=False)
    raise ValueError(f"알 수 없는 감지기: {name!r}")


def _scenedetect_pass(path: str, det_name: str, p: dict[str, Any], thresholds: dict[str, float],
                      meta: dict[str, Any]) -> dict[str, Any]:
    """PySceneDetect 감지기 1종 실행 → scenes/cuts/events/metrics 반환."""
    fps = float(meta.get("fps") or 24.0)
    n_meta = int(meta.get("frames") or 0)
    video = open_video(path)
    stats = StatsManager()
    sm = SceneManager(stats_manager=stats)
    det = _build_detector(det_name, p, thresholds)
    sm.add_detector(det)
    sm.detect_scenes(video, show_progress=False)
    scene_list = sm.get_scene_list()
    total_frames = int(video.duration.frame_num) if video.duration is not None else n_meta
    if not scene_list and total_frames > 0:
        scene_list = [(video.base_timecode, video.duration)]

    # 프레임별 지표(0-based frame index → {metric: val})
    series: dict[str, dict[int, float]] = {}
    key_metrics: list[str] = []
    try:
        d = stats.to_dict()
        items = sorted(d.items(), key=lambda kv: int(getattr(kv[0], "frame_num", 0)))
        for fk, mv in items:
            fnum = int(getattr(fk, "frame_num", 0))
            for k, v in mv.items():
                base = k.split(" (")[0]
                series.setdefault(base, {})[fnum] = float(v)
        key_metrics = sorted(series.keys())
    except Exception:
        series = {}

    def _metric_at(name: str, frame: int) -> float:
        mp = series.get(name, {})
        if frame in mp:
            return float(mp[frame])
        # FrameTimecode frame_num 은 변화가 일어난 '새 프레임' 기준
        for off in (0, 1, -1):
            if frame + off in mp:
                return float(mp[frame + off])
        return 0.0

    # 장면 목록
    scenes: list[dict[str, Any]] = []
    for i, (s, e) in enumerate(scene_list):
        sf = int(s.frame_num) if hasattr(s, "frame_num") else int(s.get_frames())
        ef = int(e.frame_num) if hasattr(e, "frame_num") else int(e.get_frames())
        ss = float(s.seconds) if hasattr(s, "seconds") else float(s.get_seconds())
        es = float(e.seconds) if hasattr(e, "seconds") else float(e.get_seconds())
        scenes.append({
            "index": i,
            "start_frame": sf,
            "end_frame": ef,
            "start_s": _r3(ss),
            "end_s": _r3(es),
            "start_tc": s.get_timecode(),
            "end_tc": e.get_timecode(),
            "duration_s": _r3(es - ss),
            "frames": ef - sf,
        })
    # 마지막 장면 끝 보정(길이 메타와 어긋나면)
    if scenes and n_meta and scenes[-1]["end_frame"] < n_meta and abs(scenes[-1]["end_frame"] - n_meta) <= 2:
        scenes[-1]["end_frame"] = n_meta
        scenes[-1]["frames"] = n_meta - scenes[-1]["start_frame"]
        scenes[-1]["end_s"] = _r3(n_meta / fps)
        scenes[-1]["duration_s"] = _r3(scenes[-1]["end_s"] - scenes[-1]["start_s"])

    cut_frames = {sc["start_frame"] for sc in scenes[1:]}
    cuts: list[dict[str, Any]] = []
    for i, sc in enumerate(scenes[1:], start=1):
        f = sc["start_frame"]
        c: dict[str, Any] = {
            "index": i, "frame": f, "time_s": sc["start_s"], "timecode": sc["start_tc"],
        }
        if det_name in ("content", "adaptive"):
            c["content_val"] = _r3(_metric_at("content_val", f))
            c["delta_hue"] = _r3(_metric_at("delta_hue", f))
            c["delta_sat"] = _r3(_metric_at("delta_sat", f))
            c["delta_lum"] = _r3(_metric_at("delta_lum", f))
            if det_name == "adaptive":
                c["adaptive_ratio"] = _r3(_metric_at("adaptive_ratio", f))
        elif det_name == "threshold":
            c["average_rgb"] = _r3(_metric_at("average_rgb", f))
        cuts.append(c)

    # 강한 변화 피크(컷 목록 밖 → 화면 튐/플래시)
    events: list[dict[str, Any]] = []
    if det_name in ("content", "adaptive") and series:
        thr = float(thresholds["content"]) if det_name == "content" else float(thresholds["adaptive"])
        cv_series = series.get("content_val", {})
        if det_name == "adaptive":
            ar = series.get("adaptive_ratio", {})
            min_cv = float(p.get("adaptive_min_content_val", 15.0))
            peaks = sorted(f for f, v in cv_series.items()
                           if v >= min_cv and ar.get(f, 0.0) >= thr)
        else:
            peaks = sorted(f for f, v in cv_series.items() if v >= thr)
        # 컷에 이미 잡힌 피크는 제외
        residual = [f for f in peaks if f not in cut_frames]
        groups: list[list[int]] = []
        for f in residual:
            if groups and f - groups[-1][-1] <= int(p["flash_max_frames"]):
                groups[-1].append(f)
            else:
                groups.append([f])
        sorted_cuts = sorted(cut_frames)
        used_cuts: set[int] = set()
        for g in groups:
            f0, f1 = g[0], g[-1]
            # 플래시 한 짝: 바로 앞 컷(c) 직후 flash_max_frames 이내에 원래대로 돌아오는 급변(f0)
            pair_cut = None
            if len(g) == 1:
                for c in sorted_cuts:
                    if 0 < f0 - c <= int(p["flash_max_frames"]) and c not in used_cuts:
                        pair_cut = c
                        break
            if pair_cut is not None:
                used_cuts.add(pair_cut)
                start = pair_cut
                spikes = [{"frame": pair_cut, "content_val": _r3(cv_series.get(pair_cut, 0.0))}] + [
                    {"frame": f, "content_val": _r3(cv_series.get(f, 0.0))} for f in g]
                ev_type = "flash"
            elif len(g) >= 2:
                start = f0
                spikes = [{"frame": f, "content_val": _r3(cv_series.get(f, 0.0))} for f in g]
                ev_type = "flash"
            else:
                start = f0
                spikes = [{"frame": f, "content_val": _r3(cv_series.get(f, 0.0))} for f in g]
                ev_type = "jump"
            peak_val = max(cv_series.get(f, 0.0) for f in [start] + g)
            dur = f1 - start + 1
            ev = {
                "type": ev_type,
                "frame": start,
                "end_frame": f1,
                "time_s": _r3(start / fps),
                "timecode": _tc(start / fps, fps),
                "duration_frames": dur,
                "duration_s": _r3(dur / fps),
                "peak_content_val": _r3(peak_val),
                "spikes": spikes,
            }
            events.append(ev)
    events.sort(key=lambda e: e["frame"])
    for k, e in enumerate(events):
        e["index"] = k

    return {
        "detector": det_name,
        "scenes": scenes,
        "cuts": cuts,
        "events": events,
        "short_scenes": [sc for sc in scenes if sc["duration_s"] < float(p["min_ok_scene_s"])],
        "metric_series": {k: {str(f): _r3(v) for f, v in sorted(mp.items())} for k, mp in series.items()},
        "metric_keys": key_metrics,
    }


# ── OpenCV 폴백 ────────────────────────────────────────────────────────────
def _opencv_fallback(path: str, p: dict[str, Any], thresholds: dict[str, float], meta: dict[str, Any],
                     sample_width: int = 270) -> dict[str, Any]:
    """PySceneDetect 미설치 시: 그레이 MAD + HSV 히스토그램 상관으로 컷/피크를 추정."""
    fps = float(meta.get("fps") or 24.0)
    cap = cv2.VideoCapture(path)
    frames: list[np.ndarray] = []
    if cap.isOpened():
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            nh = max(2, int(round(h * sample_width / max(1, w))))
            frames.append(cv2.resize(fr, (sample_width, nh), interpolation=cv2.INTER_AREA))
        cap.release()
    if not frames:
        raise RuntimeError(f"프레임을 읽지 못했습니다: {path}")
    n = len(frames)
    content_val: dict[int, float] = {}
    mad: dict[int, float] = {}
    hist_diff: dict[int, float] = {}
    prev_hist = None
    prev_gray = None
    for i, fr in enumerate(frames):
        small = cv2.resize(fr, (90, max(2, int(round(fr.shape[0] * 90 / fr.shape[1])))), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            md = float(np.abs(gray - prev_gray).mean())
            hd = max(0.0, 1.0 - corr)
            mad[i] = md
            hist_diff[i] = hd
            content_val[i] = min(255.0, md * 0.6 + hd * 90.0)
        prev_hist = hist
        prev_gray = gray

    thr = float(p.get("fallback_mad_cut", thresholds["content"]))
    min_len = int(p.get("fallback_min_scene_len", 12))
    cut_list: list[int] = []
    last = 0
    for i in sorted(content_val):
        if content_val[i] >= thr and (i - last) >= min_len:
            cut_list.append(i)
            last = i
    bounds = [0] + cut_list + [n]
    scenes: list[dict[str, Any]] = []
    for i in range(len(bounds) - 1):
        sf, ef = bounds[i], bounds[i + 1]
        scenes.append({
            "index": i, "start_frame": sf, "end_frame": ef,
            "start_s": _r3(sf / fps), "end_s": _r3(ef / fps),
            "start_tc": _tc(sf / fps, fps), "end_tc": _tc(ef / fps, fps),
            "duration_s": _r3((ef - sf) / fps), "frames": ef - sf,
        })
    cuts = []
    for i, f in enumerate(cut_list, start=1):
        cuts.append({
            "index": i, "frame": f, "time_s": _r3(f / fps), "timecode": _tc(f / fps, fps),
            "content_val": _r3(content_val.get(f, 0.0)), "mad": _r3(mad.get(f, 0.0)),
            "hist_diff": _r3(hist_diff.get(f, 0.0)),
        })
    peaks = sorted(f for f, v in content_val.items() if v >= thr)
    cut_set = set(cut_list)
    residual = [f for f in peaks if f not in cut_set]
    groups: list[list[int]] = []
    for f in residual:
        if groups and f - groups[-1][-1] <= int(p["flash_max_frames"]):
            groups[-1].append(f)
        else:
            groups.append([f])
    used_cuts: set[int] = set()
    events = []
    for g in groups:
        f0, f1 = g[0], g[-1]
        pair_cut = None
        if len(g) == 1:
            for c in cut_list:
                if 0 < f0 - c <= int(p["flash_max_frames"]) and c not in used_cuts:
                    pair_cut = c
                    break
        if pair_cut is not None:
            used_cuts.add(pair_cut)
            start = pair_cut
            spikes = [{"frame": pair_cut, "content_val": _r3(content_val.get(pair_cut, 0.0))}] + [
                {"frame": f, "content_val": _r3(content_val.get(f, 0.0))} for f in g]
            ev_type = "flash"
        elif len(g) >= 2:
            start = f0
            spikes = [{"frame": f, "content_val": _r3(content_val.get(f, 0.0))} for f in g]
            ev_type = "flash"
        else:
            start = f0
            spikes = [{"frame": f, "content_val": _r3(content_val.get(f, 0.0))} for f in g]
            ev_type = "jump"
        dur = f1 - start + 1
        events.append({
            "type": ev_type, "frame": start, "end_frame": f1,
            "time_s": _r3(start / fps), "timecode": _tc(start / fps, fps),
            "duration_frames": dur, "duration_s": _r3(dur / fps),
            "peak_content_val": _r3(max(content_val.get(f, 0.0) for f in [start] + g)),
            "spikes": spikes,
        })
    for k, e in enumerate(events):
        e["index"] = k
    return {
        "detector": "opencv_fallback",
        "scenes": scenes,
        "cuts": cuts,
        "events": events,
        "short_scenes": [sc for sc in scenes if sc["duration_s"] < float(p["min_ok_scene_s"])],
        "metric_series": {"content_val": {str(f): _r3(v) for f, v in sorted(content_val.items())},
                          "mad": {str(f): _r3(v) for f, v in sorted(mad.items())},
                          "hist_diff": {str(f): _r3(v) for f, v in sorted(hist_diff.items())}},
        "metric_keys": ["content_val", "mad", "hist_diff"],
    }


# ── 메인 분석 ──────────────────────────────────────────────────────────────
def _merge_defaults(p: dict[str, Any] | None) -> dict[str, Any]:
    d = dict(DEFAULTS)
    if p:
        for k, v in p.items():
            if v is not None:
                d[k] = v
    return d


def analyze(video_path: str, detector: str | None = None, threshold: float | None = None,
            min_scene_len: int | None = None, thresholds: dict[str, float] | None = None,
            force_fallback: bool = False, json_out: str | None = None,
            **kwargs: Any) -> dict[str, Any]:
    """장면 전환/화면 튐/페이드를 분석해 보고서 dict 반환.

    detector: content | adaptive | threshold | all (기본 content)
    threshold: 선택한 감지기의 임계값(미지정 시 기본값 content 27 · adaptive 3 · threshold 12).
               detector="all" 이면 각 감지기 기본값 사용.
    """
    p = _merge_defaults(kwargs)
    det = (detector or p["detector"]).lower()
    if det not in ("content", "adaptive", "threshold", "all"):
        raise ValueError(f"알 수 없는 감지기: {det!r} (content/adaptive/threshold/all)")
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    base_thr = dict(DETECTOR_THRESHOLDS)
    if thresholds:
        base_thr.update({k: float(v) for k, v in thresholds.items() if v is not None})
    if threshold is not None:
        if det != "all":
            base_thr[det] = float(threshold)
        else:
            base_thr = {k: float(threshold) for k in base_thr}
    meta = probe_video(video_path)
    fps = float(meta.get("fps") or 24.0)

    use_sd = bool(HAVE_SCENEDETECT) and not force_fallback and os.environ.get("VIDEO_KIT_SCENE_FORCE_FALLBACK") != "1"
    luma, luma_fps = _luma_profile(video_path, int(p["luma_width"]))
    if luma_fps <= 0:
        luma_fps = fps
    fades = detect_fades(luma, luma_fps, black_level=float(p["black_level"]),
                         fade_min_frames=int(p["fade_min_frames"]), fade_step=float(p["fade_step"]),
                         fade_span=int(p["fade_span"]))
    if luma:
        p["_luma_frames"] = len(luma)

    det_names = ["content", "adaptive", "threshold"] if det == "all" else [det]
    per_det: dict[str, Any] = {}
    for name in det_names:
        if use_sd:
            per_det[name] = _scenedetect_pass(video_path, name, p, base_thr, meta)
        else:
            per_det[name] = _opencv_fallback(video_path, p, base_thr, meta)

    engine = "scenedetect" if use_sd else "opencv_fallback"
    fallback_reason = None
    if not use_sd:
        if force_fallback or os.environ.get("VIDEO_KIT_SCENE_FORCE_FALLBACK") == "1":
            fallback_reason = "PySceneDetect 강제 폴백 (VIDEO_KIT_SCENE_FORCE_FALLBACK)"
        else:
            fallback_reason = "scenedetect 패키지 미설치 — pip install scenedetect (opencv-python-headless 환경이면 --no-deps)"

    # 주 감지기 = 첫 번째
    main_name = det_names[0]
    main = per_det[main_name]

    # 통합 이벤트: 주 감지기 flash/jump + 페이드.
    # 페이드 램프 구간의 content_val 스파이크(검정↔색 채도 델타 아티팩트)는 jump 로 중복 보고하지 않는다.
    fade_ranges = [(fd["start_frame"] - 1, fd["end_frame"] + 1) for fd in fades]

    def _in_fade(f: int) -> bool:
        return any(lo <= f <= hi for lo, hi in fade_ranges)

    main_events = [e for e in main["events"] if not _in_fade(e["frame"])]
    events: list[dict[str, Any]] = [dict(e) for e in main_events]
    for fd in fades:
        e = dict(fd)
        e["type"] = fd["type"]
        events.append(e)
    events.sort(key=lambda e: e.get("frame", e.get("start_frame", 0)))
    for k, e in enumerate(events):
        e["index"] = k

    counts = {
        "scenes": len(main["scenes"]),
        "cuts": len(main["cuts"]),
        "flash": sum(1 for e in main_events if e["type"] == "flash"),
        "jump": sum(1 for e in main_events if e["type"] == "jump"),
        "fade": len(fades),
        "fade_out": sum(1 for e in fades if e["type"] == "fade_out"),
        "fade_in": sum(1 for e in fades if e["type"] == "fade_in"),
        "short_scenes": len(main["short_scenes"]),
    }
    if det == "all":
        counts["by_detector"] = {k: {"scenes": len(v["scenes"]), "cuts": len(v["cuts"]),
                                     "flash": sum(1 for e in v["events"] if e["type"] == "flash"),
                                     "jump": sum(1 for e in v["events"] if e["type"] == "jump")}
                                 for k, v in per_det.items()}

    # 판정
    verdict = "PASS"
    reasons: list[str] = []

    def _up(level: str, msg: str):
        nonlocal verdict
        order = {"PASS": 0, "WARN": 1, "FAIL": 2}
        if order[level] > order[verdict]:
            verdict = level
        reasons.append(f"{level}: {msg}")

    if counts["flash"] >= int(p["flash_fail"]):
        _up("FAIL", f"컷 목록 밖 화면 플래시/왕복 튐 {counts['flash']}건 (≥{p['flash_fail']})")
    elif counts["flash"] >= int(p["flash_warn"]):
        _up("WARN", f"화면 플래시/왕복 튐 {counts['flash']}건 — 수동 확인 필요")
    if counts["jump"] >= int(p["jump_fail"]):
        _up("FAIL", f"단발 화면 급변(jump) {counts['jump']}건 (≥{p['jump_fail']})")
    elif counts["jump"] >= int(p["jump_warn"]):
        _up("WARN", f"단발 화면 급변(jump) {counts['jump']}건 — 수동 확인 필요")
    if counts["short_scenes"] >= 3:
        _up("FAIL", f"짧은 장면(<{p['min_ok_scene_s']}s) {counts['short_scenes']}개")
    elif counts["short_scenes"] >= 1:
        _up("WARN", f"짧은 장면(<{p['min_ok_scene_s']}s) {counts['short_scenes']}개: "
                    + ", ".join(f"f{sc['start_frame']}({sc['duration_s']}s)" for sc in main["short_scenes"][:5]))
    if int(p["max_cuts"]) > 0 and counts["cuts"] > int(p["max_cuts"]):
        _up("WARN", f"컷 {counts['cuts']}건 > 허용 {p['max_cuts']}건")
    if p.get("strict_fade") and counts["fade"] > 0:
        _up("WARN", f"페이드 {counts['fade']}건 (strict_fade)")
    if not reasons:
        reasons.append(f"PASS: 장면 {counts['scenes']}개 · 컷 {counts['cuts']}건 · 플래시/급변 0 · "
                       f"짧은 장면 0" + (f" · 페이드 {counts['fade']}건(참고)" if counts["fade"] else ""))

    rep: dict[str, Any] = {
        "tool": "scene_cut_qc",
        "input": video_path,
        "video": {k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration_s", "codec", "has_audio", "bytes")},
        "engine": engine,
        "scenedetect_version": SCENEDETECT_VERSION if use_sd else None,
        "fallback_reason": fallback_reason,
        "detector": det,
        "thresholds": {
            "detector_thresholds": base_thr, "min_scene_len": int(p["min_scene_len"]),
            "flash_max_frames": int(p["flash_max_frames"]), "min_ok_scene_s": p["min_ok_scene_s"],
            "black_level": p["black_level"], "fade_min_frames": int(p["fade_min_frames"]),
            "fade_step": p["fade_step"], "fade_span": int(p["fade_span"]),
            "flash_warn": int(p["flash_warn"]), "flash_fail": int(p["flash_fail"]),
            "jump_warn": int(p["jump_warn"]), "jump_fail": int(p["jump_fail"]),
            "max_cuts": int(p["max_cuts"]), "strict_fade": bool(p.get("strict_fade", False)),
            "adaptive_window": 2, "adaptive_min_content_val": 15.0,
            "fallback_min_scene_len": int(p["fallback_min_scene_len"]),
            "fallback_content_threshold": float(p["fallback_mad_cut"]),
        },
        "scenes": main["scenes"],
        "cuts": main["cuts"],
        "fades": fades,
        "events": events,
        "counts": counts,
        "verdict": verdict,
        "reasons": reasons,
        "luma_profile": [round(x, 2) for x in luma],
        "metric_series": main["metric_series"],
    }
    if det == "all":
        rep["detectors"] = {k: {kk: vv for kk, vv in v.items() if kk != "metric_series"} for k, v in per_det.items()}
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)) or ".", exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep["json_out"] = json_out
    return rep


# ── 콘솔 요약 ──────────────────────────────────────────────────────────────
def _fmt(rep: dict[str, Any]) -> str:
    v = rep["video"]
    c = rep["counts"]
    lines = [
        f"scene_cut_qc — {rep['verdict']}  [{rep['engine']} · detector={rep['detector']}"
        + (f" · scenedetect {rep['scenedetect_version']}" if rep.get("scenedetect_version") else "") + "]",
        f"  input : {rep['input']}  ({v.get('width')}x{v.get('height')} · {v.get('fps')}fps · "
        f"{v.get('frames')}f · {v.get('duration_s')}s)",
        f"  counts: scenes={c['scenes']} cuts={c['cuts']} flash={c['flash']} jump={c['jump']} "
        f"fade={c['fade']} (out {c['fade_out']}/in {c['fade_in']}) short_scenes={c['short_scenes']}",
    ]
    if rep.get("fallback_reason"):
        lines.append(f"  fallback: {rep['fallback_reason']}")
    if rep.get("detector") == "all" and "by_detector" in c:
        for k, vv in c["by_detector"].items():
            lines.append(f"    [{k:9s}] scenes={vv['scenes']} cuts={vv['cuts']} flash={vv['flash']} jump={vv['jump']}")
    lines.append("  scenes:")
    for sc in rep["scenes"][:40]:
        lines.append(f"    #{sc['index']:>2d}  {sc['start_tc']} → {sc['end_tc']}  "
                     f"f{sc['start_frame']:>4d}–{sc['end_frame']:<4d}  {sc['duration_s']:>6.2f}s")
    if len(rep["scenes"]) > 40:
        lines.append(f"    … 외 {len(rep['scenes']) - 40}장면")
    if rep["events"]:
        lines.append("  events:")
        for e in rep["events"][:30]:
            if e["type"] in ("fade_out", "fade_in"):
                lines.append(f"    {e['timecode']} {e['type']:<8s} f{e['start_frame']:>4d}–{e['end_frame']:<4d} "
                             f"{e['duration_s']:>5.2f}s  luma {e['luma_from']:.1f}→{e['luma_to']:.1f}"
                             + ("" if e.get("over_black") else "  (mid-luma)"))
            else:
                lines.append(f"    {e['timecode']} {e['type']:<8s} f{e['frame']:>4d}–{e['end_frame']:<4d} "
                             f"{e['duration_frames']}f  peak content_val {e['peak_content_val']:.1f}")
        if len(rep["events"]) > 30:
            lines.append(f"    … 외 {len(rep['events']) - 30}건")
    for r in rep["reasons"]:
        lines.append("  · " + r)
    if rep.get("json_out"):
        lines.append(f"  json_out : {rep['json_out']}")
    lines.append("# Guide & Templates: https://kmong.com/gig/929015")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PySceneDetect 기반 장면 전환·화면 튐·페이드 자동 검수")
    ap.add_argument("-i", "--in", dest="inp", required=True, help="입력 영상(.mp4)")
    ap.add_argument("--json", dest="json_out", default=None, help="리포트 JSON 출력 경로")
    ap.add_argument("--detector", default="content", choices=["content", "adaptive", "threshold", "all"],
                    help="감지기 (기본 content)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="감지기 임계값 (기본 content 27.0 · adaptive 3.0 · threshold 12.0)")
    ap.add_argument("--content-threshold", type=float, default=None, help="content 감지기 임계값 개별 지정")
    ap.add_argument("--adaptive-threshold", type=float, default=None, help="adaptive 감지기 임계값 개별 지정")
    ap.add_argument("--fade-threshold", type=float, default=None, help="threshold 감지기 임계값 개별 지정")
    ap.add_argument("--min-scene-len", type=int, default=None, help="최소 장면 길이(프레임, 기본 15)")
    ap.add_argument("--flash-max-frames", type=int, default=None, help="flash(왕복)로 묶을 최대 간격(기본 8)")
    ap.add_argument("--min-ok-scene", type=float, default=None, help="허용 최소 장면 길이 초(기본 0.25)")
    ap.add_argument("--black-level", type=float, default=None, help="페이드 어두운 기준 luma(기본 16)")
    ap.add_argument("--fade-min-frames", type=int, default=None, help="페이드 램프 최소 프레임(기본 4)")
    ap.add_argument("--fade-step", type=float, default=None, help="페이드 프레임당 최소 luma 변화(기본 1.5)")
    ap.add_argument("--max-cuts", type=int, default=None, help="허용 컷 수(0=무제한)")
    ap.add_argument("--strict-fade", action="store_true", help="페이드도 WARN 으로 판정")
    ap.add_argument("--fallback", action="store_true", help="PySceneDetect 없이 OpenCV 폴백 강제")
    a = ap.parse_args(list(argv) if argv is not None else None)
    th: dict[str, float] = {}
    if a.content_threshold is not None:
        th["content"] = a.content_threshold
    if a.adaptive_threshold is not None:
        th["adaptive"] = a.adaptive_threshold
    if a.fade_threshold is not None:
        th["threshold"] = a.fade_threshold
    kw: dict[str, Any] = {}
    if a.min_scene_len is not None:
        kw["min_scene_len"] = a.min_scene_len
    if a.flash_max_frames is not None:
        kw["flash_max_frames"] = a.flash_max_frames
    if a.min_ok_scene is not None:
        kw["min_ok_scene_s"] = a.min_ok_scene
    if a.black_level is not None:
        kw["black_level"] = a.black_level
    if a.fade_min_frames is not None:
        kw["fade_min_frames"] = a.fade_min_frames
    if a.fade_step is not None:
        kw["fade_step"] = a.fade_step
    if a.max_cuts is not None:
        kw["max_cuts"] = a.max_cuts
    if a.strict_fade:
        kw["strict_fade"] = True
    rep = analyze(a.inp, detector=a.detector, threshold=a.threshold, thresholds=th or None,
                  force_fallback=a.fallback, json_out=a.json_out, **kw)
    print(_fmt(rep))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
