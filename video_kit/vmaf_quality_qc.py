"""vmaf_quality_qc — ffmpeg-quality-metrics / VMAF 기반 화질 자동 검증 (PSNR · SSIM · VMAF).

기준 영상(ref)과 변환·압축 영상(dist)을 비교해 **프레임별 화질 점수**와 **오프라인 HTML/JSON 리포트**를
만든다. 업스케일·재인코딩·압축이 실제로 화질을 유지/향상했는지 숫자로 확인할 때 사용한다.

  · 엔진: ffmpeg-quality-metrics 3.15.0 (MIT) + FFmpeg 내장 psnr/ssim/libvmaf 필터
  · libvmaf 미지원 FFmpeg 이면 VMAF 를 자동 제외하고 PSNR·SSIM 만으로 폴백(사유를 JSON 에 기록)
  · 해상도가 다르면 dist 를 ref 해상도로 스케일해서 비교(ffmpeg-quality-metrics 기본 동작)

import API
    from video_kit import vmaf_quality_qc as vq

    rep = vq.analyze("orig.mp4", "encoded.mp4", json_out="q.json", html_out="q.html")
    print(rep["verdict"], rep["metrics"]["vmaf"]["mean"])

CLI
    python3 -m video_kit.vmaf_quality_qc --ref orig.mp4 --dist encoded.mp4 --json q.json --html q.html
    python3 -m video_kit.vmaf_quality_qc --ref orig.mp4 --sample-crf 32 --json q.json --html q.html
    python3 -m video_kit.vmaf_quality_qc --check
"""

from __future__ import annotations

import argparse
import datetime
import html as _html
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable

try:  # 패키지로 실행 / 직접 실행 모두 지원
    from .video_upscale_fps_kit import probe_video
except Exception:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from video_upscale_fps_kit import probe_video

try:
    import ffmpeg_quality_metrics as _fqm
    from ffmpeg_quality_metrics import FfmpegQualityMetrics

    HAVE_FQM = True
    FQM_VERSION = getattr(_fqm, "__version__", "unknown")
except Exception:  # pragma: no cover
    HAVE_FQM = False
    FQM_VERSION = None
    FfmpegQualityMetrics = None  # type: ignore

__all__ = [
    "DEFAULTS", "check_tools", "analyze", "make_sample", "write_html", "main",
    "HAVE_FQM", "FQM_VERSION",
]

DEFAULTS: dict[str, Any] = {
    "metrics": ["psnr", "ssim", "vmaf"],
    "scaling_algorithm": "bicubic",
    "threads": 0,
    "num_frames": None,
    "start_offset": None,
    "dist_delay": 0.0,
    "framerate": None,
    # 판정 기준(평균값 기준). VMAF: 넷플릭스 권장 93=시각적 무손실, 80=양호
    "vmaf_pass": 93.0, "vmaf_warn": 80.0,
    "ssim_pass": 0.98, "ssim_warn": 0.90,
    "psnr_pass": 40.0, "psnr_warn": 30.0,
}

_METRIC_LABEL = {"vmaf": "VMAF", "psnr": "PSNR (dB)", "ssim": "SSIM"}


# ── 도구 점검 ──────────────────────────────────────────────────────────────
def check_tools(ffmpeg_path: str = "ffmpeg") -> dict[str, Any]:
    """ffmpeg 버전·필터(psnr/ssim/libvmaf)와 ffmpeg-quality-metrics 설치 상태."""
    info: dict[str, Any] = {
        "ffmpeg": shutil.which(ffmpeg_path),
        "ffmpeg_version": None,
        "filters": {"psnr": False, "ssim": False, "libvmaf": False},
        "libvmaf": False,
        "ffmpeg_quality_metrics": FQM_VERSION if HAVE_FQM else None,
    }
    if not info["ffmpeg"]:
        return info
    try:
        v = subprocess.run([ffmpeg_path, "-hide_banner", "-version"], capture_output=True, text=True, timeout=30)
        info["ffmpeg_version"] = (v.stdout or v.stderr).splitlines()[0].strip() if (v.stdout or v.stderr) else None
        conf = "\n".join(v.stdout.splitlines()[:6])
        info["configure_enable_libvmaf"] = "--enable-libvmaf" in conf
    except Exception:
        pass
    try:
        f = subprocess.run([ffmpeg_path, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30)
        txt = f.stdout or ""
        for line in txt.splitlines():
            parts = line.split()
            # 필터 목록 라인 형식: " .. libvmaf   VV->V   Calculate ..."
            if len(parts) >= 3 and parts[1] in ("psnr", "ssim", "libvmaf") and "->" in parts[2]:
                info["filters"][parts[1]] = True
            elif len(parts) >= 3 and parts[0] in ("psnr", "ssim", "libvmaf") and "->" in parts[1]:
                info["filters"][parts[0]] = True
    except Exception:
        pass
    info["libvmaf"] = bool(info["filters"].get("libvmaf"))
    return info


# ── 재인코딩 샘플 생성 ─────────────────────────────────────────────────────
def make_sample(ref: str, out_path: str, crf: int = 32, preset: str = "veryfast",
                max_duration_s: float | None = None, scale_width: int | None = None) -> str:
    """기준 영상을 libx264 로 재인코딩한 비교용 샘플을 만든다(압축 열화 검증용)."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", ref]
    if max_duration_s:
        cmd += ["-t", str(max_duration_s)]
    vf = []
    if scale_width:
        vf.append(f"scale={int(scale_width)}:-2:flags=lanczos")
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)), "-pix_fmt", "yuv420p"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-c:a", "copy", "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True)
    return out_path


# ── 통계 ───────────────────────────────────────────────────────────────────
def _perc(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * q
    lo = int(math.floor(k))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def _stats(vals: list[float], harmonic: bool = False) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"count": 0}
    sv = sorted(clean)
    out: dict[str, Any] = {
        "count": len(clean),
        "mean": round(sum(clean) / len(clean), 4),
        "min": round(sv[0], 4),
        "max": round(sv[-1], 4),
        "median": round(_perc(sv, 0.5), 4),
        "p5": round(_perc(sv, 0.05), 4),
        "p95": round(_perc(sv, 0.95), 4),
    }
    if harmonic:
        pos = [v for v in clean if v > 0]
        if pos:
            out["harmonic_mean"] = round(len(pos) / sum(1.0 / v for v in pos), 4)
        # 최악 프레임 5개
        worst = sorted(range(len(vals)), key=lambda i: (vals[i] if vals[i] is not None else 1e9))[:5]
        out["worst_frames"] = [{"frame": int(i), "value": round(float(vals[i]), 4)} for i in worst]
    return out


# ── 메인 분석 ──────────────────────────────────────────────────────────────
def analyze(ref: str, dist: str, metrics: list[str] | None = None, scaling_algorithm: str | None = None,
            threads: int | None = None, num_frames: int | None = None, start_offset: str | None = None,
            dist_delay: float | None = None, framerate: float | None = None,
            vmaf_model_path: str | None = None, json_out: str | None = None,
            html_out: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """ref(기준) vs dist(변환/압축) 화질 지표 계산 → 리포트 dict.

    metrics 기본: ["psnr", "ssim", "vmaf"]. libvmaf 미지원이면 vmaf 자동 제외 + 사유 기록.
    """
    p = dict(DEFAULTS)
    if metrics:
        p["metrics"] = list(metrics)
    for k in ("scaling_algorithm", "threads", "num_frames", "start_offset", "dist_delay", "framerate",
              "vmaf_pass", "vmaf_warn", "ssim_pass", "ssim_warn", "psnr_pass", "psnr_warn"):
        if kwargs.get(k) is not None:
            p[k] = kwargs[k]
    if scaling_algorithm is not None:
        p["scaling_algorithm"] = scaling_algorithm
    if threads is not None:
        p["threads"] = int(threads)
    if num_frames is not None:
        p["num_frames"] = int(num_frames)
    if start_offset is not None:
        p["start_offset"] = start_offset
    if dist_delay is not None:
        p["dist_delay"] = float(dist_delay)
    if framerate is not None:
        p["framerate"] = float(framerate)

    if not os.path.exists(ref):
        raise FileNotFoundError(ref)
    if not os.path.exists(dist):
        raise FileNotFoundError(dist)
    if not HAVE_FQM:
        raise RuntimeError("ffmpeg-quality-metrics 패키지가 없습니다. `pip install ffmpeg-quality-metrics` 후 다시 실행하세요.")

    tools = check_tools()
    requested = [m.lower() for m in p["metrics"]]
    requested = [m for m in requested if m in ("psnr", "ssim", "vmaf")]
    if not requested:
        raise ValueError("metrics 가 비어 있습니다 (psnr/ssim/vmaf 중 하나 이상)")
    skipped: dict[str, str] = {}
    used = list(requested)
    if "vmaf" in used and not tools["libvmaf"]:
        used.remove("vmaf")
        skipped["vmaf"] = "FFmpeg 에 libvmaf 필터가 없어 VMAF 를 제외하고 PSNR·SSIM 만 계산했습니다 (--enable-libvmaf 빌드 필요)."
    if not tools["filters"].get("psnr") and "psnr" in used:
        used.remove("psnr")
        skipped["psnr"] = "FFmpeg 에 psnr 필터가 없습니다."
    if not tools["filters"].get("ssim") and "ssim" in used:
        used.remove("ssim")
        skipped["ssim"] = "FFmpeg 에 ssim 필터가 없습니다."
    for m in ("vif", "msad"):
        if m in requested and m not in used:
            used.append(m)
    if not used:
        raise RuntimeError("사용 가능한 화질 지표 필터가 없습니다 (ffmpeg psnr/ssim/libvmaf 미지원).")

    ref_meta = probe_video(ref)
    dist_meta = probe_video(dist)
    res_note = None
    if (ref_meta.get("width"), ref_meta.get("height")) != (dist_meta.get("width"), dist_meta.get("height")):
        res_note = (f"해상도 다름: ref {ref_meta['width']}x{ref_meta['height']} · "
                    f"dist {dist_meta['width']}x{dist_meta['height']} → dist 를 ref 해상도로 스케일({p['scaling_algorithm']}) 후 비교")

    kw: dict[str, Any] = dict(
        ref=ref, dist=dist, scaling_algorithm=str(p["scaling_algorithm"]), threads=int(p["threads"]),
        num_frames=p["num_frames"], start_offset=p["start_offset"], dist_delay=float(p["dist_delay"]),
        framerate=p["framerate"],
    )
    if vmaf_model_path:
        kw["vmaf_model_path"] = vmaf_model_path
    fqm = FfmpegQualityMetrics(**kw)
    results = fqm.calculate(used)  # {metric: [per-frame dict...]}

    # 프레임별 대표 시리즈
    series: dict[str, list[float]] = {}
    for m in used:
        rows = results.get(m) or []
        if m == "psnr":
            series[m] = [float(r.get("psnr_avg", float("nan"))) for r in rows]
        elif m == "ssim":
            series[m] = [float(r.get("ssim_avg", float("nan"))) for r in rows]
        elif m == "vmaf":
            series[m] = [float(r.get("vmaf", float("nan"))) for r in rows]
        elif m == "vif":
            # scale_0..3 평균
            series[m] = [sum(float(r.get(f"scale_{i}", 0.0)) for i in range(4)) / 4.0 for r in rows]
        elif m == "msad":
            series[m] = [float(r.get("msad", r.get("msad_avg", 0.0))) for r in rows]
    n_frames = max((len(v) for v in series.values()), default=0)

    per_frame_json: dict[str, list[float]] = {}
    stat_blocks: dict[str, dict[str, Any]] = {}
    for m in used:
        vals = series.get(m, [])
        st = _stats(vals, harmonic=(m == "vmaf"))
        # 최악 프레임에 시각 정보 추가
        if "worst_frames" in st:
            fps = float(ref_meta.get("fps") or 24.0)
            for w in st["worst_frames"]:
                w["time_s"] = round(w["frame"] / fps, 3)
        stat_blocks[m] = st
        per_frame_json[m] = [None if (v is None or not math.isfinite(v)) else round(float(v), 4) for v in vals]

    # 판정
    verdict = "PASS"
    reasons: list[str] = []
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}

    def _up(level: str, msg: str) -> None:
        nonlocal verdict
        if order[level] > order[verdict]:
            verdict = level
        reasons.append(f"{level}: {msg}")

    metric_verdict: dict[str, str] = {}
    for m in used:
        st = stat_blocks.get(m, {})
        if not st.get("count"):
            continue
        mean = float(st["mean"])
        if m == "vmaf":
            vp, vw = float(p["vmaf_pass"]), float(p["vmaf_warn"])
            if mean >= vp:
                metric_verdict[m] = "PASS"
            elif mean >= vw:
                metric_verdict[m] = "WARN"
                _up("WARN", f"VMAF 평균 {mean:.1f} < PASS 기준 {vp:g} (최소 {st['min']:.1f}) — 압축/변환 열화 확인")
            else:
                metric_verdict[m] = "FAIL"
                _up("FAIL", f"VMAF 평균 {mean:.1f} < WARN 기준 {vw:g} (최소 {st['min']:.1f}) — 화질 열화 심각")
        elif m == "ssim":
            sp, sw = float(p["ssim_pass"]), float(p["ssim_warn"])
            if mean >= sp:
                metric_verdict[m] = "PASS"
            elif mean >= sw:
                metric_verdict[m] = "WARN"
                _up("WARN", f"SSIM 평균 {mean:.4f} < PASS 기준 {sp:g}")
            else:
                metric_verdict[m] = "FAIL"
                _up("FAIL", f"SSIM 평균 {mean:.4f} < WARN 기준 {sw:g}")
        elif m == "psnr":
            pp, pw = float(p["psnr_pass"]), float(p["psnr_warn"])
            if mean >= pp:
                metric_verdict[m] = "PASS"
            elif mean >= pw:
                metric_verdict[m] = "WARN"
                _up("WARN", f"PSNR 평균 {mean:.2f}dB < PASS 기준 {pp:g}dB")
            else:
                metric_verdict[m] = "FAIL"
                _up("FAIL", f"PSNR 평균 {mean:.2f}dB < WARN 기준 {pw:g}dB")
        else:
            metric_verdict[m] = "INFO"
    if not reasons:
        parts = []
        for m in used:
            st = stat_blocks[m]
            if not st.get("count"):      # 값이 모두 비유한(예: 동일 파일 비교의 PSNR=inf) 이면 건너뜀
                continue
            if m == "vmaf":
                parts.append(f"VMAF 평균 {st['mean']:.1f} (최소 {st['min']:.1f})")
            elif m == "ssim":
                parts.append(f"SSIM 평균 {st['mean']:.4f}")
            elif m == "psnr":
                parts.append(f"PSNR 평균 {st['mean']:.2f}dB")
        reasons.append("PASS: " + (" · ".join(parts) if parts else "측정 가능한 유한 지표 없음"))

    rep: dict[str, Any] = {
        "tool": "vmaf_quality_qc",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ref": ref,
        "dist": dist,
        "ref_video": {k: ref_meta.get(k) for k in ("width", "height", "fps", "frames", "duration_s", "codec", "bit_rate", "has_audio", "bytes")},
        "dist_video": {k: dist_meta.get(k) for k in ("width", "height", "fps", "frames", "duration_s", "codec", "bit_rate", "has_audio", "bytes")},
        "tools": tools,
        "metrics_requested": requested,
        "metrics_used": used,
        "metrics_skipped": skipped,
        "options": {
            "scaling_algorithm": p["scaling_algorithm"], "threads": p["threads"],
            "num_frames": p["num_frames"], "start_offset": p["start_offset"],
            "dist_delay": p["dist_delay"], "framerate": p["framerate"],
            "vmaf_model_path": vmaf_model_path,
        },
        "resolution_note": res_note,
        "frames_analyzed": n_frames,
        "metrics": stat_blocks,
        "metric_verdicts": metric_verdict,
        "thresholds": {"vmaf_pass": p["vmaf_pass"], "vmaf_warn": p["vmaf_warn"],
                       "ssim_pass": p["ssim_pass"], "ssim_warn": p["ssim_warn"],
                       "psnr_pass": p["psnr_pass"], "psnr_warn": p["psnr_warn"]},
        "verdict": verdict,
        "reasons": reasons,
        "per_frame": per_frame_json,
        "global_stats": fqm.get_global_stats(),
    }
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)) or ".", exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        rep["json_out"] = json_out
    if html_out:
        write_html(rep, html_out)
        rep["html_out"] = html_out
    return rep


# ── 오프라인 HTML 리포트 (외부 리소스 0 · 인라인 SVG) ──────────────────────
def _svg_line(values: list[float | None], fps: float, title: str, color: str,
              pass_line: float | None = None, warn_line: float | None = None,
              unit: str = "") -> str:
    W, H = 900, 230
    pl, pr, pt, pb = 56, 16, 30, 30
    cw, ch = W - pl - pr, H - pt - pb
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return f"<p>{_html.escape(title)}: 데이터 없음</p>"
    vmin, vmax = min(clean), max(clean)
    for t in (pass_line, warn_line):
        if t is not None and vmin > t > vmin - (vmax - vmin) * 0.5:
            vmin = t - (vmax - vmin) * 0.08
    pad = (vmax - vmin) * 0.08 or 1.0
    lo, hi = vmin - pad, vmax + pad
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        if v is None or not math.isfinite(v):
            continue
        x = pl + (cw * (i / max(1, n - 1)))
        y = pt + ch - (ch * (v - lo) / (hi - lo))
        pts.append(f"{x:.1f},{y:.1f}")
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{_html.escape(title)}" '
           f'style="background:#14171c;border:1px solid #2b313a;border-radius:8px">']
    # 가로 격자 + 라벨
    for k in range(5):
        yv = lo + (hi - lo) * k / 4
        y = pt + ch - ch * k / 4
        out.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl + cw}" y2="{y:.1f}" stroke="#2b313a" stroke-width="1"/>')
        out.append(f'<text x="{pl - 6}" y="{y + 4:.1f}" fill="#93a0b4" font-size="11" text-anchor="end">{yv:.4g}</text>')
    # 세로 격자(시간)
    dur = n / max(1e-6, fps)
    for k in range(5):
        i = int((n - 1) * k / 4)
        x = pl + cw * k / 4
        out.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt + ch}" stroke="#222831" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{pt + ch + 16}" fill="#93a0b4" font-size="11" text-anchor="middle">{i / max(1e-6, fps):.2f}s</text>')
    if pass_line is not None and lo < pass_line < hi:
        y = pt + ch - ch * (pass_line - lo) / (hi - lo)
        out.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl + cw}" y2="{y:.1f}" stroke="#46dc78" stroke-width="1" stroke-dasharray="5 4"/>')
        out.append(f'<text x="{pl + cw - 4}" y="{y - 4:.1f}" fill="#46dc78" font-size="11" text-anchor="end">PASS {pass_line:g}</text>')
    if warn_line is not None and lo < warn_line < hi:
        y = pt + ch - ch * (warn_line - lo) / (hi - lo)
        out.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl + cw}" y2="{y:.1f}" stroke="#ffbe3c" stroke-width="1" stroke-dasharray="5 4"/>')
        out.append(f'<text x="{pl + cw - 4}" y="{y - 4:.1f}" fill="#ffbe3c" font-size="11" text-anchor="end">WARN {warn_line:g}</text>')
    if pts:
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{" ".join(pts)}"/>')
    out.append(f'<text x="{pl}" y="19" fill="#e6ebf2" font-size="13" font-weight="600">{_html.escape(title)}</text>')
    out.append(f'<text x="{pl + cw}" y="19" fill="#93a0b4" font-size="11" text-anchor="end">'
               f'건수 {len(clean)} · 평균 {sum(clean) / len(clean):.4g}{_html.escape(unit)} · 최소 {min(clean):.4g} · 최대 {max(clean):.4g}</text>')
    out.append("</svg>")
    return "\n".join(out)


def write_html(rep: dict[str, Any], out_path: str) -> str:
    """자기완결형 HTML 리포트(외부 CSS/JS/폰트 없음)."""
    col = {"PASS": "#46dc78", "WARN": "#ffbe3c", "FAIL": "#ff5050"}.get(rep["verdict"], "#cfd6e0")
    fps = float((rep.get("ref_video") or {}).get("fps") or 24.0)
    th = rep["thresholds"]
    e = _html.escape
    rows = []
    for m in rep["metrics_used"]:
        st = rep["metrics"].get(m, {})
        if not st.get("count"):
            continue
        mv = rep["metric_verdicts"].get(m, "INFO")
        mc = {"PASS": "#46dc78", "WARN": "#ffbe3c", "FAIL": "#ff5050"}.get(mv, "#93a0b4")
        harm = f"{st['harmonic_mean']:.4f}" if "harmonic_mean" in st else "—"
        unit = " dB" if m == "psnr" else ""
        rows.append(
            "<tr>" + "".join(
                f"<td>{c}</td>" for c in (
                    f"<b>{e(_METRIC_LABEL.get(m, m.upper()))}</b>",
                    f"{st['mean']:.4f}{unit}", f"{st['min']:.4f}{unit}", f"{st['max']:.4f}{unit}",
                    f"{st['p5']:.4f}{unit}", harm,
                    f'<span style="color:{mc};font-weight:700">{mv}</span>',
                )) + "</tr>")
    chart_colors = {"vmaf": "#56a8ff", "psnr": "#b48cff", "ssim": "#42d4d4", "vif": "#9bd35a", "msad": "#ff9f6e"}
    charts = []
    for m in rep["metrics_used"]:
        vals = rep["per_frame"].get(m, [])
        if not vals:
            continue
        pl = th.get(f"{m}_pass") if m in ("vmaf", "psnr", "ssim") else None
        wl = th.get(f"{m}_warn") if m in ("vmaf", "psnr", "ssim") else None
        unit = " dB" if m == "psnr" else ""
        charts.append(_svg_line(vals, fps, f"{_METRIC_LABEL.get(m, m.upper())} — 프레임별 ({len(vals)}f)",
                                chart_colors.get(m, "#56a8ff"), pl, wl, unit))
    worst_rows = []
    for m in ("vmaf", "psnr", "ssim"):
        if m not in rep["metrics"]:
            continue
        wf = rep["metrics"][m].get("worst_frames") or []
        for w in wf[:5]:
            worst_rows.append(f"<tr><td>{e(_METRIC_LABEL.get(m, m.upper()))}</td><td>{w['frame']}</td>"
                              f"<td>{w.get('time_s', w['frame'] / fps):.2f}s</td><td>{w['value']:.4f}</td></tr>")

    def _meta_row(label: str, m: dict[str, Any]) -> str:
        return (f"<tr><td>{e(label)}</td><td>{e(str(m.get('width')))}×{e(str(m.get('height')))}</td>"
                f"<td>{e(str(m.get('fps')))}</td><td>{e(str(m.get('frames')))}</td><td>{e(str(m.get('duration_s')))}s</td>"
                f"<td>{e(str(m.get('codec')))}</td><td>{e(str(m.get('bytes')))} B</td></tr>")

    skip_html = ""
    if rep.get("metrics_skipped"):
        skip_html = "<p style='color:#ffbe3c'>" + "<br>".join(
            f"<b>{e(k)}</b>: {e(v)}" for k, v in rep["metrics_skipped"].items()) + "</p>"
    note_html = f"<p style='color:#ffbe3c'>{e(rep['resolution_note'])}</p>" if rep.get("resolution_note") else ""
    reasons_html = "".join(f"<li>{e(r)}</li>" for r in rep["reasons"])
    tools = rep.get("tools", {})
    gen = rep.get("generated_at", "")

    doc = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vmaf_quality_qc — {e(rep['verdict'])}</title>
<style>
 body{{margin:0;background:#0f1216;color:#dfe6ef;font-family:-apple-system,'Segoe UI','Malgun Gothic','Noto Sans KR',sans-serif;line-height:1.45}}
 .wrap{{max-width:980px;margin:0 auto;padding:24px 18px 48px}}
 h1{{font-size:20px;margin:0 0 6px}} h2{{font-size:15px;margin:26px 0 8px;color:#a9b8cc}}
 .badge{{display:inline-block;padding:3px 12px;border-radius:999px;background:{col};color:#0b0e12;font-weight:800;font-size:14px}}
 .sub{{color:#93a0b4;font-size:12px;margin:4px 0 14px}}
 table{{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0}}
 th,td{{border:1px solid #2b313a;padding:6px 8px;text-align:left}} th{{background:#1a1f26;color:#a9b8cc}}
 code{{background:#1a1f26;padding:1px 5px;border-radius:4px;font-size:12px}}
 .charts svg{{margin:8px 0}} ul{{margin:6px 0 0 18px}} li{{margin:2px 0}}
 .grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media(max-width:720px){{.grid2{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap">
<h1>vmaf_quality_qc — <span class="badge">{e(rep['verdict'])}</span></h1>
<div class="sub">기준(ref): <code>{e(rep['ref'])}</code> · 변환(dist): <code>{e(rep['dist'])}</code> · 프레임 {rep['frames_analyzed']} · {e(gen)}</div>
<ul>{reasons_html}</ul>
{skip_html}{note_html}
<h2>요약</h2>
<table><thead><tr><th>지표</th><th>평균</th><th>최소</th><th>최대</th><th>p5(하위 5%)</th><th>조화평균</th><th>판정</th></tr></thead><tbody>
{''.join(rows) or '<tr><td colspan="7">데이터 없음</td></tr>'}
</tbody></table>
<h2>프레임별 그래프</h2><div class="charts">{''.join(charts)}</div>
<div class="grid2">
<div><h2>최악 프레임 TOP 5</h2>
<table><thead><tr><th>지표</th><th>프레임</th><th>시각</th><th>값</th></tr></thead><tbody>
{''.join(worst_rows) or '<tr><td colspan="4">—</td></tr>'}
</tbody></table></div>
<div><h2>입력 정보</h2>
<table><thead><tr><th>구분</th><th>해상도</th><th>fps</th><th>프레임</th><th>길이</th><th>코덱</th><th>용량</th></tr></thead><tbody>
{_meta_row('ref (기준)', rep['ref_video'])}{_meta_row('dist (변환)', rep['dist_video'])}
</tbody></table>
<p style="font-size:12px;color:#93a0b4">ffmpeg: {e(str(tools.get('ffmpeg_version')))}<br>
libvmaf: {'지원' if tools.get('libvmaf') else '미지원'} · psnr: {'지원' if tools.get('filters', {}).get('psnr') else '미지원'} · ssim: {'지원' if tools.get('filters', {}).get('ssim') else '미지원'} · ffmpeg-quality-metrics {e(str(tools.get('ffmpeg_quality_metrics')))}</p>
</div></div>
<p style="font-size:11px;color:#6f7c90;margin-top:24px">이 리포트는 외부 리소스 없이 동작하는 자기완결형 HTML 입니다 (video_kit.vmaf_quality_qc).</p>
</div></body></html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path


def _fmt(rep: dict[str, Any]) -> str:
    rv, dv = rep["ref_video"], rep["dist_video"]
    lines = [
        f"vmaf_quality_qc — {rep['verdict']}  [ffmpeg-quality-metrics {rep['tools'].get('ffmpeg_quality_metrics')} · "
        f"libvmaf={'지원' if rep['tools'].get('libvmaf') else '미지원'}]",
        f"  ref  : {rep['ref']}  ({rv.get('width')}x{rv.get('height')} · {rv.get('fps')}fps · {rv.get('frames')}f · {rv.get('duration_s')}s · {rv.get('codec')})",
        f"  dist : {rep['dist']}  ({dv.get('width')}x{dv.get('height')} · {dv.get('fps')}fps · {dv.get('frames')}f · {dv.get('duration_s')}s · {dv.get('codec')})",
        f"  frames analyzed: {rep['frames_analyzed']} · metrics used: {', '.join(rep['metrics_used'])}",
    ]
    for m in rep["metrics_used"]:
        st = rep["metrics"].get(m, {})
        if not st.get("count"):
            continue
        mv = rep.get("metric_verdicts", {}).get(m, "INFO")
        extra = f" · 조화평균 {st['harmonic_mean']:.4f}" if "harmonic_mean" in st else ""
        lines.append(f"    {m.upper():5s} mean {st['mean']:>10.4f} · min {st['min']:>10.4f} · max {st['max']:>10.4f} · "
                     f"p5 {st['p5']:>10.4f}{extra}  → {mv}")
        if st.get("worst_frames"):
            w = ", ".join(f"f{w['frame']}@{w.get('time_s', 0):.2f}s({w['value']:.2f})" for w in st["worst_frames"][:3])
            lines.append(f"           worst: {w}")
    for k, v in rep.get("metrics_skipped", {}).items():
        lines.append(f"  skipped {k}: {v}")
    if rep.get("resolution_note"):
        lines.append(f"  note: {rep['resolution_note']}")
    for r in rep["reasons"]:
        lines.append("  · " + r)
    for k in ("json_out", "html_out"):
        if rep.get(k):
            lines.append(f"  {k:9s}: {rep[k]}")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ffmpeg-quality-metrics/VMAF 기반 화질 검증 (PSNR·SSIM·VMAF + 오프라인 HTML/JSON)")
    ap.add_argument("--ref", default=None, help="기준 영상(원본)")
    ap.add_argument("--dist", default=None, help="변환/압축 영상(비교 대상)")
    ap.add_argument("--sample-crf", type=int, default=None,
                    help="--dist 대신 --ref 를 libx264 로 재인코딩한 샘플(CRF)을 만들어 비교")
    ap.add_argument("--sample-out", default=None, help="재인코딩 샘플 저장 경로(기본: 임시 파일 또는 지정 경로)")
    ap.add_argument("--sample-scale-width", type=int, default=None, help="샘플 재인코딩 시 폭 지정(예: 720)")
    ap.add_argument("--metrics", nargs="+", default=None, choices=["psnr", "ssim", "vmaf", "vif", "msad"],
                    help="계산할 지표 (기본 psnr ssim vmaf)")
    ap.add_argument("--scale", dest="scaling_algorithm", default=None,
                    choices=["fast_bilinear", "bilinear", "bicubic", "experimental", "neighbor", "area", "bicublin", "gauss", "sinc", "lanczos", "spline"],
                    help="해상도가 다를 때 dist 스케일 필터 (기본 bicubic)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--num-frames", type=int, default=None, help="처음 N프레임만 분석")
    ap.add_argument("--start-offset", default=None, help="분석 시작 시각(예: 10.5 또는 f:100)")
    ap.add_argument("--dist-delay", type=float, default=None, help="dist 가 ref 보다 늦게 시작하는 프레임 오프셋 보정")
    ap.add_argument("--framerate", type=float, default=None, help="입력 프레임레이트 강제")
    ap.add_argument("--vmaf-model", default=None, help="커스텀 VMAF .json 모델 경로")
    ap.add_argument("--vmaf-pass", type=float, default=None, help="VMAF PASS 기준(기본 93)")
    ap.add_argument("--vmaf-warn", type=float, default=None, help="VMAF WARN 기준(기본 80)")
    ap.add_argument("--ssim-pass", type=float, default=None, help="SSIM PASS 기준(기본 0.98)")
    ap.add_argument("--ssim-warn", type=float, default=None, help="SSIM WARN 기준(기본 0.90)")
    ap.add_argument("--psnr-pass", type=float, default=None, help="PSNR PASS 기준(기본 40dB)")
    ap.add_argument("--psnr-warn", type=float, default=None, help="PSNR WARN 기준(기본 30dB)")
    ap.add_argument("--json", dest="json_out", default=None, help="JSON 리포트 경로")
    ap.add_argument("--html", dest="html_out", default=None, help="오프라인 HTML 리포트 경로")
    ap.add_argument("--check", action="store_true", help="ffmpeg/libvmaf/ffmpeg-quality-metrics 상태만 점검")
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.check:
        print(json.dumps(check_tools(), ensure_ascii=False, indent=2))
        return 0
    if not a.ref:
        ap.error("--ref 가 필요합니다")
    if not a.dist and a.sample_crf is None:
        ap.error("--dist 또는 --sample-crf 중 하나가 필요합니다")
    tmp_sample = None
    dist = a.dist
    if not dist:
        if a.sample_out:
            dist = a.sample_out
        else:
            fd, dist = tempfile.mkstemp(prefix="vmaf_sample_", suffix=".mp4")
            os.close(fd)
            tmp_sample = dist
        make_sample(a.ref, dist, crf=a.sample_crf, scale_width=a.sample_scale_width)
    try:
        rep = analyze(
            a.ref, dist, metrics=a.metrics, scaling_algorithm=a.scaling_algorithm, threads=a.threads,
            num_frames=a.num_frames, start_offset=a.start_offset, dist_delay=a.dist_delay,
            framerate=a.framerate, vmaf_model_path=a.vmaf_model, json_out=a.json_out, html_out=a.html_out,
            vmaf_pass=a.vmaf_pass, vmaf_warn=a.vmaf_warn, ssim_pass=a.ssim_pass, ssim_warn=a.ssim_warn,
            psnr_pass=a.psnr_pass, psnr_warn=a.psnr_warn,
        )
        print(_fmt(rep))
    finally:
        if tmp_sample and os.path.exists(tmp_sample):
            try:
                os.remove(tmp_sample)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
