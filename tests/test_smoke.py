#!/usr/bin/env python3
"""tests/test_smoke.py — 합성 미디어로 핵심 QC 모듈을 빠르게 스모크 테스트한다.

실행:
    python3 tests/test_smoke.py -v

ffmpeg / ffprobe 가 PATH 에 있어야 한다. 외부 미디어·네트워크 없이 동작한다.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from video_kit import (  # noqa: E402
    banner_safezone_kit,
    loop_continuity_qc,
    qc_audit_kit,
    scene_cut_qc,
    straightness_qc,
    symbol_safety_qc,
    verify_render,
)


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_clip(path: str, w: int = 360, h: int = 640, fps: int = 24, dur: float = 2.0) -> None:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}:duration={dur}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28",
        "-c:a", "aac", "-b:a", "96k", "-shortest", path,
    ]
    subprocess.run(cmd, check=True)


@unittest.skipUnless(_has_ffmpeg(), "ffmpeg/ffprobe 가 PATH 에 없습니다")
class TestSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="video_kit_smoke_")
        cls.clip = os.path.join(cls.tmp, "sample.mp4")
        _make_clip(cls.clip)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ── verify_render ──────────────────────────────────────────────
    def test_verify_render_luma(self):
        rep = verify_render.probe_video_luma(self.clip)
        self.assertIn("ok", rep)

    # ── qc_audit_kit ───────────────────────────────────────────────
    def test_qc_audit_kit_loudness_and_sheet(self):
        out_json = os.path.join(self.tmp, "qc.json")
        sheet = os.path.join(self.tmp, "qc_sheet.png")
        rep = qc_audit_kit.audit(
            self.clip, out_json=out_json, sheet_png=sheet, sheet_fps=2.0,
            frame_qc=True, asr=False,
        )
        self.assertTrue(os.path.exists(out_json))
        self.assertTrue(os.path.exists(sheet))
        self.assertIn("integrated_lufs", rep["audio"])
        self.assertEqual(rep["video"]["width"], 360)
        # 합성 440Hz 사인톤은 -14 LUFS 가 아니므로 FAIL 이 정상
        self.assertFalse(rep["audio"]["compliant"])
        with open(out_json, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["input"], self.clip)

    # ── scene_cut_qc ───────────────────────────────────────────────
    def test_scene_cut_qc(self):
        rep = scene_cut_qc.analyze(self.clip, detector="content")
        self.assertIn(rep["verdict"], ("PASS", "WARN", "FAIL"))
        self.assertIn("cuts", rep)

    # ── loop_continuity_qc ─────────────────────────────────────────
    def test_loop_continuity_qc(self):
        rep = loop_continuity_qc.analyze(self.clip)
        self.assertIn(rep["verdict"], ("PASS", "WARN", "FAIL"))
        self.assertIn("first_last", rep)

    # ── straightness_qc ────────────────────────────────────────────
    def test_straightness_qc_straight_line_passes(self):
        img = Image.new("RGB", (640, 360), (20, 20, 24))
        d = ImageDraw.Draw(img)
        d.line([(60, 320), (580, 40)], fill=(240, 240, 240), width=6)  # 완전한 직선
        p = os.path.join(self.tmp, "straight.png")
        img.save(p)
        rep = straightness_qc.analyze(p, frames=1)
        self.assertEqual(rep["verdict"], "PASS")

    # ── symbol_safety_qc ───────────────────────────────────────────
    def test_symbol_safety_qc_red_sunburst_fails(self):
        w = h = 512
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = cy = 256.0
        ang = np.arctan2(y - cy, x - cx)
        rad = np.hypot(x - cx, y - cy)
        rays = (np.sin(ang * 12) > 0.2) & (rad < 230)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[..., 0] = np.where(rays, 230, 255)
        arr[..., 1] = np.where(rays, 40, 245)
        arr[..., 2] = np.where(rays, 40, 245)
        p = os.path.join(self.tmp, "sunburst.png")
        Image.fromarray(arr).save(p)
        rep = symbol_safety_qc.analyze(p, frames=1)
        self.assertEqual(rep["verdict"], "FAIL")

    # ── banner_safezone_kit ────────────────────────────────────────
    def test_banner_safezone_preview(self):
        img = Image.new("RGB", (1080, 1920), (30, 30, 40))
        p = os.path.join(self.tmp, "cover.jpg")
        img.save(p)
        out = os.path.join(self.tmp, "banner_preview.png")
        rep = banner_safezone_kit.preview(p, "It wouldn't stay parked.", out)
        self.assertEqual(rep["intrusion_area_px"], 0)
        self.assertTrue(os.path.exists(out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
