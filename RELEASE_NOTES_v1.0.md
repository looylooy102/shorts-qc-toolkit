# video_kit v1.0.0 — 쇼츠·릴스 자동 검수 · 품질 툴킷 (첫 공개 릴리스)

업로드 전(pre-flight) 자동 검수와 품질 업(업스케일·프레임 보간·카메라 워킹·자막 정렬)을
**무료·오픈소스** 도구로 한곳에 묶은 `video_kit` v1.0.0 첫 공개 릴리스입니다.
모든 모듈은 외부 API·유료 서비스 없이 로컬에서 동작합니다.

## 다운로드 & 설치

**방법 1 — 릴리스 압축 파일**
1. 이 릴리스 페이지의 **Source code (zip)** 을 내려받아 압축을 풉니다.
2. 폴더에서 아래를 실행합니다.

```bash
pip install -r requirements.txt
# FFmpeg (libvmaf 포함 빌드 권장) 이 PATH 에 있는지 확인
ffmpeg -version
```

**방법 2 — git clone**

```bash
git clone https://github.com/looylooy102/shorts-qc-toolkit.git video_kit_repo
cd video_kit_repo
pip install -r requirements.txt
```

- 필수: Python 3.10+, FFmpeg(`ffprobe` 포함), `numpy` · `opencv-python-headless` · `Pillow`
- 선택: `scenedetect`(PySceneDetect), `ffmpeg-quality-metrics`(+ FFmpeg `libvmaf`), `faster-whisper`
  — 없어도 각 모듈이 자동 폴백으로 동작합니다.
- 한글 시트 라벨용 폰트: 시스템 Noto Sans CJK / NanumGothic 자동 탐색, 어색하면 `VIDEO_KIT_FONT=/path/font.ttf` 로 지정.

## 이번 릴리스에 포함된 것

| 분류 | 모듈 | 한 줄 설명 |
|---|---|---|
| 업로드 전 QC | `qc_audit_kit` | 2fps UI 안전영역 가이드 시트 + `-14 LUFS`/True Peak 판정 + 프레임 급변 + 선택 ASR 대본 비교 |
| 장면/컷 | `scene_cut_qc` | PySceneDetect(Content/Adaptive/Threshold) 컷·플래시·점프·페이드 → JSON (OpenCV 폴백) |
| 화질 | `vmaf_quality_qc` | PSNR·SSIM·VMAF 프레임별 점수 + 오프라인 HTML/JSON 리포트 |
| 직선 왜곡 | `straightness_qc` | 긴 직선 구조의 S자 꺾임·휘어짐 PASS/WARN/FAIL + 가이드/잔차 시트 |
| 금지 상징 | `symbol_safety_qc` | 붉은 방사형 선버스트·욱일기/일장기 유사 패턴 탐지 |
| 깨진 글자 | `ocr_garble_qc` | 깨진 글자/로고/워터마크 의심 영역 (OCR 백엔드 또는 휴리스틱) |
| 루프 연속성 | `loop_continuity_qc` | 첫↔끝 프레임 SSIM/히스토그램/L1 + 인접 프레임 급변(cut/flash/pop_in) |
| 9:16 배너 | `banner_safezone_kit` | 9:16 UI 차단구역을 피해 1줄 배너 합성 + 가이드 프리뷰 |
| 렌더 검증 | `verify_render` | ffprobe 메타 + 대표 프레임 평균 밝기(Luma) 점검 |
| 업스케일/보간 | `video_upscale_fps_kit` | 1080p Lanczos 업스케일 + 48/60fps 보간 + 0.5초 눈검수 시트 |
| 카메라 후처리 | `camera_fx_kit` | slow zoom · crash zoom · speed ramp · impact shake + 분할 컷 concat |
| 자막 정렬 | `whisperx_align_kit` | 단어 단위 타임스탬프 → JSON/SRT/ASS (WhisperX, 폴백 faster-whisper) (+ `whisperx_install.sh`, Colab 가이드) |
| Colab 노트북 | `colab_video2x_esrgan_rife.ipynb` | 무료 Colab GPU: Real-ESRGAN ×1.5 업스케일 + Practical-RIFE ×2.5 (24→60fps) |
| 문서 | `docs/lufs_mastering_guide.md` | `-14 LUFS` 마스터링(two-pass loudnorm) 가이드 |

## 빠른 시작

```bash
# 1) 업로드 전 한 번에 검수 (UI 가이드 시트 + 음량 + 프레임 급변)
python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --no-asr

# 2) 장면 전환·플래시 검수
python3 -m video_kit.scene_cut_qc -i upload1080.mp4 --json scene.json

# 3) 원본 vs 재인코딩 화질 비교 (VMAF/SSIM/PSNR + HTML)
python3 -m video_kit.vmaf_quality_qc --ref original.mp4 --dist upload1080.mp4 --json q.json --html q.html

# 4) 루프 쇼츠 연속성
python3 -m video_kit.loop_continuity_qc -i upload1080.mp4 --json loop.json --sheet loop.png
```

## 검증 환경

- Python 3.12 · FFmpeg n9.0.2 (`--enable-libvmaf`) · OpenCV 5.0 · Pillow 13 · PySceneDetect 0.7.4 · ffmpeg-quality-metrics 3.15.0 · faster-whisper 1.2.1
- GPU 없는 CPU 환경에서 합성 테스트 영상으로 전 모듈 스모크 테스트 완료.
- Colab GPU 노트북(`colab_video2x_esrgan_rife.ipynb`)은 노트북 셀 문법 검증까지 완료했으며, GPU 가 없어 실제 실행은 미검증입니다.

## 라이선스

MIT License — `LICENSE` 참고. 사용한 외부 오픈소스 도구의 라이선스는 각 도구의 라이선스를 따릅니다(노트북·문서에 표기).

---

📘 더 깊게 해보고 싶다면: 무자본 부업 4개 파이프라인 실전 가이드 PDF — https://kmong.com/gig/929015
