"""video_kit — 무료·오픈소스 쇼츠/릴스 자동 검수 · 품질 툴킷.

업로드 전(pre-flight) 자동 검수:
- qc_audit_kit         : 2fps UI 안전영역 가이드 콘택트시트 + ffprobe/ebur128(-14 LUFS·TP) + 프레임 급변 + 선택 ASR 대본 비교
- scene_cut_qc         : PySceneDetect(Content/Adaptive/Threshold) 장면 전환 · 화면 튐(flash/jump) · 페이드 (OpenCV 폴백)
- vmaf_quality_qc      : ffmpeg-quality-metrics/VMAF 기반 PSNR · SSIM · VMAF + 오프라인 HTML/JSON 리포트
- straightness_qc      : 긴 직선 구조의 S자 꺾임 · 휘어짐 검수 (LSD 체인 + 직선 피트 잔차/꺾임각)
- symbol_safety_qc     : 붉은 방사형 선버스트 · 욱일기/일장기 유사 패턴 탐지
- ocr_garble_qc        : 깨진 글자/숫자/로고/워터마크 의심 영역 검출
- loop_continuity_qc   : 첫↔끝 프레임 유사도(SSIM/히스토그램/L1) + 인접 프레임 급변 (루프 쇼츠)
- banner_safezone_kit  : 9:16 UI 안전영역 1줄 배너 합성 + 가이드 프리뷰
- verify_render        : ffprobe 메타 점검 + 프레임 평균 밝기(Luma) 프로브

품질 업 · 제작 보조:
- video_upscale_fps_kit: 1080p Lanczos 업스케일 + 48/60fps 프레임 보간 + 0.5초 눈검수 시트
- camera_fx_kit        : FFmpeg 카메라 워킹(slow zoom / crash zoom / speed ramp / impact shake) + 분할 컷 concat
- whisperx_align_kit   : 단어 단위 자막 정렬 (WhisperX, 미설치 시 faster-whisper 폴백) → JSON/SRT/ASS
- colab_video2x_esrgan_rife.ipynb : 무료 Colab GPU Real-ESRGAN(×1.5) + Practical-RIFE(24→60fps) 노트북

모든 모듈은 `python3 -m video_kit.<모듈> ...` 또는 `python3 video_kit/<모듈>.py ...` 로 실행할 수 있다.
"""

__all__ = [
    "qc_audit_kit",
    "scene_cut_qc",
    "vmaf_quality_qc",
    "straightness_qc",
    "symbol_safety_qc",
    "ocr_garble_qc",
    "loop_continuity_qc",
    "banner_safezone_kit",
    "verify_render",
    "video_upscale_fps_kit",
    "camera_fx_kit",
    "whisperx_align_kit",
]

__version__ = "1.0.0"
