# Orange Pi 5 Plus — Edge AI, Multi-Camera, Audio & Sensor Projects

Orange Pi 5 Plus (Rockchip RK3588, `aarch64`, Linux) 환경에서 **DEEPX DX-M1 NPU**, **Rockchip RKNN NPU**, **Rockchip MPP 하드웨어 디코딩**, 다양한 카메라(UVC, Stereo, RealSense, RGB/IR, 열화상, 4CH IP/RTSP), 음성 인식/마이크 어레이(XVF3800, SenseVoiceSmall-RKNN2) 및 산업용 센서(Winsen, BMS)를 연동해 구현한 소스코드 모음입니다.

> **참고**: 저장소 용량 및 보안 관리를 위해 Python 가상환경(`venv*`), 외부 SDK/클론 저장소(`dx-all-suite`, `rknn-toolkit2`, `TmSDK`, `librealsense`, `face-detector-rknn`, `ch9344ser_linux`), 모델 바이너리(`.dxnn`, `.rknn`, `.onnx`), 테스트 영상/음성/이미지, 백업 압축파일, 실행 로그, 런타임 데이터 및 중복 파일은 제외하고 순수 소스코드와 설정/문서만 포함했습니다.

## 디렉터리 구성

| 디렉터리 | 주요 내용 |
| :--- | :--- |
| `orangepi_four_dashboard/` | 4분할 통합 대시보드 (좌상: 스테레오+DX-M1, 우상: RGB/IR 얼굴인식 RKNN, 좌하: BMS, 우하: 3종 센서 모니터) |
| `orangepi_three_camera/` | 3종 카메라 통합 대시보드 (UVC+DX-M1, RGB/IR 얼굴인식, 스테레오 Depth+DX-M1) |
| `orangepi_sensor_web/` | Orange Pi 5 Plus 센서 데이터 웹 모니터링 서버/GUI 및 외부 터널 연동 패키지 |
| `deepx/` | DEEPX DX-M1 NPU 추론 테스트(YOLOv8s, YOLOv8s-Pose, CLIP ResNet50x4, RepVGG ReID, DXNN 스모크 테스트) 및 FW1193 4CH RTSP DX-Stream 뷰어/런처 |
| `ip_camera/` | FW1193-PEF 4채널 RTSP 2x2 뷰어 (GStreamer + Rockchip MPP / X11, 저부하 v6.x 포함) |
| `single_uvc/` | 단일 UVC 카메라(XCG15357D116) + DEEPX DX-M1 실시간 객체 검출(GStreamer + GTK3 + AI 워커 및 단위 테스트) |
| `stereo/` | XCG11860 스테레오 카메라 캘리브레이션, Depth 추정, DX-M1 사람 검출/추종 및 Patlite 연동 |
| `realsense_demo/` | Intel RealSense + DEEPX DX-M1 사람 검출 및 거리 측정 데모, Depth 테스트 및 런처 |
| `rgb_ir/` | XCG1200 RGB/IR 듀얼 카메라 기반 RKNN 얼굴인식 GUI 데모 |
| `rgb_ir_layout_fix/` | RGB/IR 얼굴인식 대시보드 설정 패널 레이아웃 수정 스크립트 |
| `thermoeye/` | ThermoEye TMC160BB / TMC80BB 열화상 카메라 + DX-M1 사람 검출, IoU 멀티 트래킹, DeepLab 사람 마스크 및 최고 온도 표시 데모 |
| `SenseVoiceSmall-RKNN2/` | RK3588 RKNN2 기반 SenseVoiceSmall 음성 인식(STT) 실시간 마이크 / WAV GUI 및 변환 스크립트 |
| `xvf3800/` | XMOS XVF3800 마이크 어레이 기반 ASR / DOA(음원 방향 탐지) / VAD / 실시간 및 녹음 GUI와 런처 |
| `winsen/` | Winsen 공기질/가스 센서(ZPHS01C, ZCE04B, ZEH100 RS-485) 리더 및 3종 통합 센서 모니터 |
| `bms/` | 배터리 관리 시스템(BMS) 모니터링 GUI 및 데스크톱 런처 |
| `test/` | CPU / DXRT 온도 및 시스템 상태 모니터링 테스트 스크립트 |
| `Desktop/` | Orange Pi 5 Plus 데스크톱 실행 아이콘(`.desktop` 런처 모음) |

## 실행 환경

- **보드**: Orange Pi 5 Plus (Rockchip RK3588, `aarch64`)
- **OS**: Ubuntu 22.04 / Debian 12 (Linux 6.1.x Rockchip 커널)
- **NPU / 가속기**:
  - DEEPX DX-M1 (`dx-runtime`, `dx-stream`, `dx-engine`)
  - Rockchip RK3588 NPU (`rknn-toolkit-lite2`)
  - Rockchip MPP / GStreamer (`mppvideodec`, `rgaconvert`)
- **주요 런타임**: Python 3.10+, GTK3 / PyGObject, OpenCV, GStreamer

## 사용 안내

각 하위 디렉터리에 포함된 개별 `README.md` / `README_KO.txt` 및 실행 스크립트(`run_*.sh`, `install_*_launcher.sh`)를 참고해 주세요.

- 모델 파일(`.dxnn`, `.rknn`), 카메라 IP/계정 정보(`cameras.txt`, `fw1193_4cam_urls.txt`), 외부 SDK(`dx-all-suite`, `rknn-toolkit2`, `TmSDK`)는 대상 보드 환경에 맞게 별도 배치한 뒤 실행합니다.
- 일부 런처 및 `.desktop` 파일은 기본 경로로 `~/nfs` 또는 `/home/orangepi`를 참조합니다.
