# Orange Pi 5 Plus — Dual USB Camera DX-M1 NPU + RK3588 NPU VLM VMS

Orange Pi 5 Plus (RK3588) 환경에서 **듀얼 USB 카메라**, **DEEPX DX-M1 NPU**, **PPE 안전장비 탐지 모델**, **RK3588 내장 NPU(RKNN + RKLLM) VLM**을 결합한 실시간 안전 관제 VMS입니다.

## 주요 기능
- **Dual USB Camera (V4L2 + MJPG)**: 연결된 USB 카메라 2대 자동 탐색 및 Side-by-Side / 개별 채널 실시간 MJPEG 스트리밍
- **1차 Fast AI (DEEPX DX-M1 NPU + PPE 안전장비)**:
  - DX-M1 NPU (`libdxrt.so` + `yolov8s.dxnn`): 실시간 사람/사물 탐지
  - PPE 안전장비 모델 (`ppe_yolov8.onnx`, 추후 `--dx-ppe-model`로 `.dxnn` 지원): 안전모(`Hardhat`/`NO-Hardhat`), 안전조끼(`Safety Vest`/`NO-Safety Vest`), 마스크 등 인식
- **2차 Deep AI VLM (RK3588 내장 NPU — RKNN + RKLLM)**:
  - Vision Encoder: `Qwen2-VL-2B-Instruct.rknn` (`rknnlite`, NPU Core 0/1/2)
  - LLM: `Qwen2-VL-2B-Instruct.rkllm` (`librkllmrt.so`)
  - 위반 이벤트 비동기 정밀 분석 및 웹 대시보드 실시간 카메라 VLM 질의
- **VMS 대시보드**: SQLite 이벤트 로그, 스냅샷(`.jpg`) 및 전후 클립(`.mp4`) 자동 녹화

## 실행 방법
```bash
./run_vlm_vms.sh
```
기본 접속 주소: `http://<OrangePi_IP>:8080/`
