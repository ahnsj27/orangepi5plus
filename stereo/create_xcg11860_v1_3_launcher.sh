#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/home/orangepi/nfs/stereo"
RUN_SCRIPT="${APP_DIR}/run_xcg11860_stereo_depth_deepx_person_v1_3.sh"
LAUNCHER_NAME="XCG11860-Stereo-Person-v1_3.desktop"

if [ ! -f "${RUN_SCRIPT}" ]; then
    echo "[ERROR] 실행 스크립트를 찾을 수 없습니다: ${RUN_SCRIPT}" >&2
    exit 1
fi

chmod +x "${RUN_SCRIPT}"

# Use the desktop directory configured for the current graphical user.
if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="${HOME}/Desktop"
fi

if [ -z "${DESKTOP_DIR}" ] || [ "${DESKTOP_DIR}" = "${HOME}" ]; then
    if [ -d "${HOME}/바탕화면" ]; then
        DESKTOP_DIR="${HOME}/바탕화면"
    else
        DESKTOP_DIR="${HOME}/Desktop"
    fi
fi

mkdir -p "${DESKTOP_DIR}"
LAUNCHER_PATH="${DESKTOP_DIR}/${LAUNCHER_NAME}"

cat >"${LAUNCHER_PATH}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=XCG11860 Stereo Person v1.3
Comment=Run XCG11860 stereo depth and DEEPX person detection
Exec=${RUN_SCRIPT}
Path=${APP_DIR}
Icon=camera-video
Terminal=true
StartupNotify=true
Categories=Development;Utility;
EOF

chmod +x "${LAUNCHER_PATH}"

# GNOME/Nautilus may require the launcher to be marked as trusted.
if command -v gio >/dev/null 2>&1; then
    gio set "${LAUNCHER_PATH}" metadata::trusted true >/dev/null 2>&1 || true
fi

echo "[OK] Launcher 생성 완료: ${LAUNCHER_PATH}"
echo "[INFO] 바탕화면에서 'XCG11860 Stereo Person v1.3'을 더블클릭하세요."
echo "[INFO] 처음 실행할 때 확인 메뉴가 나오면 '신뢰하고 실행'을 선택하세요."
