#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${ORANGEPI_DASH_LIB:?}:${ORANGEPI_ORIGINAL_DIR:?}${PYTHONPATH:+:${PYTHONPATH}}"
export QT_XCB_GL_INTEGRATION=none
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
exec "${DASHBOARD_PYTHON:-python3}" "${ORANGEPI_DASH_LIB}/face_launch.py" "$@"
