#!/bin/bash
set -e

THERMO_ROOT="$HOME/nfs/thermoeye"
APP_DIR="$(cd "$(dirname "$0")" && pwd)"

source "$THERMO_ROOT/.venv-tmsdk/bin/activate"

export QT_XCB_GL_INTEGRATION=none
export LIBGL_ALWAYS_SOFTWARE=1
export QT_OPENGL=software

cd "$APP_DIR"
exec python3 dx_m1_thermo_person.py --config config.yaml "$@"
