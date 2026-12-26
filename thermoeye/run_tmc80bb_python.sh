#!/bin/bash

set -e

BASE_DIR="$HOME/nfs/thermoeye"
EXAMPLE_DIR="$BASE_DIR/TmSDK/examples/Python"

source "$BASE_DIR/.venv-tmsdk/bin/activate"
cd "$EXAMPLE_DIR"

export QT_XCB_GL_INTEGRATION=none
export LIBGL_ALWAYS_SOFTWARE=1
export QT_OPENGL=software

exec python TmPython.py


