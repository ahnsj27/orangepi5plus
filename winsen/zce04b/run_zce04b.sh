#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
READER="$SCRIPT_DIR/zce04b_reader.py"
if [[ ! -f "$READER" ]]; then
    echo "Cannot find $READER. Place run_zce04b.sh beside zce04b_reader.py." >&2
    exit 1
fi

# CLI options supplied to this script take precedence over these defaults.
python3 "$READER" --port "${ZCE04B_PORT:-/dev/ttyACM2}" --mode "${ZCE04B_MODE:-query}" "$@"
result=$?
if (( result != 0 )) && [[ -t 0 ]]; then
    read -r -p 'Press Enter to close this window... ' _
fi
exit "$result"
