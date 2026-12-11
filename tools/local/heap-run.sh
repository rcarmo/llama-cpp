#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
# Ubuntu's heaptrack hard-codes /tmp for its FIFO. Keep it project-owned.
sed -e 's|^EXE_PATH=.*|EXE_PATH=/usr/bin|' -e 's|^pipe=/tmp/heaptrack_fifo\$\$|pipe=${TMPDIR:?}/heaptrack_fifo$$|' /usr/bin/heaptrack > "$PROJECT_TMP_ROOT/tests/heaptrack-local.sh"
exec /bin/sh "$PROJECT_TMP_ROOT/tests/heaptrack-local.sh" --record-only -o "$PROJECT_TMP_ROOT/runs/profiles/heap-server" "$@"
