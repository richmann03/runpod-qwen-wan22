#!/usr/bin/env bash
set -euo pipefail
mkdir -p /workspace/logs 2>/dev/null || true
rm -f /workspace/logs/*.pid 2>/dev/null || true
/opt/app/boot.sh &
exec /start.sh
