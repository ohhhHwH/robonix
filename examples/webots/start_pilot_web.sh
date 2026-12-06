#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
set -euo pipefail

office_dir="$(cd "$(dirname "$0")" && pwd)"
export PATH="$PATH:$office_dir/../../../robonix-client/.venv/bin"
if ! command -v robonix-client >/dev/null; then
    echo "Install robonix-client on PATH or in a robonix-client/.venv next to this checkout." >&2
    exit 1
fi
exec robonix-client --robot-host 127.0.0.1 "$@"
