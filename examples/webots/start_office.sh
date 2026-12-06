#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
set -euo pipefail

usage="Usage: $0 [--stack-only]"
case "${1:-}" in
  -h|--help) echo "$usage"; exit 0 ;;
  ""|--stack-only) ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo "$usage" >&2; exit 2; }

office_dir="$(cd "$(dirname "$0")" && pwd)"
settings="${XDG_CONFIG_HOME:-$HOME/.config}/robonix/office.env"
if [[ -r "$settings" ]]; then
    source "$settings"
fi
: "${VLM_API_KEY:?Set VLM_API_KEY in the environment or in $settings}"
export VLM_API_KEY
export MEMGRAPH_KEEP_DATA="${MEMGRAPH_KEEP_DATA:-1}"
if [[ "${ROBONIX_SIM_NETWORK:-host}" != host ]]; then
    export ROBONIX_ZENOH_ROUTER="${ROBONIX_ZENOH_ROUTER:-tcp/127.0.0.1:${ROBONIX_SIM_ZENOH_PORT:-7447}}"
fi

cd "$office_dir"
mkdir -p rbnx-boot
exec 9>rbnx-boot/office-launch.lock
if ! flock -n 9; then
    echo "The office launcher is already running."
    exit 0
fi
./sim/start.sh --world office.wbt --detach 9>&-

./boot.sh --no-update-check 9>&- &
children=("$!")
if [[ "${1:-}" != --stack-only ]]; then
    ./start_pilot_web.sh 9>&- &
    children+=("$!")
fi
stop_children() {
    kill -TERM "${children[@]}" 2>/dev/null || true
    wait "${children[@]}" 2>/dev/null || true
}
trap stop_children EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
wait -n "${children[@]}"
