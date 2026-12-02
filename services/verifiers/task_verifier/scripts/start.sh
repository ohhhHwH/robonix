#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
set -eo pipefail
PKG="${RBNX_PACKAGE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PKG"
source "/opt/ros/${ROS_DISTRO:-humble}/setup.bash"
set -u
ROOT="$(cd "$PKG/../../.." && pwd)"
# task_verifier reuses vlm_verifier's camera subscription and VLM config parse.
VLM_VERIFIER="$ROOT/services/verifiers/vlm_verifier"
if [[ ! -f "$VLM_VERIFIER/vlm_verifier/camera.py" ]]; then
    echo "task_verifier: adjacent vlm_verifier source not found at $VLM_VERIFIER (same-checkout deployment required)" >&2
    exit 1
fi
export PYTHONPATH="$PKG/rbnx-build/codegen/proto_gen:$PKG/rbnx-build/codegen/robonix_mcp_types:$VLM_VERIFIER:${PYTHONPATH:-}"
exec "$PKG/rbnx-build/venv/bin/python" -m robonix_api.llm task_verifier.service
