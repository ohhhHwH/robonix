#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
# Usage: bash services/memory/tests/run_office_demo34.sh /path/to/new-batch [all|prepare|run|resume|stop] [--demo4-only]
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../../.." && pwd)
batch=$(realpath -m "${1:?Pass an unused directory for the batch}")
mode=${2:-all}
webots="$repo/examples/webots"
python="$repo/.venv/bin/python"
export PATH="$repo/target/release:$HOME/.cargo/bin:$PATH"
export ROBONIX_SOURCE_PATH="$repo" ROBONIX_ATLAS=127.0.0.1:50051
export RMW_IMPLEMENTATION=rmw_zenoh_cpp ROBONIX_TIAGO_VARIANT=lite
export ROBONIX_SOMA_ROBOT_YAML="$webots/soma.yaml"
export AGENT_MEMORY_DIR="$batch/memory" MEMGRAPH_IMAGE_DIR="$batch/data/images"
export MEMGRAPH_MILVUS_URI="$batch/memory/vectors.db" MEMGRAPH_KEEP_DATA=1 MEMGRAPH_DISABLE_PLAN_MEMORY=0
export SCENE_DATA_DIR="$batch/scene"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
# The workspace environment supplies optional storage and image dependencies to Memory's package venv.
site=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export PYTHONPATH="$repo/pylib/robonix-api:$site${PYTHONPATH:+:$PYTHONPATH}"
export VLM_MODEL=${OFFICE_VISION_MODEL:-Qwen3-VL-4B-Instruct}
export VLM_BASE_URL=${OFFICE_VISION_URL:-http://127.0.0.1:31872/v1}
export VLM_API_KEY=${OFFICE_VISION_KEY:-local}
export MEM_VLM_BASE_URL="${OFFICE_MEMORY_URL:-$VLM_BASE_URL}" MEM_VLM_MODEL="$VLM_MODEL" MEM_VLM_API_KEY="$VLM_API_KEY"
if [[ -n "${OFFICE_PILOT_SETTINGS:-}" ]]; then
    # Deploy credentials can be supplied by a keyring command in this trusted settings file.
    OFFICE_PILOT_KEY=$(set +x; unset VLM_API_KEY; office_dir="$webots"; source "$OFFICE_PILOT_SETTINGS"; printf '%s' "$VLM_API_KEY")
    : "${OFFICE_PILOT_MODEL:=deepseek-flash}" "${OFFICE_PILOT_URL:=https://api.deepseek.com}"
fi
export OFFICE_PILOT_MODEL=${OFFICE_PILOT_MODEL:-$VLM_MODEL}
export OFFICE_PILOT_URL=${OFFICE_PILOT_URL:-$VLM_BASE_URL}
export OFFICE_PILOT_KEY=${OFFICE_PILOT_KEY:-local}
export HF_HUB_OFFLINE=1
case "$mode" in all|prepare|run|resume|stop) ;; *) exit 2 ;; esac
if [[ "$mode" = stop ]]; then
    "$python" - "$batch" <<'PYEND'
import json, os, signal, sys, time
from pathlib import Path
b = Path(sys.argv[1])
finished = json.loads((b/'evidence/finished.json').read_text())
if finished['open_ask_sessions']:
    sys.exit("Late Pilot streams remain. Deployment left running.")
pid = int((b/'private/boot.pid').read_text())
proc = Path(f'/proc/{pid}/cmdline')
if proc.exists() and str(b/'deploy/robonix_manifest.yaml').encode() in proc.read_bytes().split(b'\0'):
    os.kill(pid, signal.SIGINT)
    for _ in range(200):
        if not proc.exists() or not proc.read_bytes(): break
        time.sleep(.25)
    else: sys.exit("Deployment is still shutting down.")
PYEND
    if [[ -f "$batch/private/sim.identity" ]]; then
        identity=$(docker inspect -f '{{.Id}} {{.State.StartedAt}}' robonix_tiago_sim 2>/dev/null || :)
        if [[ "$identity" = "$(cat "$batch/private/sim.identity")" ]]; then
            docker stop "${identity%% *}" >/dev/null
        fi
    fi
    docker stop "$(cat "$batch/private/mongo.id")" >/dev/null
    if [[ -f "$batch/private/local-model.exe" ]]; then
        model_pid=$(cat "$batch/private/planner-model.pid")
        if [[ $(readlink "/proc/$model_pid/exe" || :) = "$(cat "$batch/private/local-model.exe")" ]]; then
            kill -TERM "$model_pid"
        fi
    fi
    exit 0
fi
if [[ "$mode" = all || "$mode" = prepare ]]; then
    mkdir -p "$(dirname "$batch")"
    mkdir "$batch"
    mkdir -p "$batch"/{private,memory,data/images,scene,deploy/rbnx-boot/logs,evidence}
    # A second Atlas or the wrong simulator would silently invalidate pose and memory comparisons.
    "$python" -c 'import socket; s=socket.socket(); assert s.connect_ex(("127.0.0.1",50051)) != 0, "Atlas already running"'
    if [[ -n "${OFFICE_LLAMA_SERVER:-}" ]]; then
        local_url="http://127.0.0.1:${OFFICE_LLAMA_PORT:-31873}/v1"
        "$python" - "${OFFICE_LLAMA_PORT:-31873}" <<'PORT'
import socket, sys
with socket.socket() as s:
    if s.connect_ex(("127.0.0.1",int(sys.argv[1]))) == 0:
        sys.exit("The dedicated test model port is already in use.")
PORT
        nohup "$OFFICE_LLAMA_SERVER" -m "${OFFICE_GGUF:?}" --mmproj "${OFFICE_MMPROJ:?}" --alias "$VLM_MODEL" \
            --host 127.0.0.1 --port "${OFFICE_LLAMA_PORT:-31873}" -np 1 -c "${OFFICE_LLAMA_CONTEXT:-32768}" -t 6 \
            >"$batch/private/planner-model.log" 2>&1 </dev/null &
        echo "$!" > "$batch/private/planner-model.pid"
        if [[ -z "${OFFICE_PILOT_SETTINGS:-}" && "$OFFICE_PILOT_MODEL" = "$VLM_MODEL" ]]; then
            export OFFICE_PILOT_URL="$local_url"
        fi
        export MEM_VLM_BASE_URL="$local_url"
        readlink -f "$OFFICE_LLAMA_SERVER" >"$batch/private/local-model.exe"
    fi
    "$python" - "$batch" <<'PY'
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
out = Path(sys.argv[1])
for prefix, url, model, key in [('Pilot',os.environ['OFFICE_PILOT_URL'],os.environ['OFFICE_PILOT_MODEL'],os.environ['OFFICE_PILOT_KEY']),('Memory',os.environ['MEM_VLM_BASE_URL'],os.environ['VLM_MODEL'],os.environ['VLM_API_KEY'])]:
    for attempt in range(60):
        try:
            req = urllib.request.Request(url.rstrip('/')+'/models', headers={'Authorization':'Bearer '+key})
            with urllib.request.urlopen(req, timeout=4) as r:
                assert model in {x['id'] for x in json.load(r)['data']}, model
            break
        except Exception as exc:
            if getattr(exc, "code", None) in (401,403) or attempt == 59: raise
            time.sleep(2)
repo = Path(os.environ['ROBONIX_SOURCE_PATH'])
def git(*args): return subprocess.check_output(['git','-C',str(repo),*args])
rev = dict(commit=git('rev-parse','HEAD').decode().strip(), tracked_diff_sha256=hashlib.sha256(git('diff','HEAD','--','services/memory','system/pilot','system/executor','pylib/robonix-api')).hexdigest(), world_sha256=hashlib.sha256((repo/'examples/webots/sim/ros_ws/src/eaios_webots/worlds/office.wbt').read_bytes()).hexdigest(), pilot_model=os.environ['OFFICE_PILOT_MODEL'], pilot_url=os.environ['OFFICE_PILOT_URL'], vision_model=os.environ['VLM_MODEL'], vision_url=os.environ['MEM_VLM_BASE_URL'], scene_url=os.environ['VLM_BASE_URL'], observe_local_port=int(os.environ.get('OFFICE_OBSERVE_VLM_PORT','0')))
rev["pilot_idle_timeout_s"] = int(os.environ.get("ROBONIX_PILOT_VLM_IDLE_TIMEOUT_SECS", "30"))
if os.environ.get("OFFICE_LLAMA_SERVER"):
    rev["memory_model_context"] = int(os.environ.get("OFFICE_LLAMA_CONTEXT", "32768"))
(out/'evidence/environment.json').write_text(json.dumps(rev,indent=2))
PY
    (cd "$repo" && cargo build --release --offline -p robonix-pilot -p robonix-executor) >"$batch/private/build.log" 2>&1
    rbnx codegen -p "$repo/services/memory" --mcp >>"$batch/private/build.log" 2>&1
    if [[ $(docker inspect -f '{{.State.Running}}' robonix_tiago_sim 2>/dev/null || :) = true ]]; then
        [[ ${OFFICE_ADOPT_TEST_SIM:-0} = 1 ]] || { echo "An existing simulator requires an explicit OFFICE_ADOPT_TEST_SIM=1."; exit 1; }
        docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' robonix_tiago_sim | rg -x 'ROBONIX_WEBOTS_WORLD=office.wbt' >/dev/null
    else
        WEBOTS_HEADLESS_MODE=xvfb "$webots/sim/start.sh" --world office.wbt --detach >"$batch/private/simulator.log" 2>&1
    fi
    docker inspect -f '{{.Id}} {{.State.StartedAt}}' robonix_tiago_sim >"$batch/private/sim.identity"
    mongo=$(docker run -d -p 127.0.0.1::27017 mongo:7)
    echo "$mongo" >"$batch/private/mongo.id"
    docker port "$mongo" 27017/tcp | head -1 >"$batch/private/mongo.address"
    export MEMGRAPH_MONGO_URI="mongodb://$(cat "$batch/private/mongo.address")"
    ln -s "$webots/rbnx-boot/cache" "$batch/deploy/rbnx-boot/cache"
    ln -s "$webots/rbnx-boot/logs/soma-runtime" "$batch/deploy/rbnx-boot/logs/soma-runtime"
    cp -R "$webots/config" "$batch/deploy/config"
    "$python" - "$webots" "$batch" <<'PY'
import os, sys, yaml
from pathlib import Path
web, out = map(Path, sys.argv[1:])
cfg = yaml.safe_load((web/'robonix_manifest.yaml').read_text())
cfg['system']['pilot']['vlm'] = dict(upstream=os.environ['OFFICE_PILOT_URL'], api_key='${OFFICE_PILOT_KEY}', model=os.environ['OFFICE_PILOT_MODEL'])
# Text-only cases do not use the microphone, speech recognition or voiceprint.
cfg['service'] = [p for p in cfg['service'] if p['name'] not in ('speech','voiceprint')]
for p in cfg['primitive'] + cfg['service']:
    if p.get('path','').startswith('.'):
        p['path'] = str((web/p['path']).resolve())
(out/'deploy/robonix_manifest.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
    nohup rbnx boot -f "$batch/deploy/robonix_manifest.yaml" --no-update-check \
        >"$batch/private/boot.log" 2>&1 </dev/null &
    echo "$!" >"$batch/private/boot.pid"
    echo "Deployment starting in $batch"
fi
if [[ "$mode" != prepare ]]; then
    export MEMGRAPH_MONGO_URI="mongodb://$(cat "$batch/private/mongo.address")"
    args=("${@:3}")
    if [[ "$mode" = resume ]]; then args+=(--resume); fi
    exec "$python" "$(dirname "$0")/run_office_demo34.py" "$batch" "${args[@]}"
fi
