# task_verifier

Task-level (goal) verification process. Launched by `rbnx boot` from the
deployment manifest `service:` list, it watches the handoff directory written
by Liaison (`requests/`) and the Executor (`plans/`), and for each closed task:

1. waits until every ordered plan has a terminal `plan_complete` record,
2. captures one last frame from the configured RGB camera,
3. calls the VLM exactly once with the user question, final answer and frame,
4. writes `results/<execution_id>.json`.

The result (`achieved` / `failed` / `unknown`) is what Phase 3's Memory gate
consumes to decide whether the task's plan set is committed.

## Schema

Mirrors `system/task-verification` (Rust) byte-for-byte — same field names,
`schema_version`, and the `plan_key = sha256(boot \0 session \0 plan)` algorithm.
See `task_verifier/schema.py`.

## Reuse

The frame subscription and VLM config parsing reuse `vlm_verifier`
(`camera.CameraPool` / `directory.CameraDirectory` / `vlm.VlmConfig`), imported
from the sibling package via `PYTHONPATH`.

## Config

See `config.spec`: `camera_provider_id` (required), `vlm` (mirrors
`vlm_verifier`), `timeout_s`, `poll_interval_s`.

## Enable

The process is only launched when the deployment manifest lists it under
`service:`; `rbnx boot` also sets `ROBONIX_TASK_VERIFICATION_ENABLED=1` so
Liaison and the Executor write the handoff files the same switch gates.
