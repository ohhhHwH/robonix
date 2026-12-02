# robonix-task-verification

Task-level (goal) verification handoff contract, shared by the Rust processes
that participate in the save gate: Liaison and the Executor.

## What it is

After a task's plans all finish and its final answer is determined, the system
hands the user question, the final answer and one last camera frame to a VLM,
which judges whether the goal was met. The judgment gates whether the task's
full plan set is committed to memory.

This crate is the file handoff between the writers and the standalone
verification process. It defines:

- `schema` — the three UTF-8 JSON record kinds (`requests`, `plans`, `results`)
  and their shared `schema_version` / `boot_id` / `session_id` fields.
- `handoff` — the per-boot directory layout and atomic writers.

## Directory layout

```
<manifest-dir>/rbnx-boot/task-verification/<RBNX_BOOT_ID>/
  requests/<execution_id>.json   # written by Liaison
  plans/<plan_key>.json          # written by the Executor
  results/<execution_id>.json    # written by the verification process
```

`plan_key` is `sha256(boot_id \0 session_id \0 plan_id)` in hex.

## Enabling

Handoff is **off by default**. It is active only when all three hold:

- `ROBONIX_TASK_VERIFICATION_ENABLED` is a truthy value (`1`/`true`/`yes`/`on`) —
  the deployment switch that also gates the Phase-2 verification service;
- `RBNX_INVOCATION_CWD` is set (the deployment manifest directory);
- `RBNX_BOOT_ID` is set (the `rbnx boot` run id).

`handoff_root()` returns `None` otherwise and writers skip without creating the
directory or writing any record.
