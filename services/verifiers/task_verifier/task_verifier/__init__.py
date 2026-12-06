# SPDX-License-Identifier: MulanPSL-2.0
"""Task-level (goal) verification process.

Reads the handoff directory written by Liaison and the Executor, captures one
last frame, calls the VLM once and writes ``results/<execution_id>.json``. The
schema mirrors the Rust crate ``robonix-task-verification`` byte-for-byte.
"""
