specVersion: 1
description: >-
  Task-level (goal) verification. Watches the handoff directory written by
  Liaison and the Executor, captures one last frame from the configured RGB
  camera, and calls the VLM once per closed task.

properties:
  camera_provider_id:
    type: string
    description: >-
      Exact Atlas RGB provider to take the last frame from. Required; the
      verification process pre-subscribes this camera at activation.
  vlm:
    type: object
    description: >-
      Model used to judge whether the goal was met. Mirrors the vlm_verifier
      block: a complete block (base_url, api_key, model) wins over the catalog;
      a block with only model selects that catalog id; omit to resolve the
      catalog's vision target.
    properties:
      base_url:
        type: string
        description: API base URL (http/https, host required, no credentials/query).
      api_key:
        type: string
        description: API credential, sent as a Bearer token.
        x-secret: true
      model:
        type: string
        description: Model id accepting image_url data URIs, or a catalog id.
  timeout_s:
    type: number
    description: Total inference deadline per task in seconds (default 60).
  poll_interval_s:
    type: number
    description: Handoff directory poll interval in seconds (default 0.5).
