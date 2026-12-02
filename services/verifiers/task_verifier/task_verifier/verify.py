# SPDX-License-Identifier: MulanPSL-2.0
"""One-shot task-verification VLM call and result assembly."""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from . import schema
from .prompt import parse_task_verdict, verification_payload


async def verify_once(config, question: str, answer: str, jpeg: bytes, timeout: float) -> dict[str, Any]:
    """Send exactly one three-input request within the total deadline.

    ``config`` is any object carrying ``base_url``, ``api_key`` and ``model``
    (e.g. ``vlm_verifier.vlm.VlmConfig``). Raises on timeout, HTTP error, a
    truncated response or a structurally invalid verdict; the caller maps every
    such failure to ``unknown``.
    """
    payload = verification_payload(config.model, question, answer, jpeg)
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    async with httpx.AsyncClient(follow_redirects=False) as client:
        response = await asyncio.wait_for(
            client.post(f"{config.base_url}/chat/completions", json=payload, headers=headers),
            timeout=timeout,
        )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    if choice.get("finish_reason") in ("length", "content_filter"):
        raise ValueError("incomplete model response")
    return parse_task_verdict(choice["message"]["content"])


def build_result(
    request: dict[str, Any],
    verdict: dict[str, Any],
    *,
    model_called: bool,
    frame_source: str,
) -> dict[str, Any]:
    """Assemble the ``results/<execution_id>.json`` record for one verdict."""
    return {
        "schema_version": schema.SCHEMA_VERSION,
        "boot_id": request["boot_id"],
        "session_id": request["session_id"],
        "execution_id": request["execution_id"],
        "task_id": request["task_id"],
        "plan_ids": request["plan_ids"],
        "goal_status": verdict["goal_status"],
        "used_image": verdict["used_image"],
        "detail": verdict["detail"],
        "failure_summary": verdict["failure_summary"],
        "model_called": model_called,
        "frame_source": frame_source,
    }


def unknown_result(request: dict[str, Any], detail: str, *, model_called: bool = False) -> dict[str, Any]:
    """Record ``unknown`` when the model was skipped or its output rejected."""
    return build_result(
        request,
        {
            "goal_status": schema.GOAL_UNKNOWN,
            "used_image": False,
            "detail": detail,
            "failure_summary": "",
        },
        model_called=model_called,
        frame_source="",
    )
