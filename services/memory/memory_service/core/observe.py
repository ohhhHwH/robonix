"""VLM helpers — image description and question answering.

VLM config priority:
  MEM_VLM_BASE_URL/KEY/MODEL  >  VLM_BASE_URL/KEY/MODEL (Pilot)  >  OPENAI_*

Falls back to template-based summary when VLM is unavailable.

Image saving is handled by ``RememberPipeline`` — when ``image_base64``
appears in ``kv``, the remember pipeline saves it to
``data/images/{node_id}/`` via ``ImageStore`` and populates
``MemoryNode.image_refs``.
"""

from __future__ import annotations

import base64
import logging
import os
from ipaddress import IPv6Address, ip_address
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from robonix_api.llm import (
    Requirements,
    api_key_for,
    explicit_env_set,
    resolve_from_env,
)

from ..storage.image_store import ImageStore
from .types import ObjectCoord

log = logging.getLogger("scribe_mem")

# ── VLM config ─────────────────────────────────────────────────────────
# Priority: MEM_VLM_*  >  VLM_* (Pilot)  >  OPENAI_*  >  "gpt-4.1"

def _vlm_config() -> dict:
    """VLM endpoint; an explicit endpoint wins over the catalog."""
    if not explicit_env_set("MEM_VLM_BASE_URL", "VLM_BASE_URL"):
        target = resolve_from_env(
            Requirements(features=("vision",), max_output_tokens=256)
        )
        if target is not None:
            return {
                "base_url": target.base_url,
                "api_key": api_key_for(target),
                "model": target.model,
                "requires_key": target.api_key_env is not None,
            }
    return {
        "base_url": (os.environ.get("MEM_VLM_BASE_URL")
                     or os.environ.get("VLM_BASE_URL")
                     or os.environ.get("OPENAI_BASE_URL") or "").strip(),
        "api_key": (os.environ.get("MEM_VLM_API_KEY")
                    or os.environ.get("VLM_API_KEY")
                    or os.environ.get("OPENAI_API_KEY") or "").strip(),
        "model": (os.environ.get("MEM_VLM_MODEL")
                  or os.environ.get("VLM_MODEL")
                  or os.environ.get("OPENAI_MODEL") or "gpt-4.1").strip(),
        "requires_key": True,
    }


def _vlm_available() -> bool:
    cfg = _vlm_config()
    return bool(cfg["base_url"]) and (
        bool(cfg["api_key"]) or not cfg["requires_key"]
    )


def _vlm_transport(url: str, transport_class):
    # HTTPX parses all environment proxies before it can honor NO_PROXY for loopback.
    host = (urlsplit(url).hostname or "").removesuffix(".")
    try:
        address = ip_address(host)
    except ValueError:
        loopback = host == "localhost"
    else:
        if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        loopback = address.is_loopback
    return transport_class() if loopback else None


# ── VLM image description ──────────────────────────────────────────────────

_VLM_PROMPT = (
    "You are a visual observer for an embodied robot. "
    "Describe the scene in one concise English sentence. "
    "Mention the key objects, their positions relative to each other, "
    "and the type of room or area visible. "
    "Detected objects: {objects}. "
    "Reply with ONLY the description sentence, no extra text."
)


async def _vlm_describe(
    image_bytes: bytes,
    objects: List[ObjectCoord],
) -> Optional[str]:
    """Send image + object list to VLM, return a one-line scene description.

    Returns None when VLM is unavailable or on any failure.
    The caller falls back to template-based summary.
    """
    cfg = _vlm_config()
    if not cfg["base_url"] or (cfg["requires_key"] and not cfg["api_key"]):
        return None

    import httpx
    from robonix_api.llm import metrics

    # Build image content part
    img_b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{img_b64}"

    obj_labels = ", ".join(o.label for o in objects if o.label) or "unknown"
    prompt = _VLM_PROMPT.format(objects=obj_labels)

    url = f"{cfg['base_url'].rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    body: dict = {
        "model": cfg["model"],
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": 128,
        "temperature": 0.0,
    }

    try:
        with metrics.Call("memory", "observe", cfg["base_url"], cfg["model"]) as call:
            async with httpx.AsyncClient(
                timeout=30.0, transport=_vlm_transport(url, httpx.AsyncHTTPTransport)
            ) as client:
                r = await client.post(url, json=body, headers=headers)
            call.finish(r)
            if r.status_code >= 400:
                log.warning("observe: VLM returned %d: %s", r.status_code, r.text[:200])
                return None
            data = r.json()
    except Exception as e:
        log.warning("observe: VLM call failed: %s: %s", type(e).__name__, e)
        return None

    try:
        content = data["choices"][0]["message"]["content"]
        result = content.strip().strip('"').strip("'")
        log.info("vlm_describe: %s", result[:200])
        return result
    except (KeyError, IndexError, TypeError):
        log.warning("observe: unexpected VLM response shape")
        return None


# ── VLM QA over stored images + memory context ─────────────────────────────

# Max images sent together to the VLM for a question.  Kept at 4 so a query
# about the scene's bags can ship every candidate's frame in one call and let
# the VLM tell type/colour apart, instead of capping at 3 and dropping one.
VLM_QA_MAX_IMAGES = 4

_VLM_QA_PROMPT = (
    "You are answering questions about scenes an embodied robot observed "
    "during its patrol. Below are:\n"
    "  1. Memory context — what the robot recorded at each observation "
    "(object labels, spatial positions, scene type, summary).\n"
    "  2. Images — the camera frames captured at those observations.\n"
    "\n"
    "Use BOTH the memory context AND the images to answer the user's "
    "question. Be concise — one or two sentences. "
    "If the answer is not determinable from the provided information, say so."
)


async def vlm_answer_question(
    query: str,
    image_paths: List[str],
    node_contexts: List[str] | None = None,
    image_root: str = "",
    image_store=None,
    sent_images=None,
) -> Optional[str]:
    """Send user query + node context + stored images to VLM, return answer.

    Called by the search pipeline when ``vlm_qa=True`` and matching
    nodes carry ``image_refs``.  The VLM receives:
      - The user's question
      - Memory node context (summary, tags, objects, spatial)
      - The actual image files (loaded from Mongo via *image_store* when the
        refs are ``mongo:`` markers, else from disk)

    Returns None when VLM is unavailable or on any failure.
    """
    cfg = _vlm_config()
    if not cfg["base_url"] or (cfg["requires_key"] and not cfg["api_key"]):
        return None

    import httpx
    from robonix_api.llm import metrics

    # Load images (lazy: Mongo markers resolve through ImageStore, else disk).
    content_parts: List[Dict[str, Any]] = []
    if image_store is None and not image_root:
        image_store = ImageStore()
    root = Path(image_root).resolve()

    submitted = []
    for index, ref in enumerate(image_paths[:VLM_QA_MAX_IMAGES]):
        try:
            if image_store is not None:
                data = image_store.read_bytes_by_ref(ref)
            else:
                path = (root / ref).resolve()
                data = path.read_bytes() if path.is_relative_to(root.resolve()) and path.is_file() else None
        except OSError as exc:
            log.warning("could not read memory image %s: %s", ref, exc)
            continue
        if not data:
            continue
        if data.startswith(b"\xff\xd8"):
            media_type = "image/jpeg"
        elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            media_type = "image/webp"
        elif data.startswith((b"GIF87a", b"GIF89a")):
            media_type = "image/gif"
        elif data.startswith(b"\x89PNG") or not ref.lower().endswith((".jpg", ".jpeg")):
            media_type = "image/png"
        else:
            media_type = "image/jpeg"
        url = f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
        content_parts.append({"type": "image_url", "image_url": {"url": url}})
        submitted.append((index, url))

    # Build text prompt with memory context + user question
    text_prompt = _VLM_QA_PROMPT
    if node_contexts:
        text_prompt += "\n\nMemory context from the knowledge graph:\n"
        for i, ctx in enumerate(node_contexts, 1):
            text_prompt += f"\n  [{i}] {ctx}"
    text_prompt += f"\n\nUser question: {query}"

    if not content_parts and not node_contexts:
        return None
    content_parts.append({"type": "text", "text": text_prompt})

    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    body = {
        "model": cfg["model"],
        "messages": [{"role": "user", "content": content_parts}],
        "max_tokens": 256,
        "temperature": 0.0,
    }

    try:
        with metrics.Call("memory", "answer", cfg["base_url"], cfg["model"]) as call:
            async with httpx.AsyncClient(
                timeout=30.0, transport=_vlm_transport(url, httpx.AsyncHTTPTransport)
            ) as client:
                if sent_images is not None:
                    sent_images.extend(submitted)
                r = await client.post(url, json=body, headers=headers)
            call.finish(r)
            if r.status_code >= 400:
                log.warning("vlm_qa: VLM returned %d: %s", r.status_code, r.text[:200])
                return None
            data = r.json()
    except Exception as e:
        log.warning("vlm_qa: VLM call failed: %s: %s", type(e).__name__, e)
        return None

    try:
        answer = data["choices"][0]["message"]["content"].strip()
        log.info("vlm_qa: answer → %s", answer[:300])
        return answer
    except (KeyError, IndexError, TypeError):
        log.warning("vlm_qa: unexpected VLM response shape")
        return None


# ── Summary fallback ───────────────────────────────────────────────────────

def _template_summary(objects: List[ObjectCoord], scene_type: str) -> str:
    """Template-based summary when VLM is unavailable."""
    labels = [o.label for o in objects if o.label]
    obj_str = ", ".join(labels) if labels else "surroundings"
    loc = scene_type.replace("_", " ") if scene_type else "current area"
    return f"observed {obj_str} in the {loc}"


