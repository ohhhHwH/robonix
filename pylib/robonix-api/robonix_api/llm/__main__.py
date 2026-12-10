# SPDX-License-Identifier: MulanPSL-2.0
"""Launch a Python consumer with only runtime settings and catalog credentials."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from . import catalog_from_env


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m robonix_api.llm MODULE [ARGS...]")
    env = dict(os.environ)
    catalog = catalog_from_env()
    if catalog is not None:
        allowed = set(Path(__file__).with_name("runtime_env.txt").read_text().split())
        if sys.argv[1] == "memory_service.service":
            allowed.update(("MEMGRAPH_IMAGE_DIR", "MEMGRAPH_CAMERA_PROVIDER",
                            "MEMGRAPH_MONGO_URI", "MEMGRAPH_MILVUS_URI",
                            "MEMGRAPH_DISABLE_PLAN_MEMORY", "MEM_VLM_BASE_URL", "MEM_VLM_MODEL"))
            if (env.get("MEM_VLM_BASE_URL") or "").strip():
                allowed.add("MEM_VLM_API_KEY")
        # A key travels only with the endpoint it belongs to, so one
        # component's credential does not reach another.
        for endpoint, key in (
            ("VLM_BASE_URL", "VLM_API_KEY"),
            ("MEMGRAPH_LLM_BASE_URL", "MEMGRAPH_LLM_API_KEY"),
        ):
            if (env.get(endpoint) or "").strip():
                allowed.add(key)
        key_names = {model.api_key_env for model in catalog.models if model.api_key_env}
        allowed.update(key_names)
        env = {name: value for name, value in env.items() if name in allowed}
        env["ROBONIX_LLM_KEY_ENVS"] = ",".join(sorted(key_names))
    os.execve(sys.executable, [sys.executable, "-m", *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
