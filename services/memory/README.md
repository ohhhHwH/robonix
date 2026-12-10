# memgraph — Scribe Mem structured memory service

Memgraph is Robonix's **structured CKG memory system** (formerly Scribe Mem):
it consumes `LogRecord` entries from Scribe Log and builds a causal knowledge
graph (CKG) with tag-indexed, vector-searchable memory nodes.

Runs in parallel with **memsearch** under the shared `robonix/service/memory/`
namespace — Pilot discovers both backends and the LLM chooses between them.

## Capability surface

| Contract | Behaviour |
|---|---|
| `robonix/service/memory/remember`       | Write a MemoryNode (tag → vector → graph) |
| `robonix/service/memory/hybrid_search` | Tag filter → BM25+Embedding hybrid → causal filter |
| `robonix/service/memory/promote`       | Promote short-term → long-term nodes |
| `robonix/service/memory/ptdl_remember` | Save executed RTDL trees and the task's final reply |
| `robonix/service/memory/ptdl_retrieve` | Retrieve task records and verdicts. Set `replay_only` to select verified successes |
| `robonix/service/memory/set_object_safety_note` | Set the handling note for an observed `obj_id`. An empty string clears it |
| `robonix/service/memory/mem_search` | Use `domain="scene"`, `vlm_qa=false` and `safety_notes_only=true` to read object IDs, labels and notes |

## Architecture

```
LogRecord ──[remember]──► MemoryNode
                              ├── TagIndex (inverted, O(1) filter)
                              ├── VectorStore (all-MiniLM-L6-v2 d=384, BM25+Cosine)
                              └── GraphStore (JSON persistence, causal edges)
```

## Task completion

Pilot sends the original question and executed trees under the same session and task IDs. The final save includes the ordered trees and the reply shown to the user. While saving, Memory requests a current camera frame and records its JPEG reference, camera timestamp in nanoseconds and SHA-256 digest. It uses the camera's MCP snapshot when available. Cameras that only expose a ROS 2 RGB stream require a local ROS installation and a reachable topic.

The save returns once the evidence is stored. A Memory thread reads the two texts and the saved JPEG, then writes `goal_status` and `goal_reason` on that execution. The verdict is `achieved`, `failed` or `unknown`. A missing answer, unavailable image or two unsuccessful model calls produce `unknown`. Startup resumes unfinished records using their original evidence.

MongoDB stores the frame in the owning `plan_tasks` document. File storage keeps the frame under `data/images/plans/<execution_id>/` and the record in `ptdl_store.json`. Repeating the question in another task creates a separate record.

Safety notes follow `obj_id` across observations. Writes return the object ID, note and number of changed observations. Memory preserves explicit notes in `safety_notes.json` under `AGENT_MEMORY_DIR`.

## Run standalone

```sh
cd services/memory
PYTHONPATH=. python3 -c "
import asyncio
from memory_service.service import MemoryService
svc = MemoryService()
asyncio.run(svc.init())
print(f'Nodes: {svc.graph.count()}')
"
```

## Configuration

- `ROBONIX_LLM_CATALOG` — optional model catalog. Search requires
  `json_object`; image observation requires `vision`. Search takes
  `MEMGRAPH_LLM_BASE_URL` or `VLM_BASE_URL` as its explicit endpoint and
  observation takes `VLM_BASE_URL`; without one the catalog supplies endpoint,
  key and model. A catalog that is used is validated at startup, before the HTTP
  hook opens, and again during initialization; an explicit endpoint is not
  validated against the catalog.
  The package hook uses the [catalog launcher](../../pylib/robonix-api/robonix_api/llm/README.md#deployment)
  to restrict inherited environment variables.
- `EMBEDDING_MODEL_PATH` — path to all-MiniLM-L6-v2 model directory
  (optional; otherwise sentence-transformers uses its standard model cache)
- Spatial records containing objects must provide their actual coordinate
  frame in `origin`; missing origins are rejected rather than labelled
  `world`.
- Falls back to deterministic hash embeddings when model unavailable
- `MEMGRAPH_CAMERA_PROVIDER` selects the RGB camera when multiple providers expose the same contract. `MEMGRAPH_IMAGE_DIR` sets the image root for scene and task frames.
- The completion check uses the observation vision model. Set `MEM_VLM_BASE_URL`, `MEM_VLM_MODEL` and `MEM_VLM_API_KEY` for an explicit endpoint, or configure a vision model in the catalog. Observation, image questions and completion checks connect directly to vision models on loopback addresses or `localhost`. Remote endpoints follow the service's proxy configuration.
- Normal startup clears scene observations unless `MEMGRAPH_KEEP_DATA=1`. Task records, their frames and object safety notes survive an ordinary restart. The explicit HTTP `POST /reset` also clears them.
