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
| `robonix/service/memory/list_mem_objects` | Page through current scene-memory objects by ID. Pass an empty JSON object for counts of the 32 most frequent labels and the total number of labels, or filter by a stored label and continue with `after=next_after`. Pages default to 8 objects and allow up to 20 |
| `robonix/service/memory/object_history` | Read previous observations or the latest position change for one `obj_id` |

Scene records tagged `pose_grid` keep the original description, pose, timestamps and photos. Memory skips translation and dense indexing for these records. Loading a retained scene removes its old grid vectors from Milvus. Keyword and graph lookups can still return the records.

## Architecture

```
LogRecord ──[remember]──► MemoryNode
                              ├── TagIndex (inverted, O(1) filter)
                              ├── VectorStore (all-MiniLM-L6-v2 d=384, BM25+Cosine)
                              └── GraphStore (JSON persistence, causal edges)
```

## Task completion

Pilot sends the original question and executed trees under the same session and task IDs. The final save includes the ordered trees and the reply shown to the user. While saving, Memory requests a current camera frame and records its JPEG reference, camera timestamp in nanoseconds and SHA-256 digest. It uses the camera's MCP snapshot when available. Cameras that only expose a ROS 2 RGB stream require a local ROS installation and a reachable topic.

Each executed `mem_search` contributes the text returned to Pilot. With `vlm_qa=true` (the default), Memory also retains the historical image bytes submitted for visual QA, their observation IDs and available frame timestamps. At task completion, including replies with no RTDL trees, Memory saves the current camera frame first and each distinct historical image in first-use order. `verification_evidence` holds the ordered references, digests and sources alongside the original question and final reply.

A background thread evaluates the saved evidence and writes `goal_status`, `goal_reason` and `verification_attempts` on the same execution. The model selects evidence appropriate to the question. Missing frames are identified in the request. An empty final reply or two unsuccessful model calls yield `unknown`. The worker resumes pending executions after restart.

New verification images live under `MEMGRAPH_IMAGE_DIR/plans/<execution_id>/` and survive observation rotation. The plan record in MongoDB or `ptdl_store.json` links to those files. Memory can also read the original single-frame records. Temporary search results live in `AGENT_MEMORY_DIR/verification_searches.sqlite3`. Finalization and explicit cancellation clear the affected records. Temporary records expire after 24 hours without another search for the same scope.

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
