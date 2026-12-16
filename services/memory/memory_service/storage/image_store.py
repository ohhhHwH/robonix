"""Image Store — observation frames stored in MongoDB (BSON Binary) with a
local file-system fallback.

When a ``MongoBackend`` is available, frames are appended to the owning
node's ``images`` Binary array and ``list()`` returns opaque markers
(``mongo:{node_id}:{index}``) that stay lazy — the bytes are loaded only on
demand via ``read_bytes_by_ref`` (VLM QA path).  When Mongo is absent the
store falls back to ``data/images/{node_id}/frame_XXXX.jpg`` exactly as
before.

Per-node limit: ``MAX_IMAGES_PER_NODE`` (default 10).  When the limit is
reached, the oldest image is evicted before saving a new one (Mongo
``$pop -1``, disk oldest-file unlink).  ``list()`` always regenerates
markers from the current count, so eviction never leaves stale indices.

Orphan GC: ``gc_orphans()`` scans ``data/images/`` and removes
subdirectories whose ``node_id`` is no longer in the graph.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from pathlib import Path
from typing import List, Optional, Set

from .mongo_backend import _mongo_image_marker

log = logging.getLogger("scribe_mem")

_DEFAULT_IMAGE_ROOT = str(
    Path(__file__).resolve().parent.parent.parent / "data" / "images"
)

# Max images per node before oldest eviction.
_MAX_IMAGES_PER_NODE = int(os.environ.get("MAX_IMAGES_PER_NODE", "10"))


class ImageStore:
    """Store for observation images (Mongo Binary, disk fallback)."""

    def __init__(self, image_root: str = "", *, mongo=None):
        self._root = Path(image_root or _DEFAULT_IMAGE_ROOT)
        self._mongo = mongo

    @property
    def root(self) -> str:
        return str(self._root)

    @property
    def _mongo_ready(self) -> bool:
        return self._mongo is not None and self._mongo.available

    # ── Write ──────────────────────────────────────────────────────────

    def save(self, node_id: int | str, image_bytes: bytes) -> str:
        """Save one image frame for a node.  Returns the ref (marker or path).

        When the per-node image limit (``MAX_IMAGES_PER_NODE``) is
        reached, the oldest frame is evicted first.
        """
        if self._mongo_ready:
            if self._mongo.image_count(node_id) >= _MAX_IMAGES_PER_NODE:
                self._mongo.pop_oldest_image(node_id)
                log.debug("image_store: evicted oldest Mongo frame (node %s at limit %d)",
                          node_id, _MAX_IMAGES_PER_NODE)
            count = self._mongo.push_image(node_id, image_bytes)
            if count > 0:
                ref = _mongo_image_marker(node_id, count - 1)
                log.info("image_store: wrote %s (%.1f KB)",
                         ref, len(image_bytes) / 1024)
                return ref
            # Node doc missing in Mongo — fall through to disk.

        node_dir = self._node_dir(node_id)
        node_dir.mkdir(parents=True, exist_ok=True)

        # Enforce per-node limit — evict oldest if at capacity
        existing = _list_image_files(node_dir)
        if len(existing) >= _MAX_IMAGES_PER_NODE:
            oldest = existing[0]  # sorted by name → frame_0001 is oldest
            oldest.unlink(missing_ok=True)
            log.debug("image_store: evicted %s (node %s at limit %d)",
                      oldest.name, node_id, _MAX_IMAGES_PER_NODE)

        # Find next available sequence number (may reuse evicted slot)
        seq = 1
        used = {_extract_seq(f.name) for f in _list_image_files(node_dir)}
        while seq in used:
            seq += 1

        filename = f"frame_{seq:04d}.jpg"
        filepath = node_dir / filename

        if isinstance(node_id, str):
            tmp = filepath.with_suffix(".tmp")
            tmp.write_bytes(image_bytes)
            tmp.replace(filepath)
        else:
            filepath.write_bytes(image_bytes)

        rel = str(filepath.relative_to(self._root.parent.parent))
        log.info("image_store: wrote %s (%.1f KB)", rel, len(image_bytes) / 1024)
        return rel

    def save_verification_image(self, execution_id, data, media_type):
        directory = self._node_dir(execution_id)
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        ext = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}[media_type]
        path = directory / f"{digest}.{ext}"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return {"ref": str(path.relative_to(self._root.parent.parent)), "sha256": digest, "media_type": media_type}

    def save_batch(self, node_id: int, images: List[bytes]) -> List[str]:
        """Save multiple frames for one node."""
        paths: List[str] = []
        for img in images:
            paths.append(self.save(node_id, img))
        return paths

    # ── Read ───────────────────────────────────────────────────────────

    def list(self, node_id: int) -> List[str]:
        """Return refs of all images for a node, sorted by insertion order."""
        if self._mongo_ready:
            n = self._mongo.image_count(node_id)
            if n > 0:
                return [_mongo_image_marker(node_id, i) for i in range(n)]
        node_dir = self._node_dir(node_id)
        files = _list_image_files(node_dir)
        return [str(f.relative_to(self._root.parent.parent)) for f in files]

    def read_bytes_by_ref(self, ref: str) -> Optional[bytes]:
        """Read a stored frame by Mongo marker or by its path under the image root."""
        if ref.startswith("mongo:") and self._mongo_ready:
            try:
                _, nid_str, idx_str = ref.split(":")
                nid = nid_str if re.fullmatch(r"exec-[0-9a-f]{40}", nid_str) else int(nid_str)
                idx = int(idx_str)
                imgs = self._mongo.get_images(nid)
                return imgs[idx] if 0 <= idx < len(imgs) else None
            except (ValueError, IndexError):
                return None
        path = (self._root.parent.parent / ref).resolve()
        if not path.is_relative_to(self._root.resolve()) or not path.is_file():
            return None
        return path.read_bytes()

    def get_node_dir(self, node_id: int) -> str:
        """Return the absolute path to a node's image directory."""
        return str(self._node_dir(node_id))

    def count(self, node_id: int) -> int:
        """Number of images stored for a node."""
        if self._mongo_ready:
            return self._mongo.image_count(node_id)
        return len(self.list(node_id))

    def remove(self, node_id: int) -> bool:
        """Delete all images for a node.  Returns True if anything was deleted."""
        removed = self.remove_scene_files(node_id)
        if self._mongo_ready:
            if self._mongo.image_count(node_id) > 0:
                self._mongo.clear_images(node_id)
                removed = True
        log.debug("image_store: removed images for node %d", node_id)
        return removed

    def remove_scene_files(self, node_id: int) -> bool:
        """Only numeric scene owners can be reclaimed, never a plan archive."""
        if type(node_id) is not int or node_id < 0:
            raise ValueError("invalid scene image owner")
        directory = self._node_dir(node_id)
        if directory.is_symlink():
            raise ValueError("refusing to delete a linked image directory")
        if not directory.exists():
            return False
        shutil.rmtree(directory)
        return True

    # ── GC ─────────────────────────────────────────────────────────────

    def gc_orphans(self, valid_node_ids: Optional[Set[int]] = None) -> int:
        """Remove image directories for nodes that no longer exist.

        If *valid_node_ids* is None, all existing directories are checked
        against the graph store via the caller.

        Returns the count of removed directories.
        """
        if not self._root.exists():
            return 0

        removed = 0
        for child in self._root.iterdir():
            if not child.is_dir():
                continue
            try:
                nid = int(child.name)
            except ValueError:
                continue

            if valid_node_ids is not None and nid in valid_node_ids:
                continue  # still valid

            # If no valid_node_ids provided, only clean empty dirs
            if valid_node_ids is None:
                if not any(child.iterdir()):
                    child.rmdir()
                    removed += 1
            else:
                shutil.rmtree(str(child), ignore_errors=True)
                log.info("image_store: gc orphan dir for node %d", nid)
                removed += 1

        if removed:
            log.info("image_store: gc removed %d orphan directories", removed)
        return removed

    # ── Internal ──────────────────────────────────────────────────────

    def _node_dir(self, node_id: int | str) -> Path:
        if isinstance(node_id, str):
            if not re.fullmatch(r"exec-[0-9a-f]{40}", node_id):
                raise ValueError("invalid plan image owner")
            return self._root / "plans" / node_id
        return self._root / str(node_id)


# ── module-level helpers ──────────────────────────────────────────────

def _list_image_files(node_dir: Path) -> List[Path]:
    """Return sorted list of image files in *node_dir*."""
    if not node_dir.exists():
        return []
    files = sorted(node_dir.glob("frame_*.jpg")) + sorted(node_dir.glob("frame_*.png"))
    return files


def _extract_seq(filename: str) -> int:
    """Extract the sequence number from 'frame_0005.jpg' → 5."""
    import re
    m = re.search(r"frame_(\d+)", filename)
    return int(m.group(1)) if m else 0
