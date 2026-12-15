# SPDX-License-Identifier: MulanPSL-2.0
"""Capture the test container's Webots viewport and the robot's RGB image."""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
SIMULATOR = "robonix_tiago_sim"


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=5).strip()


def verified_simulator(batch):
    expected = (batch / "private/sim.identity").read_text().strip()
    observed = command("docker", "inspect", "-f",
                       "{{.Id}} {{.State.StartedAt}} {{.State.Running}}", SIMULATOR)
    if observed != f"{expected} true":
        raise RuntimeError("The active simulator is not the prepared test container")
    return observed.split()[0]


def webots_view(simulator, path):
    from PIL import ImageGrab

    mode, display = command("docker", "exec", simulator, "printenv",
                            "WEBOTS_HEADLESS_MODE", "ROBONIX_SIM_XDISPLAY").splitlines()
    if mode not in {"xvfb", "nvidia"} or not re.fullmatch(r":[1-9][0-9]*", display):
        raise RuntimeError("The test container does not have a dedicated Webots X display")
    tree = command("xwininfo", "-display", display, "-root", "-tree")
    window = re.search(r'^\s+0x[0-9a-f]+ "([^"]*\.wbt[^"]*Webots[^"]*)".*$', tree, re.M)
    if not window:
        raise RuntimeError("No Webots world window is visible in the test display")
    # Prefer Webots' OpenGL viewport to its enclosing window chrome.
    child = re.search(r'^\s+0x[0-9a-f]+ "Webots": \("webots-bin" "Webots"\).*$',
                      tree[window.end():], re.M)
    geometry = re.search(r'(\d+)x(\d+)[+-]\d+[+-]\d+\s+([+-]\d+)([+-]\d+)\s*$',
                         (child or window).group())
    if not geometry:
        raise RuntimeError("Could not locate the Webots viewport bounds")
    width, height, x, y = map(int, geometry.groups())
    stamp = time.time_ns()
    image = ImageGrab.grab(bbox=(x, y, x + width, y + height), xdisplay=display)
    image.save(path)
    return dict(source="Webots rendered viewport", captured_at_unix_ns=stamp,
                display=display, window_title=window[1], width=image.width, height=image.height)


def camera_view(path):
    from PIL import Image

    sys.path[:0] = [str(REPO / "services/memory"), str(REPO / "pylib/robonix-api")]
    from memory_service.core.verification import capture_frame

    os.environ.setdefault("MEMGRAPH_CAMERA_PROVIDER", "tiago_camera")
    frame, camera_stamp = capture_frame("office-demo3-observer")
    stamp = time.time_ns()
    with Image.open(io.BytesIO(frame)) as image:
        width, height = image.size
    path.write_bytes(frame)
    return dict(source="tiago_camera RGB", captured_at_unix_ns=stamp,
                camera_stamp_ns=camera_stamp, width=width, height=height)


def capture(batch, label):
    directory = batch / "evidence/screenshots"
    directory.mkdir(parents=True, exist_ok=True)
    simulator = verified_simulator(batch)
    result = {"label": label, "simulator_id": simulator, "images": []}
    for kind, extension in (("webots", "png"), ("robot", "jpg")):
        path = directory / f"{label}-{kind}.{extension}"
        try:
            frame = webots_view(simulator, path) if kind == "webots" else camera_view(path)
            frame.update(kind=kind, file=str(path.relative_to(batch)),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as exc:
            frame = dict(kind=kind, error=f"{type(exc).__name__}: {exc}")
        result["images"].append(frame)
    (directory / f"{label}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("label")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.label):
        parser.error("label must use letters, numbers, underscores or hyphens")
    result = capture(args.batch, args.label)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if any("file" in image for image in result["images"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
