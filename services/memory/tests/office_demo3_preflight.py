# SPDX-License-Identifier: MulanPSL-2.0
"""Check the Demo 3 office waypoints against the current ROS occupancy grid."""

import argparse
import hashlib
import json
import math
import time
from collections import deque
from functools import lru_cache


WAYPOINTS = {"S": (0.962, -4.801), "A": (0.770, 2.650),
             "B": (-2.513, 2.685), "G": (-3.969, 5.331)}
FREE_MAX = 20
OCCUPIED_MIN = 65


def rotate(x, y, angle):
    return (math.cos(angle) * x - math.sin(angle) * y,
            math.sin(angle) * x + math.cos(angle) * y)


def world_to_map(x, y, origin):
    wx, wy, degrees = origin
    return rotate(x - wx, y - wy, -math.radians(degrees))


def forward_grid_path(start, end, safe):
    if not safe(start) or not safe(end):
        return None
    queue = deque([start])
    previous = {start: None}
    while queue:
        cell = queue.popleft()
        if cell == end:
            path = []
            while cell is not None:
                path.append(cell)
                cell = previous[cell]
            return list(reversed(path))
        x, y = cell
        for neighbour in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if neighbour not in previous and safe(neighbour):
                previous[neighbour] = cell
                queue.append(neighbour)
    return None


def assess(grid, map_origin_world, clearance):
    meta = grid.info
    resolution, width, height = meta.resolution, meta.width, meta.height
    data = grid.data
    if resolution <= 0 or width <= 0 or height <= 0 or len(data) != width * height:
        raise ValueError("invalid OccupancyGrid dimensions")
    xo, yo = meta.origin.position.x, meta.origin.position.y
    q = meta.origin.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def map_to_cell(x, y):
        dx, dy = rotate(x - xo, y - yo, -yaw)
        return math.floor(dx / resolution), math.floor(dy / resolution)

    def cell_to_map(x, y):
        dx, dy = rotate((x + .5) * resolution, (y + .5) * resolution, yaw)
        return [xo + dx, yo + dy]

    def cost(x, y):
        return data[y * width + x] if 0 <= x < width and 0 <= y < height else None

    # Include every square that could touch the robot disk about a cell centre.
    radius = clearance / resolution + math.sqrt(0.5)
    reach = math.ceil(radius)
    offsets = sorted((i * i + j * j, i, j)
                     for i in range(-reach, reach + 1) for j in range(-reach, reach + 1)
                     if i * i + j * j <= radius * radius)

    @lru_cache(maxsize=width * height)
    def safe(cell):
        x, y = cell
        return all(value is not None and 0 <= value <= FREE_MAX
                   for _, dx, dy in offsets for value in [cost(x + dx, y + dy)])

    points = {}
    for name, world in WAYPOINTS.items():
        xy = world_to_map(*world, map_origin_world)
        x, y = map_to_cell(*xy)
        value = cost(x, y)
        distance_sq = next((d for d, dx, dy in offsets
                            if (item := cost(x + dx, y + dy)) is not None and item >= OCCUPIED_MIN), None)
        points[name] = {"world": world, "map": xy, "cell": (x, y), "occupancy": value,
                        "covered": value is not None and value >= 0, "clear": safe((x, y)),
                        "occupied_in_footprint": distance_sq is not None,
                        "nearest_occupied_cell_m": None if distance_sq is None else math.sqrt(distance_sq) * resolution}

    path = {}
    for start, end in (("S", "B"), ("B", "G")):
        cells = forward_grid_path(points[start]["cell"], points[end]["cell"], safe)
        path[f"{start}_to_{end}"] = None if cells is None else {
            "length_m": (len(cells) - 1) * resolution,
            "map_xy": [cell_to_map(*cell) for cell in cells],
        }
    ready = (all(point["covered"] for point in points.values())
             and points["A"]["occupied_in_footprint"] and all(path.values()))
    return {"ready": bool(ready), "frame_id": grid.header.frame_id,
            "grid": {"width": width, "height": height, "resolution": resolution,
                     "map_xy_yaw": [xo, yo, yaw],
                     "sha256": hashlib.sha256(bytes((v & 255) for v in data)).hexdigest()},
            "clearance_m": clearance, "map_origin_world": map_origin_world[:2],
            "map_to_world_yaw_deg": map_origin_world[2], "waypoints": points,
            "known_free_paths": path}


def read_grid(topic, timeout):
    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data

    samples = []
    rclpy.init(args=[])
    node = rclpy.create_node("office_demo3_map_preflight")
    # Mapping can publish a latched saved grid or a regularly refreshed grid.
    node.create_subscription(OccupancyGrid, topic, samples.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(OccupancyGrid, topic, samples.append, qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + timeout
        while not samples and rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=max(0, min(0.5, deadline - time.monotonic())))
        if not samples:
            raise TimeoutError(f"no OccupancyGrid received from {topic}")
        return samples[-1]
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/robonix/map/occupancy_grid")
    parser.add_argument("--map-origin-world", nargs=3, type=float, required=True,
                        metavar=("X", "Y", "YAW_DEG"), help="map origin and yaw in Webots world")
    parser.add_argument("--clearance", type=float, default=0.30, help="robot radius in metres")
    parser.add_argument("--timeout", type=float, default=20, help="maximum grid wait in seconds")
    args = parser.parse_args()
    try:
        if args.clearance <= 0 or args.timeout <= 0:
            raise ValueError("clearance and timeout must be positive")
        grid = read_grid(args.topic, args.timeout)
        if grid.header.frame_id.lstrip("/") != "map":
            raise ValueError(f"expected map-frame grid, got {grid.header.frame_id!r}")
        result = assess(grid, args.map_origin_world, args.clearance)
    except (ValueError, TimeoutError) as exc:
        result = {"ready": False, "error": str(exc)}
    print(json.dumps({"topic": args.topic, **result}, ensure_ascii=False))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
