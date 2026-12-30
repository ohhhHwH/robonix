# Robonix dataset recorder

Run one recorder process beside a live deployment. It reads the selected robot from Soma, finds active primitive outputs through Atlas, and subscribes through the Python SDK. Stopping the recorder leaves the deployment running.

## Prepare the environment

Run these commands from the checkout root. Use the Python interpreter that matches the deployment's ROS 2 installation. ROS topics require the same message packages, middleware, network and ROS domain as the publishers. The Webots example runs ROS 2 inside its simulator container. Run the recorder in a compatible environment with a persistent output mount and access to Atlas.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/tools/record/rbnx-build/venv"
uv sync --locked --package robonix-record --python "$(command -v python3)"
rbnx codegen -p tools/record
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export ROBONIX_ATLAS=127.0.0.1:50051
```

Use the actual Atlas address of your deployment. Codegen produces the Soma and gRPC bindings in `tools/record/rbnx-build/codegen/proto_gen`. The recorder is a standalone client, so codegen may warn about the absent package manifest.

## Record a session

For a running Webots TIAGo Lite deployment with `office.wbt`, check that the RGB, depth, laser scan and chassis odometry streams deliver samples. The example also collects camera calibration when available.

```bash
manifest=robots/pal-tiago/deploy/webots/robonix_manifest.yaml
config=tools/record/examples/webots.yaml
robonix-record --manifest "$manifest" --config "$config" --preflight
robonix-record --manifest "$manifest" --config "$config" --output /data/office-001 --duration 10
robonix-record --read /data/office-001 --start-ns 3000000000 --end-ns 3200000000
```

Choose a new output directory for each session. The duration starts after preflight. Omit `--duration` to record until Ctrl+C or SIGTERM. A missing required stream prevents startup. The recorder exits with a nonzero status on an incomplete recording. Check disk capacity first. At 50 Hz, uncompressed 640 × 480 float32 depth alone needs about 61 MB/s.

To record motion in Webots, start the recorder without a duration. Wait for the recording message, then submit a navigation task to Pilot with `rbnx ask --json` in a second terminal. Use a reachable goal on the active map. Keep recording until Pilot reports the navigation result and odometry shows the robot has stopped. Press Ctrl+C in the recorder terminal to finalize the video. The recorder never issues motion commands.

## Record RTDL plans with sensor data

Set `ROBONIX_RTDL_SOCKET` before starting [Pilot](../../system/pilot/README.md#recording-rtdl-plans) or running `rbnx boot`. Use an existing private directory, for example `export ROBONIX_RTDL_SOCKET="$XDG_RUNTIME_DIR/pilot.sock"`. Run the recorder as the same user and pass the socket path explicitly. Without `--rtdl-socket`, the recorder only collects sensor data.

```bash
robonix-record --manifest "$manifest" --config "$config" --rtdl-socket "$ROBONIX_RTDL_SOCKET" --output /data/office-task
```

Wait for the recording message before submitting tasks. The recorder checks the socket subscription during preflight. It receives new events from all sessions on this Pilot. Plan arguments, results and replies can contain private data even after the recorder removes the session token and redacts common credential fields in JSON.

- `task/rtdl_plans.jsonl` contains each dispatched plan, including replans, with `session_id`, `plan_id`, `round`, `root_index` and the ordered `nodes` array. Child indices refer to that array.
- `task/rtdl_events.jsonl` contains status, task state, node state, batch result and final text events. The `event` field names the payload field. Match node states and batch results by `session_id` and `plan_id`. Both files use the same elapsed `start_ns` as `time_index.csv` and include `turn_id` when Pilot reports it.

Wait for Pilot's final reply and each plan's batch result before stopping. A final reply can arrive while a tree is still running. The `rtdl` entry in `qc.json` counts plans and events separately from sensor samples. It lists unfinished turns in `open_turns` and plans missing a batch result in `open_plans`. Either prevents publication of the manifest, as does a disconnect, malformed event or missing plan. A session with no tasks can still pass.

## Play a camera stream

Each RGB camera writes H.264 video directly to `streams/<stream_id>/part_000/video.mp4`. After stopping, open the file in a video player. Use `video_frame` (zero-based) and `video_pts_us` (microseconds from the first frame of this part) in `images_index.csv` or `time_index.csv` to locate a frame. Presentation times follow the monotonic receive intervals. Repeated device timestamps remain in the index. A new part starts at frame zero.

H.264 applies lossy compression and discards alpha. Choose `rgb_format: png` for lossless individual images. Closing an MP4 flushes the encoder and checks the container's frame count against the index before publishing the session.

## Read depth

By default, `depth_unit: mm` writes single-channel 16-bit PNG files at one millimetre per unit. The recorder rounds float32 metres to the nearest millimetre. Nonfinite values and results outside 1–65,535 mm become zero. Skip zero pixels before dividing by 1,000 to recover metres. PNG preserves the rounded integers exactly. `png_compress_level` defaults to 3 for depth and accepts 0–9.

Use `depth_unit: raw` for the original values in NPY files, including float32 metres with their invalid values or integer samples with unconfirmed units. To read existing and new recordings, follow each path and unit in `depth_index.csv`. For PNG, `encoding`, `step` and `is_bigendian` describe a packed little-endian `16UC1` buffer after decoding. The `source_*` columns describe the sensor message.

## Select streams

Without a recorder config, the deployment manifest must describe one robot. The recorder considers active instances in its enabled `primitive` list and subscribes to supported measurements. On shared deployments, restrict `providers` to the robot's deployment names and set `robot_id`. If several Soma instances are visible, also set `soma_provider`. A deployment without Soma needs explicit `soma: false`, `robot_id` and `providers`.

Use `include` for a selection, `required` for streams that must work, and `exclude` for exclusions. A selector can be a contract suffix such as `camera/rgb`, a full contract ID or an instance-qualified value such as `tiago_camera:camera/rgb`. If you supply `include`, the recorder selects its union with `required` and adds calibration for the selected cameras. Exclusions take precedence. A required contract must have at least one matching active instance, and every selected instance of that contract must pass preflight. Name the instance in the selector to require just that one.

The microphone requires permission to record, `audio: true` and an explicit microphone selector in `include` or `required`. To write PCM to WAV, set `sample_rate`, `channels` and `audio_encoding` under `options` for that stream. Supported PCM encodings are `pcm_u8`, `pcm_s16le`, `pcm_s24le` and `pcm_s32le`. Unknown or encoded audio stays in indexed byte blocks. Health and clock streams require `auxiliary: true`. A clock stream also needs `domain_id` under its options.

```yaml
include: [camera/rgb, camera/depth, chassis/odom, health/stream]
required: [chassis/odom]
auxiliary: true
options:
  camera/rgb:
    rgb_format: mp4
  camera/depth:
    depth_unit: mm
```

Instance-specific options override per-contract options. A provider exposing the same stream over ROS 2 and gRPC is recorded once, preferring ROS 2. Distinct providers have separate directories.

## Limit the recording rate

Set `max_hz` under a stream's `options` to keep the first sample in each receive-time window of 1 / `max_hz` seconds. Windows start at the session origin. Empty windows stay empty. The recorder keeps the original timestamps and leaves the publisher and other subscribers running at their usual rates. Matching limits on RGB and depth do not guarantee matched frames. Align the samples by timestamp.

```yaml
options:
  camera/rgb:
    max_hz: 15
  rear_camera:camera/rgb:
    max_hz: 7.5
```

Use a positive number. Omit `max_hz` to keep the source rate, or use `exclude` to disable a stream. Audio chunks and camera calibration must remain continuous. The recorder rejects rate limits on those streams.

The [Webots rate example](examples/webots-rates.yaml) records RGB at up to 15 Hz, depth and lidar at 5 Hz, odometry at 20 Hz and optional health at 1 Hz. Check the resolved limits with `--preflight`.

```bash
robonix-record --manifest robots/pal-tiago/deploy/webots/robonix_manifest.yaml --config tools/record/examples/webots-rates.yaml --output /data/office-limited --duration 60
```

## Inspect and verify

- `dataset_manifest.yaml` appears only after the recording finishes and file and count checks pass. `meta.yaml` records the robot and clock origin. `streams.yaml` maps stream IDs and parts to providers, contracts, registration IDs, transport settings and time descriptors.
- `streams/` contains per-stream parts. RGB uses MP4 by default. Millimetre depth uses PNG, raw depth uses NPY, scans use NPZ, and point clouds use binary PCD. Tables use CSV or JSONL. `calibration/` stores the active parameters and subsequent revisions.
- `time_index.csv` links each received and saved sample to its file, data row or audio byte range. Table rows start at one after the header. Audio offsets count payload bytes. The default read window uses monotonic nanoseconds since recording started, including its start and excluding its end. Audio blocks that overlap the window include clip offsets. Image rows include the calibration paths known at receipt.
- `source_ns` retains the original timestamp when available. `--domain-id` selects source time in a declared clock domain. Do not compare unlabelled device clocks across streams. A clock regression or reconnection starts a new part.
- `recording_events.jsonl` records interruptions and errors. In `qc.json`, `received = written + rate_limited + dropped + failed` per stream. Intentional skips count as `rate_limited`. Queue overflow counts as `dropped` and invalidates the recording. The recorder checks source sequence numbers before applying rate limits and reports any gaps in `sequence_gaps`. For streams without sequence numbers, use an independent subscriber to check for upstream loss.

The recorder polls Atlas every two seconds by default. It keeps working connections during query outages. Per-stream queues hold at most 128 waiting samples by default. The estimated payload limits are 64 MiB per stream and 512 MiB in total. Overflow drops new samples and invalidates the session. Overflow on a required stream also triggers early shutdown. The default disk reserve is 256 MiB. Run `robonix-record --help` to adjust these limits.

## Run tests

```bash
"$UV_PROJECT_ENVIRONMENT/bin/python" -m unittest discover -s tools/record/tests
```
