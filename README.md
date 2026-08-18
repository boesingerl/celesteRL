# celesteRL: pixels to Forsaken City

celesteRL trains feed-forward PPO directly from Celeste pixels. The proven starter task is a deterministic two-obstacle room; the next curriculum exposes dash, directional dash, jumping, and hold-to-grab while advancing through the 19 main-route room transitions in Forsaken City.

The policy receives four stacked 64×64 RGB images. Each image represents a true player-centered 256×256 world view, rendered with simplified graphics and bilinearly downsampled. A factorized action is selected every four game frames:

```text
move_x ∈ {-1, 0, 1}  move_y ∈ {-1, 0, 1}
jump ∈ {off, on}     dash ∈ {off, on}     grab ∈ {off, on}
```

Grab is forced to Celeste's `Hold` mode while an RL task is active and the user's prior setting is restored afterwards. Debug position, velocity, stamina, dashes, room, and controllability are returned in `info["debug"]`; none are policy observations.

## Setup

Requirements are an Everest-enabled Celeste installation, Python 3.12, `uv`, and a .NET 7 SDK. Set the game path and install dependencies:

```bash
export CELESTE_PATH=/home/lboesinger/games/celeste-linux
uv sync
./scripts/bootstrap_dotnet.sh   # only if dotnet 7 is not already installed
./scripts/build_mod.sh
./scripts/install_mod.sh
```

The mod uses the installed vanilla `Celeste/1-ForsakenCity` map; it does not copy or modify chapter data. The custom `Maps/boesingerl/celesteRL/Benchmark.bin` remains the small regression task.

## One-instance validation

Launch Celeste, then test the benchmark and the first Forsaken room:

```bash
./scripts/launch.sh
uv run celeste-rl smoke
uv run celeste-rl --task-set forsaken-rooms smoke
CELESTE_RL_LIVE=1 uv run pytest tests/live/test_bridge.py
```

The bridge is lockstep: it installs controls, advances up to four updates, stops early on death or transition, renders once, and returns the post-action image. Intermediate route transitions settle with released controls; `settle_frames` is reported separately and is included in `game_frame`.

Unit tests do not require the game:

```bash
uv run pytest
```

## Eight-instance curriculum

The launcher is capped at eight instances after 16 exhausted the reference machine's memory. It creates isolated saves/temp directories, forces windowed/VSync-off/muted/Hold settings, starts games serially through Everest initialization, and leaves gameplay concurrent. Its watchdog terminates the cluster on a crash, dead process, low free memory, or excessive swap.

```bash
./scripts/install_hyprland_rules.sh
./scripts/launch_cluster.sh --instances 8 --runtime-dir runs/forsaken-cluster --monitor eDP-1
uv run celeste-rl --instances 8 --task-set forsaken-rooms smoke
```

Record a random baseline:

```bash
uv run celeste-rl --instances 8 --task-set forsaken-rooms random \
  --episodes 100 --seed 0 --output runs/forsaken-random.json
```

Run seed 0 of the room curriculum:

```bash
uv run celeste-rl --instances 8 --task-set forsaken-rooms train \
  --seeds 0 1 2 --output-dir runs/forsaken-rooms \
  --pid-file runs/forsaken-cluster/pids
```

For a fresh policy, the recommended staged curriculum first teaches jumping, crossing a dash-only gap, and climbing a wall with hold-to-grab before unlocking the vanilla rooms:

```bash
uv run celeste-rl --instances 8 --task-set control-to-forsaken train \
  --seeds 0 --output-dir runs/control-to-forsaken --pid-file runs/forsaken-cluster/pids
```

To resume an interrupted seed with its saved frontier state, point at a checkpoint while keeping the same seed/output directory and maximum budget:

```bash
uv run celeste-rl --instances 8 --task-set forsaken-rooms train --seeds 0 \
  --output-dir runs/forsaken-rooms --resume-model runs/forsaken-rooms/seed-0/checkpoints/CHECKPOINT.zip \
  --pid-file runs/forsaken-cluster/pids
```

For this task set, training defaults to a maximum of 1,000,000 aggregate decisions. The aggregate PPO rollout stays 512 decisions (64 from each of eight games), with batch size 64, 4 epochs, learning rate `1e-4`, gamma `0.99`, GAE lambda `0.95`, entropy coefficient `0.003`, and target KL `0.02`.

Reward is `5 × newly reached route progress - 0.001` per decision. Progress is monotonic within an episode, so moving backward and forward cannot farm reward. Success adds `+2`; death, timeout, and an off-route transition each add `-1`.

The curriculum begins with `lvl_1 → lvl_2`. A frontier unlocks after 100 completed frontier episodes with at least 80% rolling success. The newest room receives 50% of episodes and earlier unlocked rooms share the other 50%. After all 19 edges unlock, training performs 100,000 uniform consolidation decisions. Models are saved every 25,000 decisions and on every unlock; `curriculum.json` records frontier state.

After a seed, every room is evaluated for 100 deterministic episodes. Seeds 1 and 2 are gated until the previous seed achieves at least 90/100 in every room. Segment tasks (`lvl_1→lvl_6`, `lvl_6→lvl_9b`, `lvl_9b→lvl_end`) and the full chapter are defined but intentionally follow the room gate:

```bash
uv run celeste-rl --instances 8 --task-set forsaken-segments evaluate MODEL.zip --episodes 100
uv run celeste-rl --instances 8 --task-set forsaken-chapter evaluate MODEL.zip --episodes 100
```

Stop the cluster when finished:

```bash
./scripts/stop_cluster.sh runs/forsaken-cluster
```

CPU is the supported path. Eight CPU instances previously reached about 179 aggregate decisions/s; ROCm did not improve this small CNN workload and reduced safe memory headroom.

## Flood-fill checkpoint previews

Candidate checkpoint geometry can be inspected without changing training or reward code. The tool decodes the installed map through a Lönn checkout, expands solid tiles into player-sized configuration space, flood-fills the connected free region, and draws a shortest geometric route to the next room boundary:

```bash
uv run python tools/flood_fill_checkpoints.py \
  "$CELESTE_PATH/Content/Maps/1-ForsakenCity.bin" \
  --loenn /path/to/Loenn \
  --route lvl_1 lvl_2 lvl_3 lvl_4 lvl_3b lvl_5 lvl_6 \
  --output-dir runs/flood-fill/forsaken-preview
```

Gray is solid tile geometry, blue is player-sized reachable free space, green is the selected spawn, yellow is the geometric path, purple boxes are broad checkpoint candidates, and red marks valid cells along the next-room boundary. `candidates.json` records their tile/world coordinates.

These are inspection candidates, not physics-valid paths: the flood fill intentionally does not model gravity, jump arcs, stamina, hazards, or dash availability. No candidate should become a training reward until its overlay has been reviewed.

## Protocol v2

Requests are one JSON frame:

```json
{"protocol_version":2,"request_id":12,"command":"reset","task":{"id":"forsaken-room-lvl_1-to-lvl_2","area_sid":"Celeste/1-ForsakenCity","route":["lvl_1","lvl_2"],"entry_room":null}}
{"protocol_version":2,"request_id":13,"command":"step","action":{"move_x":1,"move_y":-1,"jump":false,"dash":true,"grab":true}}
```

A successful response contains JSON metadata followed by exactly 12,288 raw row-major RGB bytes. The client validates protocol and request IDs, instance identity, monotonic game frames, exact image shape/length, the complete action-space schema, and socket timeouts. Reset validates the area and every named route room before constructing a session.

TensorBoard logs PPO losses, reward/length, success, component action distributions, game frames, reset count, curriculum frontier, and decisions/second:

```bash
uv run tensorboard --logdir runs/forsaken-rooms/tensorboard
```

## Goal-conditioned controller experiment

The first hierarchical-control experiment keeps the existing checkpoint rewards unchanged while exposing the next reviewed checkpoint as a normalized relative `(dx, dy, valid)` goal. The policy still receives only pixels plus the requested goal; debug coordinates are used by the environment to construct the training target and are not direct policy observations.

Train the oracle checkpoint-conditioned controller on the reviewed `lvl_2 → lvl_3` transition:

```bash
uv run celeste-rl --instances 8 --task-set forsaken-rooms --task-index 1 train \
  --goal-conditioned --timesteps 250000 --seeds 0 1 2 \
  --output-dir runs/goal-controller-lvl-2-to-3 \
  --pid-file runs/forsaken-cluster/pids
```

Add dense distance-progress reward while retaining all existing task rewards:

```bash
uv run celeste-rl --instances 8 --task-set forsaken-rooms --task-index 1 train \
  --goal-conditioned --goal-reward-scale 1.0 --timesteps 250000 --seeds 0 1 2 \
  --output-dir runs/goal-controller-shaped-lvl-2-to-3 \
  --pid-file runs/forsaken-cluster/pids
```

The shaping term is the normalized decrease in distance to the current checkpoint
rectangle. Goal changes are handled between transitions, so selecting the next
checkpoint does not create a reward discontinuity.

Evaluation detects the model's dictionary observation space automatically:

```bash
uv run celeste-rl --instances 8 --task-set forsaken-rooms --task-index 1 evaluate \
  runs/goal-controller-lvl-2-to-3/seed-0/final_model.zip --episodes 100
```

Recurrence, semantic observations, side rooms, berries, cassette/heart collection, and parallelism beyond eight processes remain deferred.
