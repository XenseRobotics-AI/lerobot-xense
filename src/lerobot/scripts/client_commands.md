# Lerobot-integration with BiARX5

## Prerequisites

### Hugging Face CLI login

Required before running any command with `--dataset.push_to_hub=true`:

```bash
huggingface-cli login
```

Paste your HuggingFace access token (with write permission) when prompted.
The token is stored at `~/.cache/huggingface/token` and persists across sessions.

## Config-driven teleop & record (recommended)

As the number of robots and datasets grows, prefer storing parameters in a YAML
under [`recipes/`](../../../recipes/) and passing its path, instead of
copy-pasting a long command from this file. Both `lerobot-teleoperate` and
`lerobot-record` accept `--config_path` (they share the same draccus parser):

```bash
# Teleoperate from a saved recipe
lerobot-teleoperate --config_path=recipes/teleop/bi_elite_cs66_rt/diagonal-08-xgripper.yaml

# Record from a saved recipe
lerobot-record --config_path=recipes/record/bi_elite_cs66_rt/test-xgripper.yaml

# Override anything ad-hoc — CLI flags win over the YAML
lerobot-record --config_path=recipes/record/bi_elite_cs66_rt/test-xgripper.yaml \
    --dataset.num_episodes=1 --resume=true
```

Recipes are split by CLI then by robot type (`recipes/{teleop,record}/<robot_type>/<name>.yaml`)
and are self-contained: each spells out both the bench hardware (cameras, SNs,
mount geometry, poses) and every honored tuning knob. One file per bench (teleop)
/ dataset (record) means a single source of truth plus provenance — recipes are
committed, so `git log recipes/` shows exactly what produced each dataset. See
[`recipes/README.md`](../../../recipes/README.md). Precedence is
`dataclass default < recipe < CLI`, so any flag below overrides the recipe.

**The per-robot flag lists below are a reference for one-off runs and debugging,
not the day-to-day path** — use `--config_path` with a recipe for real runs.
Bench hardware is no longer selected by name, so these examples spell out only
the arm identity; a real run needs the full hardware block a recipe carries.

## BiARX5 Robot lerobot-teleoperate command

With a TacCap RS00 end effector, use a recipe — it carries the arm preset
(`X5_taccap_rs00`, no CAN gripper motor), the `gripper:` block and the head
camera. See [`recipes/README.md`](../../../recipes/README.md):

```bash
lerobot-teleoperate --config_path=recipes/teleop/bi_arx5/template-taccap.yaml
```

The flag form below spells out only the arm identity, and pairs `bi_arx5` with
`mock_teleop`, which is the passive joint-monitor loop — it displays joint state
but commands nothing:

```bash
lerobot-teleoperate \
    --robot.type=bi_arx5 \
    --robot.enable_tactile=true \
    --teleop.type=mock_teleop \
    --fps=30 \
    --debug_timing=false \
    --display_data=true
```

## Bimanual Flexiv Rizon4 RT + Bi-Pico4 teleoperate command

```bash
lerobot-teleoperate \
    --robot.type=bi_flexiv_rizon4_rt \
    --teleop.type=bi_pico4 \
    --fps=30 \
    --display_data=true \
    --dryrun=true
```

## Bimanual Elite CS66 RT + Bi-Pico4 teleoperate command

```bash
lerobot-teleoperate \
    --robot.type=bi_elite_cs66_rt \
    --teleop.type=bi_pico4 \
    --fps=30 \
    --display_data=true


lerobot-teleoperate \
    --robot.type=bi_elite_cs66_rt \
    --teleop.type=bi_pico4 \
    --fps=30 \
    --dryrun=false
```

## BiARX5 Robot lerobot-record command

With a TacCap RS00 end effector, use the recipe (fill its `FILL-` values first):

```bash
lerobot-record --config_path=recipes/record/bi_arx5/test-taccap.yaml
```

Recording drives the arms from the teleoperator, so `mock_teleop` collects
frames the robot never tracked. The example below is the smoke-test wiring:

```bash
lerobot-record \
    --robot.type=bi_arx5 \
    --teleop.type=mock_teleop \
    --dataset.repo_id=Xense/xense_bi_arx5_test \
    --dataset.num_episodes=100 \
    --dataset.single_task="tie shoelaces" \
    --dataset.fps=30 \
    --dataset.episode_time_s=300 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --display_data=true \
    --resume=false \
    --dataset.push_to_hub=false
```

## BiARX5 Robot lerobot-annotate-reward command

```bash
lerobot-annotate-reward \
    --repo-id Xense/xense_bi_arx5_tie_shoelaces \
    --new-repo-id Vertax/test_annotated \
    --push-to-hub
```

## Bimanual Flexiv Rizon4 RT + Bi-Pico4 lerobot-record command

### forward mount (side-by-side)

```bash
lerobot-record \
    --robot.type=bi_flexiv_rizon4_rt \
    --robot.left_robot_sn=Rizon4s-063458 \
    --robot.right_robot_sn=Rizon4s-063670 \
    --teleop.type=bi_pico4 \
    --dataset.repo_id=Xense/assemble_box_with_phone_stand0430_merged \
    --dataset.num_episodes=5 \
    --dataset.single_task="Assemble the packaging by folding the flat box into shape, placing the metal phone stand inside, and closing the box properly" \
    --dataset.fps=30 \
    --dataset.episode_time_s=600 \
    --dataset.reset_time_s=120 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --resume=true \
    --dataset.push_to_hub=true \
    --display_data=false
```

```bash
lerobot-record \
    --robot.type=bi_flexiv_rizon4_rt \
    --robot.left_robot_sn=Rizon4s-062412 \
    --robot.right_robot_sn=Rizon4s-062881 \
    --teleop.type=bi_pico4 \
    --dataset.repo_id=Xense/forward-06_test \
    --dataset.num_episodes=5 \
    --dataset.single_task="forward-06 test" \
    --dataset.fps=30 \
    --dataset.episode_time_s=600 \
    --dataset.reset_time_s=120 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --resume=false \
    --dataset.push_to_hub=false \
    --display_data=false
```

```bash
lerobot-record \
    --robot.type=bi_flexiv_rizon4_rt \
    --robot.left_robot_sn=Rizon4s-063458 \
    --robot.right_robot_sn=Rizon4s-063670 \
    --teleop.type=bi_pico4 \
    --dataset.repo_id=Xense/shoe_insole_retrieval_and_packing0515 \
    --dataset.num_episodes=10 \
    --dataset.single_task="Open the shoe tongue, take the insole out of the shoe, put the insole back into the shoe, and pack the shoe into the shoebox" \
    --dataset.fps=30 \
    --dataset.episode_time_s=600 \
    --dataset.reset_time_s=120 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --resume=true \
    --dataset.push_to_hub=true \
    --display_data=false
```

```bash
lerobot-record \
    --robot.type=bi_flexiv_rizon4_rt \
    --robot.left_robot_sn=Rizon4s-063458 \
    --robot.right_robot_sn=Rizon4s-063670 \
    --teleop.type=bi_pico4 \
    --dataset.repo_id=Xense/newbalance_shoe_insole_retrieval_and_packing0515 \
    --dataset.num_episodes=10 \
    --dataset.single_task="Open the shoe tongue, take the insole out of the shoe, put the insole back into the shoe, and pack the shoe into the shoebox" \
    --dataset.fps=30 \
    --dataset.episode_time_s=600 \
    --dataset.reset_time_s=120 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --resume=true \
    --dataset.push_to_hub=true \
    --display_data=false
```

### side mount (facing each other)

```bash
lerobot-record \
    --robot.type=bi_flexiv_rizon4_rt \
    --robot.left_robot_sn=Rizon4-063423 \
    --robot.right_robot_sn=Rizon4-062855 \
    --teleop.type=bi_pico4 \
    --dataset.repo_id=Vertax/bi_flexiv_rt_pick_and_place \
    --dataset.num_episodes=50 \
    --dataset.single_task="pick up the cube and place it in the box" \
    --dataset.fps=30 \
    --dataset.episode_time_s=60 \
    --dataset.reset_time_s=20 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --resume=false \
    --dataset.push_to_hub=false \
    --display_data=false
```

**Current controller mapping during recording:**

| Button    | Action                                              |
| --------- | --------------------------------------------------- |
| Right `A` | Reset both arms to start pose (recording continues) |

Other record-control shortcuts are currently keyboard-driven:

| Input         | Action                                              |
| ------------- | --------------------------------------------------- |
| `Left Arrow`  | Discard current episode and re-record               |
| `Right Arrow` | Finish current episode early                        |
| `Esc`         | Stop the recording session                          |
| `Space`       | Reset both arms to start pose (recording continues) |

## ARX5 Robot lerobot-record command (use trlc_leader teleop)

```bash
lerobot-record \
    --robot.type=arx5_follower \
    --robot.control_mode=joint_control \
    --robot.arm_port=can3 \
    --teleop.type=trlc_leader \
    --teleop.port="/dev/ttyTRLC0" \
    --teleop.joint_signs "[1,1,1,1,1,1]" \
    --teleop.start_joints "[0.0,0.0,0.0,0.0,0.0,0.0]" \
    --dataset.repo_id=Vertax/arx5_trlc_pick_and_place \
    --dataset.num_episodes=50 \
    --dataset.single_task="pick up the cube and place it in the box" \
    --dataset.fps=30 \
    --dataset.episode_time_s=60 \
    --dataset.reset_time_s=15 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --resume=false \
    --dataset.push_to_hub=false \
    --display_data=true
```

An ARX5 with a TacCap RS00 end effector needs `--robot.arm_model=X5_taccap_rs00`
plus a `gripper:` block (a recipe is the sane way to carry both) — see
[`recipes/README.md`](../../../recipes/README.md).

## Bimanual Elite CS66 RT + Bi-Pico4 lerobot-record command

### Test record (smoke test: 2 short episodes, local only)

Recommended form — run the saved recipe (see
[`recipes/record/bi_elite_cs66_rt/test-xgripper.yaml`](../../../recipes/record/bi_elite_cs66_rt/test-xgripper.yaml)):

```bash
lerobot-record --config_path=recipes/record/bi_elite_cs66_rt/test-xgripper.yaml
```

Equivalent explicit command (for one-off runs / reference):

```bash
lerobot-record \
    --robot.type=bi_elite_cs66_rt \
    --robot.left_robot_ip=192.168.8.53 \
    --robot.right_robot_ip=192.168.8.223 \
    --teleop.type=bi_pico4 \
    --dataset.repo_id=Xense/bi_elite_cs66_rt_test \
    --dataset.num_episodes=2 \
    --dataset.single_task="pick up the cube and place it in the box" \
    --dataset.fps=30 \
    --dataset.episode_time_s=60 \
    --dataset.reset_time_s=15 \
    --dataset.streaming_encoding=true \
    --dataset.vcodec=auto \
    --resume=false \
    --dataset.push_to_hub=false \
    --display_data=true
```
