# Workbench Co-Pilot

[![tests](https://github.com/raahimnawaz/workbench-copilot/actions/workflows/tests.yml/badge.svg)](https://github.com/raahimnawaz/workbench-copilot/actions/workflows/tests.yml)

**A voice-controlled electronics lab assistant that sees the bench, debugs a circuit, fixes its firmware and moves tools with a robot arm.** It connects cameras, an ESP32 board, KiCad and an SO-101 arm through one agent.

Muse Voice Transcribe hears each request and **Muse Spark 1.3** routes it to the right tool. **SAM 3.1** finds the wires and objects in the camera views, and code turns the wires into a netlist checked against the firmware. **Muse Wonder 1.0** writes the firmware fix, which must compile before it's staged and is flashed only once you approve. **Muse Spark Open** answers simple questions and works out how to add new parts to the KiCad schematic. On the Mac, **Llama 3.2 3B** checks fast arm commands, which skip the cloud only when it agrees with fixed rules, and Kokoro speaks the replies.

The arm picks up and places known objects, such as a screwdriver, using its own inverse kinematics and safety checks.

Built in ten days (Oct 26 – Nov 4, 2026) for the Meta Global AI Developer Hackathon, Indie track, Push the Frontier.

## What it does

| You say | What happens |
|---|---|
| **"My LED isn't on. Check my wiring against the firmware."** | One photo of the breadboard becomes a netlist. Code compares it with the firmware's `pins.h` and reports the wire, the hole and the line of code to change. |
| **"Fix it."** | The fix is written as a diff, which must apply and compile in a sandbox. A failed one goes back once with the error. It's flashed to the ESP32 only when you say "go". |
| **"Put my screwdriver in my cup."** | The desk camera finds both in the arm's frame. Every pose of the pick and the put is solved before the first move, and the arm refuses any plan it can't finish safely. |
| **"Add my screen."** | The new part is wired to free GPIOs and drawn into a copy of the KiCad schematic, kept only if KiCad's electrical rules check passes. |
| **"Copilot, stop."** | The arm holds where it is, even mid-move or while the co-pilot is talking, and waiting requests are dropped. |

**Today's scope:** the demo board carries one signal wire, the reader needs flat pre-cut jumpers, and the arm handles objects whose sizes are in its config. It corrects the code to match the wiring; it doesn't rewire the board.

## The hard parts

The models are hosted. The engineering around them is in this repo: about 20,000 lines of Python, tests included, with 908 offline tests in CI.

**Moving an arm safely.** The SO-101 driver solves inverse kinematics by damped least squares, which stays stable near singularities, where a plain Jacobian inverse blows up. Every pose of a pick and a put is solved before the first one moves, so a move the arm can't finish never starts. Moves are quintic (minimum-jerk), capped at 45°/s per joint and 180 mm/s at the jaw tips, then re-aimed until every joint is within 0.2°. Every motor is cut if a joint strays 5° or the bus fails, and a spoken "stop" holds the arm mid-move. → [docs/arm.md](docs/arm.md)

**Reading a breadboard from one photo.** Four printed AprilTags map the photo to millimetres, so a bumped camera needs no recalibration. SAM 3.1 segments the wires while code fits the 63-row hole grid, including its scale: the board's top sits 10 mm above the sheet and looks 2% larger than life. Each wire tip snaps to the nearest hole within 1.3 mm and becomes part of a netlist. The same geometry, with height correction, puts a cup's centre within 3 mm on the desk. → [docs/perception.md](docs/perception.md)

**Letting a small model near a robot.** Plain rules propose an arm command, and Llama 3.2 3B on the Mac can only veto it; it never supplies a name, so it can't send the arm anywhere the rules didn't find. I fine-tuned it with a LoRA after Meta's Toolformer, keeping a label only when its tool call actually ran on a recorded bench. → [docs/agent.md](docs/agent.md#the-arms-fast-path-rules-llama-and-a-toolformer-style-fine-tune)

**Cutting the wait.** Code gathers the bench facts before the router's first call, tool calls run in parallel, and sending the whole conversation each time took a follow-up call from 12–14 s to about 2 s. A firmware diff must apply and compile in a sandbox before it's staged, and every paid call passes a budget guard. → [docs/agent.md](docs/agent.md#built-for-latency)

## Results

| Measured | Result |
|---|---|
| Spoken arm command, request to reply | **0.25 s** on the Mac, against 4.4 s through the cloud router, at no API cost |
| Wrong arm moves on 117 unseen phrasings | **0** with rules and model agreeing (model alone: 20, rules alone: 3) |
| Inverse kinematics on bench poses | **200 of 200** round-trip within 0.2 mm and 0.5° |
| Find the miswired GPIO, write the fix and compile it | **9 s** median over 29 takes |
| Learn a new part and add it to the schematic, rules-checked | **11 s** median over 29 takes |
| Toolformer-style fine-tune, right tool on 53 held-out requests | **47 → 50**, from 351 kept labels costing $0.99 |
| Over the build | API cost down by up to 75% and time waiting on models down by about 90%; a full demo costs about $0.06 |

The timings from every take and the measurements behind each design choice are in [docs/design.md](docs/design.md).

## How it fits together

```mermaid
flowchart TD
  mic["Bench mic"] --> ears["Muse Voice Transcribe<br>hears every utterance"]
  ears -->|"“Copilot, …”"| spark["Muse Spark 1.3<br>the router"]
  ears -.->|"an arm command"| llama["Llama 3.2 3B on this Mac<br>the arm's fast path"]
  ears -.->|"a question no tool<br>is needed for"| open["Muse Spark Open<br>on Baseten"]
  spark -->|"ask_coder"| wonder["Muse Wonder 1.0<br>writes the firmware fix"]
  wonder --> check["git apply --check<br>and a sandbox build"]
  check -->|"build_and_flash,<br>once you say go"| board["ESP32 demo board"]
  spark -->|"read_breadboard, locate"| sam["SAM 3.1 on the board<br>and desk cameras"]
  spark -->|"pick_up, put_down,<br>move_thing"| arm["SO-101 arm"]
  llama --> arm
  spark -->|"add_part"| open
  open --> kicad["KiCad: the part drawn<br>into a schematic copy,<br>rules checked"]
```

Muse Spark routes each request to a tool. The dashed lines are the two routes that skip it, for speed and cost. Replies show on a live HUD and are spoken by Kokoro on the Mac.

**Hardware:** SO-101 arm (six Feetech STS3215 servos), ESP32 DevKit on a breadboard, two Logitech C920 webcams, a USB mic and an Apple Silicon Mac. The full list is in [docs/setup.md](docs/setup.md#hardware).

## Try it without hardware

`--sim` runs the real models against a recorded bench, for about $0.025 a run on the Meta Model API.

```bash
git clone https://github.com/raahimnawaz/workbench-copilot && cd workbench-copilot
uv venv --python 3.12 && uv pip install -e '.[voice,dev]'
cp .env.example .env        # then add your META_API_KEY
echo "My LED isn't on. Check my wiring against the firmware." | .venv/bin/python -m wbc.agent --sim
```

Voice, the arm, the cameras and the HUD are covered in [docs/setup.md](docs/setup.md).

## Next

- **Arm:** 12 V servos, gravity-aware planning, and compliance from the servos' current draw.
- **Planning:** geometric IK, time-optimal timing (TOPP-RA), and constrained IK (Pink) with collision-checked paths (RRT-Connect in OMPL, or cuRobo).
- **Sensing:** a wrist camera with hand-eye calibration, metric depth and visual servoing, and V-JEPA 2 to tell a held tool from empty jaws.
- **Learning:** reinforcement learning in MuJoCo with domain randomisation, then fine-tuned on the arm; a learned policy (ACT, Diffusion Policy or SmolVLA) measured against this pipeline; learned grasps (Contact-GraspNet, AnyGrasp) from a depth camera.
- **System:** ROS 2 nodes with actions, tf2 and MoveIt, and hybrid recall (BM25 with embeddings).

Why each one, and when it would pay off: [docs/design.md](docs/design.md#after-the-hackathon). The research behind the current design: [where each idea is used](docs/design.md#where-each-idea-is-used).

## Documentation

| | |
|---|---|
| [docs/setup.md](docs/setup.md) | Install, run options, hardware |
| [docs/agent.md](docs/agent.md) | The router, the arm's fast path and the fine-tune |
| [docs/perception.md](docs/perception.md) | Reading the breadboard, finding things on the desk |
| [docs/arm.md](docs/arm.md) | The arm driver, its safety checks, pick and put |
| [docs/design.md](docs/design.md) | Design notes, measured results, references |
| [docs/credits.md](docs/credits.md) | What was built here and what it reuses, with licenses |

Builds on three earlier projects, as ideas rather than code: [singularity-guard](https://github.com/raahimnawaz/singularity-guard) (the damped least-squares IK the arm uses), [ros2-vision-nodes](https://github.com/raahimnawaz/ros2-vision-nodes) (the same perception → decision → action loop on a gesture-driven robot base) and [monocular-vo](https://github.com/raahimnawaz/monocular-vo) (calibrated capture, PnP and metric depth from Depth Anything v2, the basis for the planned wrist camera).

## Author and license

Raahim Nawaz ([@raahimnawaz](https://github.com/raahimnawaz)). Apache-2.0: see [LICENSE](LICENSE). Reused pieces keep their own licenses, listed in [docs/credits.md](docs/credits.md).
