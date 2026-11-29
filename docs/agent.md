# The agent

How requests are routed between the models, and how spoken arm commands skip the cloud. Back to the [README](../README.md).

## How the router works

Every utterance is transcribed, and each one takes the first path that fits:

```mermaid
flowchart TD
  heard["An utterance, transcribed"] --> stop{"A stop?"}
  stop -->|"yes, even mid-turn"| halt["The arm holds where it is;<br>waiting requests<br>are dropped"]
  stop -->|no| wake{"Addressed<br>to it?"}
  wake -->|no| ignored["Ignored"]
  wake -->|yes| rules{"An arm<br>command?"}
  rules -->|yes| llama{"Llama<br>agrees?"}
  llama -->|yes| move["The tool runs<br>with no Spark call,<br>decided in about 0.25 s"]
  move -->|"it worked"| reply
  move -->|"the move failed"| spark
  llama -->|"no, or the server is off"| question
  rules -->|no| question{"A question with<br>no tool needed?"}
  question -->|yes| open["Muse Spark Open<br>on Baseten answers<br>from the bench facts"]
  open -->|"it answered"| reply
  open -->|"it failed"| spark
  question -->|no| spark["Muse Spark 1.3, given<br>pins.h and<br>the board read,<br>calling tools in parallel"]
  spark --> reply["The reply on the HUD,<br>its first two sentences<br>said by Kokoro"]
```

- **A stop** is "Copilot, stop", or "Stop!" on its own. It's heard while a turn runs and while the co-pilot speaks, and goes straight to `Bench.halt()`.
- **Addressed to it** means it starts with "Copilot", or answers the co-pilot's question in up to five words within 8 s.
- **An arm command** is found by plain rules (`wbc/agent/fast_arm.py`): its kind from trigger words, its thing and place from `fast_arm` in `config/models.yaml` or a note's quoted place. Questions, a "not", "I" and "we" statements, a bare "that" and unknown things aren't, and neither is a request with more than one command in it ("…and add my screen", "…then go home", two things named): that goes to Spark whole, which runs every part. Llama 3.2 3B on `mlx_lm.server` then has to name the same kind of command.
- **A question with no tool needed** starts with "what", "how", "is" and the like, and has none of "why", "fix", "flash", "move" and the rest, nor anything only the cameras, the arm, the notebook, the spend or the conversation can answer ("where", "holding", "cup", "earlier", "spent"…), nor a go-ahead such as "do it". When the bench facts don't answer it after all, Spark Open replies PASS and Spark takes it; a question to Baseten that stalls gives up after 20 s, with no retry, and Spark takes it too. `add_part` waits up to 180 s for Spark Open's longer reasoning.

Once a request reaches Muse Spark, it decides what runs, and every other model sits behind a tool:

- Before Spark's first call of a turn, code fetches the bench facts it will need (`router.prefetch`): `pins.h` and the board read, which is made once at start-up and kept for the session. The schematic isn't among them, since it would give the LED's fix away; Spark calls `read_schematic` when the design is asked about. Spark calls `read_breadboard` itself when you say the wiring changed.
- `ask_coder` sends a task, the bench facts and up to 4 files to Muse Wonder. The diff it returns must pass `git apply --check` and a PlatformIO build in a sandbox copy, and then it's staged in the working tree, never committed. A diff that fails either check goes back to Wonder once with the error and the build log, inside the same call, so Spark doesn't spend a round asking again. `build_and_flash` uploads it to the demo board once you say go, and Spark asks whether the LED is on.
- Tool calls in one round run in parallel. Every model id and price lives in `config/models.yaml`.
- **Budget stop:** every paid call checks tracked spend first. Nothing more goes out once it reaches `budget.limit_usd` ($140, just under the $150 credit), and the HUD warns once past `budget.warn_usd` ($100). Tracked spend lives in `.wbc/spend.json` and uses the estimated prices in `models.yaml`. Calls made elsewhere aren't counted, so keep the spend alert on the Meta Billing page as the backstop.

## Built for latency

The router is Muse Spark with every other model behind a tool. Over the build, the time spent waiting on models fell by about 90% and API cost by up to 75%. The changes behind that:

- **The whole conversation in every call**, instead of chaining calls on a stored response id: a follow-up call went from 12–14 s to about 2 s.
- **Bench facts gathered by code, up front.** Before the router's first call in a turn, code fetches `pins.h` and the board read in parallel, so the model doesn't spend a round asking for them. The board read is made once at start-up and kept for the session.
- **Parallel work.** Tool calls in one round run together, and a request that asks for an arm move and something else runs both at once.
- **Dead time hidden.** The coder's build sandbox is warmed at start-up, so a fix compiles in about 8 s instead of 14; the desk camera stays open, so a photo doesn't wait for it to settle; and the arm powers on while the photo is taken.
- **Checks before anything happens.** A firmware diff must pass `git apply --check` and a PlatformIO build in a sandbox before it's staged. One that fails goes back to the coder once, with the error and the build log, inside the same call. The flash waits for "go".
- **Sessions that survive.** Every turn is recorded and `--resume` picks the session up. A conversation that grows too long, or fails twice running, becomes a summary, and code never runs a tool twice across one. Turns the summary folds away come back when a request mentions them, ranked by BM25, a slow fade with age, and extra weight for turns that changed the bench.
- **A budget guard.** Every paid call checks tracked spend first, and nothing goes out past the limit.

## The arm's fast path: rules, Llama and a Toolformer-style fine-tune

A spoken arm command shouldn't wait on a cloud model. So arm commands take a hybrid path on this Mac (`wbc/agent/fast_arm.py`), where plain rules and a small local model each get a say, and the arm moves only when they agree:

```mermaid
flowchart TD
  req["“Put my screwdriver<br>in my cup”"] --> rules{"Plain rules:<br>an arm command?"}
  rules -->|"no: a question, a “not”,<br>“I…”, an unknown thing,<br>more than one command"| spark["Muse Spark"]
  rules -->|"yes: its kind, thing<br>and place"| llama{"Llama 3.2 3B:<br>the same kind?"}
  llama -->|"no, slow or off"| spark
  llama -->|yes| run["The tool runs,<br>no Spark call"]
  run -->|"the move failed"| spark
```

- **The rules propose, the model can only veto.** The rules take the kind of command from its trigger words ("put", "pick up", "go home"), and the thing and the place from the names in `fast_arm:` in `config/models.yaml`, or, for "put it away", from the place a note gives it in quotes. Llama 3.2 3B, served by `mlx_lm.server` with its prompt cache, then reads the same request and must name the same kind of command. It never supplies a name, so it can't send the arm to something the rules didn't find, and a request the rules don't take costs no model call at all.
- **Measured on 117 phrasings neither was tuned on:** the model alone would have moved the arm wrongly 20 times, the rules alone 3 times (each now caught by a rule), and the two agreeing never; 49 of the 62 real commands ran locally. A command takes about 0.25 s from request to reply, against about 4.4 s through Spark, and costs nothing.

### Teaching the local model, after Toolformer

Meta's Toolformer [1] teaches a model to use tools from labels it writes itself, keeping only the calls that help. Here a large model teaches a small one, and a label is kept only when its call works on the bench:

1. **Spark writes the requests** (`scripts/toolformer_data.py`): varied spoken requests for 13 intents, arm commands on the recorded desk's screwdriver, tray and cup, and the things that only sound like them (questions, "I put…", "don't…", idioms, wiring requests).
2. **Spark labels each one exactly as the fast path asks Llama:** the same instructions (`fast_arm.SYSTEM`) and the same bench state.
3. **Only labels that work are kept.** A label must match the intent its request was written for, and an arm call must run on the recorded bench (`--sim`): a `put_down` labeled while nothing is held fails there and is dropped. Toolformer keeps a call when it lowers the model's loss; this keeps one when it executes. Every phrasing the benchmark tests is left out, so the evaluation stays unseen.
4. **A LoRA on Modal** (`scripts/toolformer_train.py`): rank 8, alpha 16, on every layer's `q_proj` and `v_proj` [13], the loss on the answer only, 3 epochs at 2e-4 on one A10G, from Llama 3.2 3B Instruct.
5. **Back on this Mac** (`scripts/toolformer_mlx.py`): PEFT's adapter is transposed and renamed into the layout `mlx_lm.server` loads with `--adapter-path`, over the 4-bit model the fast path serves.

| Measured (Nov 3) | Result |
|---|---|
| Labels kept | 351 of 390, for $0.99 of Spark; 298 to train on and 53 held out |
| Right tool on the 53 held out (bf16, on Modal) | 47 before, 50 after |
| A fast-path answer on the 4-bit model, with the adapter | 0.18 s at the median |

The fast path serves the base model by default; the adapter loads on top of it with `--adapter-path`:

```bash
.venv/bin/python scripts/toolformer_data.py --exclude <benchmark phrasings>   # about $1: .wbc/toolformer/train.jsonl, valid.jsonl, labels.jsonl
.venv/bin/modal setup && .venv/bin/modal run scripts/toolformer_train.py   # under $1 on Modal: .wbc/toolformer/adapter-peft
.venv/bin/python scripts/toolformer_mlx.py                                   # free: .wbc/toolformer/adapter-mlx
mlx_lm.server --model mlx-community/Llama-3.2-3B-Instruct-4bit --adapter-path .wbc/toolformer/adapter-mlx --port 8090
```
