# Reaction time: screen change to click

This example measures one number for a Cua Driver loop: how long after the screen changes does a click land. A fixture window shows a target and timestamps both the moment it appeared and the moment a click reached it. The harness drives the fixture through Driver and reports the fixture's own figures, split into the stages a loop designer can change.

It is a caller-side experiment. Nothing changes in Driver's tools, defaults or timing.

The harness sends real input, but only to the fixture process it started. The fixture window stays on top for the length of a run and never takes focus. It is opt-in and not part of CI.

## Run

macOS with Xcode command line tools, Python 3.9 or later, and a running Cua Driver with Accessibility and Screen Recording granted. The `pixels` policy also needs Pillow.

```sh
cd libs/cua-driver/examples/reaction-time
python3 reaction.py --suite --out results/baseline.json
```

The first run compiles `fixture_macos.swift` into `.build/`. The suite takes about four minutes. For one configuration:

```sh
python3 reaction.py --policy tree --post-action-wait none --cursor hidden
```

To measure a different Driver build, pass `--driver /path/to/cua-driver`. Every run uses the same seed, so the targets and gaps are identical across builds and configurations.

## What it reports

| Column | Meaning |
| --- | --- |
| `p50`, `p90`, `max` | Target shown until the click handler ran, on the fixture's clock |
| `perceive` | Target shown until the observation that revealed it returned |
| `decide` | That observation until the action call started |
| `act→hit` | Action call started until the click landed |
| `tail` | Click landed until the action call returned |
| `poll` | Median duration of one observation |
| `hits/s` | Hits over the measured span; the sustained click rate when the gap is zero |
| `false` | Clicks that reached a button that was not the live target |

`perceive + decide + act→hit` equals the reaction time. `tail` is not part of it, but the loop cannot observe again until the call returns, so it delays the next reaction.

## Loop policies

- `tree` reads the accessibility tree as fast as Driver answers and presses the target by element token.
- `pixels` reads screenshots, finds the target by colour and clicks its position.
- `wait-step` sends one `run_steps` call per target and lets Driver wait for the control by name.

`tree` and `pixels` are reflexes that already know what to look for. They measure the floor under any model, not an agent.

## The decide slot

The loop decides once per change of view, including changes that leave nothing to click.

- `--decide-ms N` sleeps for N ms on each decision, standing in for a model.
- `--decide-url URL --decide-model NAME` asks an OpenAI-compatible chat endpoint to pick one of the window's buttons by number. The model sees labels only and its answer is looked up in the harness's own table. `--decide-key-env VAR` names the variable that holds an API key, which is sent only over HTTPS or to this machine. `--decide-extra '{"…":…}'` merges fields into the request, for example to turn a model's thinking off.

```sh
python3 reaction.py --policy tree --post-action-wait none --cursor hidden \
  --decide-url http://127.0.0.1:8000/v1 --decide-model my-model
```

The endpoint adapter is checked against a local stub only. No model has been run through it yet.

## Baseline

Cua Driver 0.76.8 on an Apple M5 Max, macOS 27.3, 20 measured trials per row after 3 warm-up trials. All times in ms. The full record is in `evidence/macos-2026-12-18.json`.

| Configuration | p50 | p90 | perceive | decide | act→hit | tail | hits/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tree, driver defaults | 499 | 568 | 16 | 0 | 444 | 475 | 1.02 |
| tree, `post_action_wait: none` | 447 | 509 | 5 | 0 | 440 | 156 | 1.06 |
| tree, no wait, cursor hidden | 95 | 100 | 4 | 0 | 90 | 156 | 1.72 |
| pixels, no wait, cursor hidden | 69 | 90 | 33 | 0 | 34 | 102 | 1.79 |
| wait-step, no wait, cursor hidden | 150 | 197 | – | – | – | 156 | 1.58 |
| tree + 200 ms decide, no wait, hidden | 309 | 318 | 8 | 205 | 96 | 156 | 1.26 |
| tree, back to back, no wait, hidden | 258 | 263 | 165 | 0 | 93 | 156 | 3.83 |
| pixels, back to back, no wait, hidden | 194 | 204 | 156 | 0 | 37 | 101 | 5.06 |

Every row hit 20 of 20 targets with no false clicks.

What the rows show on this build:

- **The agent cursor's glide is most of a default click.** With the glide left on, a press lands about 440 ms after the call starts. Hidden, or visible with `--cursor fast` (a 1 ms glide), it lands in about 90 ms. `--cursor fast` measured 102 ms p50.
- **The post-action window watch is most of the wait after a click.** `post_action_wait: "none"` cuts the tail from 475 ms to 156 ms. The remaining 156 ms is still unexplained.
- **With both off, the reflex floor is 70 to 95 ms**, and a 200 ms decision lands a click in about 310 ms.
- **Back to back, the tail is the limit.** The next target appears while the previous call is still returning, so `perceive` grows to about 160 ms.
- **Driver's own wait is slower than polling it.** `wait-step` reacts in 150 ms against 95 ms for a client that polls the tree.

## Limits

- The fixture is a 12-button window. Its tree reads in 5 ms and its screenshot in about 40 ms. A large real window on the same machine took 26 ms and 85 to 100 ms, so `perceive` will be higher on real apps.
- "Shown" is stamped when the fixture commits the frame. The glass shows it up to one refresh later, so pixel-path figures are pessimistic by at most a frame.
- One machine, one Driver version, macOS only. The numbers compare configurations on this host. They are not a certification of any platform.
- About one screenshot read in 450 failed with `tool_invocation_failed` during development. The loop retries and reports the count as failed observations.
- `--cursor hidden` applies the same two session settings as Driver's experimental realtime mode.

## Fixture protocol

`--fixture PROGRAM` replaces the bundled fixture, for another platform or another kind of target. The program receives `--trials N --gap-ms MIN MAX --timeout-ms T --seed S` and writes one JSON object per line to stdout:

| Event | Fields |
| --- | --- |
| `ready` | `pid`, `window_id`; then it waits for one line on stdin before the first trial |
| `shown` | `trial`, `cell`, `t_ns` |
| `click` | `trial` (`-1` between trials), `cell`, `hit`, `t_ns` |
| `timeout` | `trial`, `cell`, `t_ns` |
| `done` | written last |

`t_ns` is `CLOCK_MONOTONIC_RAW` in nanoseconds, the clock the harness reads. The target is a button labelled `GO` filled with pure magenta, and the same cell is never the target twice in a row. Closing stdin ends the fixture.

## Offline checks

```sh
python3 -m unittest discover -s libs/cua-driver/examples/reaction-time -p 'test_*.py' -v
```

These cover the pairing and scoring, candidate extraction, colour detection, the loop's change gating and retry, and the endpoint adapter against a loopback stub. They need no desktop, Driver or network.
