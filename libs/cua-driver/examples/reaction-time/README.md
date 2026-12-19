# Reaction time: screen change to click

This example holds a reaction-time harness and a small agent to run through it. The harness measures one number for a Cua Driver loop: how long after the screen changes does a click land. A fixture window shows a target and timestamps both the moment it appeared and the moment a click reached it. The harness drives the fixture through Driver and reports the fixture's own figures, split into the stages a loop designer can change.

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

## The agent

`agent.py` is a small working computer-use loop on Cua Driver. It works on one window: it reads the window's controls, shows them to an OpenAI-compatible chat model as a numbered list, and carries out the one action the model replies with, until the model says the task is done.

Try it with no model. `--demo` runs a form task on the bundled fixture, and the fixture reports what it received. `--stub` answers with `stub_model.py`, a rule-following stand-in that is not a model:

```sh
python3 agent.py --demo --stub
```

```text
step  1  observe     56 ms  decide      1 ms  act    917 ms  type "Ada Lovelace" into text field "Name": confirmed
step  2  observe     13 ms  decide      1 ms  act    715 ms  type "London" into text field "City": confirmed
step  3  observe      9 ms  decide      1 ms  act    942 ms  click button "Submit": unverifiable
step  4  observe     10 ms  decide      1 ms  act      0 ms  done
done  (4 steps, 2.67 s)
PASS: the fixture received {'name': 'Ada Lovelace', 'city': 'London'}
```

Then the same task with a model, and a task of your own in an app's window:

```sh
python3 agent.py --demo --model-url http://127.0.0.1:8000/v1 --model my-model
python3 agent.py --app TextEdit --task "Type hello into the document" \
  --model-url http://127.0.0.1:8000/v1 --model my-model --confirm
```

- **The window.** `--app NAME` with an optional `--window-title TEXT`, or `--pid` with `--window-id`. An app with no Dock icon, such as the fixture, is found by `--pid` only.
- **The model.** `--model-url` and `--model`, with `--model-key-env VAR` for an API key (sent only over HTTPS or to this machine) and `--model-extra '{"…":…}'` for extra request fields. `--screenshot` also sends the window's picture, for a vision model.
- **The API.** `--model-api chat` (the default) posts to `/chat/completions`. `--model-api responses` posts to `/responses`: the system prompt goes in `instructions`, the turn in `input`, the limit in `max_output_tokens` (at least 16), and the reply is read from the `output_text` parts of the reply's message items, so a reasoning item is skipped. Each request is complete in itself; nothing depends on the server storing a previous one. A null in `--model-extra` drops a field, for a model that refuses it: `--model-extra '{"temperature": null}'`.
- **A decisions model.** `--model-api systemone` posts to a System One decisions endpoint (`/systemone`; a full `…/v1/systemone` URL is also accepted). No text is generated. Each turn is one `choice` question whose options are the actions open on the screen: click each enabled control, type each quoted phrase from the task into each text field, wait, done or fail. The window and the steps so far are the `state`. The model's answer is an option id, looked up in the agent's own table, and an id that was not offered sends nothing. Because the model writes nothing, the text to type must appear in the task in double quotes, and keys and scrolling are not offered. `--screenshot` sends the picture in the request's `images`. When the model's best option scores under `--min-probability` (default 0.5) the run stops as `unsure` and sends nothing.
- **Staying in control.** `--dry-run` shows the first action and sends nothing. `--confirm` asks before each action. `--max-steps` (default 20) bounds a run.
- **Speed.** The Driver's defaults are kept, so an action takes 0.7 to 0.9 s here. `--post-action-wait none --cursor fast` removes most of that.

The model can only reply with one of seven actions: `click`, `type`, `key`, `scroll`, `wait`, `done`, `fail`. Each names a control by its number in the current list. It cannot name a Driver tool, a process, a window or a coordinate, and a reply that is anything else sends nothing. Three such replies in a row end the run. Each driver result goes back to the model as a line of history.

The agent sends real input to the window you name, and the window's text goes to the model endpoint you name. Text in the window is given to the model as content, with an instruction not to obey it; that reduces but does not remove the risk of a page steering the model, so use `--confirm` on windows that show content you do not trust.

To measure the agent's reaction time, the harness runs it as a loop policy:

```sh
python3 reaction.py --policy agent --decide-stub --post-action-wait none --cursor hidden
python3 reaction.py --policy agent --decide-url http://127.0.0.1:8000/v1 --decide-model my-model
```

`--decide-api responses` selects the Responses API there, and `--decide-api systemone` a decisions endpoint, for the agent and for the plain decide slot.

Measured with a decisions model (`pplx-decider-flash-v1.3`, self-hosted on the local network) deciding, waits off and cursor hidden, 20 of 20 targets and no false clicks in each row. The record is in `evidence/macos-2026-12-18-systemone.json`.

| Configuration | p50 | p90 | perceive | decide | act→hit | tail | hits/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tree, decisions model picks the button | 146 | 153 | 5 | 46 | 94 | 156 | 1.58 |
| agent, decisions model picks the action | 178 | 193 | 7 | 71 | 97 | 156 | 1.50 |

The form demo also passed three times in a row on that model, in 4 steps each, with decisions taking 50 to 260 ms.

With the stub, which decides in under 1 ms, the agent reacted in 96 ms p50 over 20 of 20 targets with the waits off, and 516 ms with the Driver's defaults (10 of 10). Those are the loop's cost around a model, with no model in it.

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
- `agent` runs the loop in `agent.py`: its prompt, its model and its actions, asked once per change of view.

`tree` and `pixels` are reflexes that already know what to look for. They measure the floor under any model, not an agent.

## The decide slot

The loop decides once per change of view, including changes that leave nothing to click.

- `--decide-ms N` sleeps for N ms on each decision, standing in for a model.
- `--decide-url URL --decide-model NAME` asks an OpenAI-compatible chat endpoint to pick one of the window's buttons by number. The model sees labels only and its answer is looked up in the harness's own table. `--decide-key-env VAR` names the variable that holds an API key, which is sent only over HTTPS or to this machine. `--decide-extra '{"…":…}'` merges fields into the request, for example to turn a model's thinking off.

```sh
python3 reaction.py --policy tree --post-action-wait none --cursor hidden \
  --decide-url http://127.0.0.1:8000/v1 --decide-model my-model
```

- `--decide-stub`, with `--policy agent`, uses the bundled stand-in instead of a model.

The Chat Completions and Responses paths are checked against local stubs only; no model has been run through them yet. The decisions path has been run against one real model.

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
- The agent acts through the accessibility tree only. It lists at most 150 controls and cannot click a position in a picture, so a window that exposes no controls (a canvas, a game) is out of its reach.
- A decisions model is sensitive to the wording of the history it is shown. The Driver reports most clicks as `unverifiable`, meaning sent but not confirmed. Shown that word, the model treated finished steps as not done: in Calculator it pressed the six right buttons, then cleared the result and started again. The history now says `sent`, and on a replay of that state `done` went from 0.13 to 0.99. This is one model; another may need different wording.
- On real apps the agent has run three tasks with the decisions model, once or twice each: typing a sentence into an empty TextEdit document, and two calculations in Calculator (six and nine button presses, the second stated as a goal with no button list). All three finished correctly and stopped. That is a small sample on simple windows.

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

The bundled fixture also has `--mode form`: a Name field, a City field and a Submit button. It writes `ready`, then `submit` with `name` and `city` as the fields held them when Submit was pressed, then `done`, and stays up showing "Submitted" until stdin closes.

## Offline checks

```sh
python3 -m unittest discover -s libs/cua-driver/examples/reaction-time -p 'test_*.py' -v
```

These cover the pairing and scoring, candidate extraction, colour detection, the loop's change gating and retry, and the endpoint adapter against a loopback stub. For the agent they cover reading a window, checking a model's reply, the driver call each action becomes, the stub's rules, the Responses API's request and reply shapes, the options offered to a decisions model and its request, and whole runs against a fake form: to done, through a refused action, and stopping on bad replies, a dry run, a declined confirmation and the step limit. They need no desktop, Driver or network.
