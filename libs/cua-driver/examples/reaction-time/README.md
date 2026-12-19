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
step  1  observe     80 ms  decide      1 ms  act    406 ms  type "Ada Lovelace" into text field "Name": confirmed
step  2  observe     19 ms  decide      1 ms  act    428 ms  type "London" into text field "City": confirmed
step  3  observe     36 ms  decide      1 ms  act    582 ms  click button "Submit": unverifiable
step  4  observe     22 ms  decide      1 ms  act      0 ms  done
done  (4 steps, 1.58 s)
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
- **A decisions model.** `--model-api systemone` posts to a System One decisions endpoint (`/systemone`; a full `…/v1/systemone` URL is also accepted). No text is generated. Each turn is one `choice` question whose options are the actions open on the screen: click each enabled control, type each quoted phrase from the task into each text input, press Return in a text input, press Tab or Escape, scroll when there is a scroll area, wait, done or fail. The window and the steps so far are the `state`. The answer is an option id, looked up in the agent's own table, and an id that was not offered sends nothing. `--screenshot` sends the picture in the request's `images`. When the model's best option scores under `--min-probability` (default 0.5) the run stops as `unsure` and sends nothing. In the question, a number of two or more digits is followed by its digits (`1024 (the digits 1, 0, 2, 4)`), outside quoted text.
- **Free text with a decisions model.** A decisions model writes nothing, so on its own it can only type phrases the task puts in double quotes. `--writer-url` and `--writer-model` name a chat model that words the rest: each text input gets one more option, "write text the task describes", and when the decisions model picks it the writer is asked for the text for that one field.
- **Staying in control.** `--dry-run` shows the first action and sends nothing. `--confirm` asks before each action. `--max-steps` (default 20) bounds a run. The agent types, presses Return, submits, sends, buys and quits without asking. `guard.py` holds the exceptions:
  - *Refused*, and the run ends as `blocked`: destroying something (a control named delete, erase, discard, "Don't Save" and the like, the Delete key outside a field, Return when a destructive button may have the focus, `rm` in a terminal), and secrets (a window, control or typed path that names a file such as `.env`, `id_rsa` or `passwords.txt`, "Show password", and apps such as Keychain Access). A window is judged by its app and title before the model or the caller is shown anything of it.
  - *Asked first*: opening a picture (a window, control or typed path that names an image file, and Photos), changing a control in System Settings (its sidebar, Back and search are free), restarting or logging out, `sudo` and `defaults write` in a terminal, and a click on a bare point, since nothing says what is there. On a terminal you are asked; with no one to ask the run ends as `needs_approval`.
  - `--allow-risky` turns all of it off.
- **Windows.** The agent starts on one window and follows the app. A window the app opens after an action (a dialog, a new document) becomes the one it works on, and when that closes it goes back. It never follows another app. An open window that a menu item or a Cmd shortcut brings forward, as the Window menu does, is followed too. When several windows match, the frontmost is used. `--app` starts the app in the background if it is not running. macOS gives accessibility no window for one an app made while in the background; the run then ends as `unreadable`, and `--bring-to-front` activates the app once instead, which takes keyboard focus.
- **Electron apps.** Claude, Slack, VS Code and other Electron apps show a web page, and the Driver refuses to type into one in the background (`background_unavailable`, with nothing sent). With `--bring-to-front` the agent sends that step once more with the app in front, and the app that was in front comes back. Without it, or if the app still refuses, the run ends as `refused` with the Driver's reason after the same step is refused three times.
- **Replacing text.** Typing adds to what a field holds. When the task says to overwrite, replace, clear or erase, the model is also offered "Replace everything in the field with …", which presses Cmd+A and then types. If the old text is still there afterwards, the step counts as refused.
- **Unquoted text.** A decisions model without a writer can type only what the task puts in double quotes. A task such as `type exactly: first line` ends at once as `bad_task`, with nothing sent and an example of how to word it. This goes by the wording, so it can miss some tasks. Curly quotes are accepted when the task has no straight ones.
- **Sending once.** A message that was typed, submitted and has left its box counts as sent. It is then not offered again, nor is a Send button once everything quoted is sent, and the result lists it as already sent, even when the run ends as `unsure`. A decisions model otherwise took the emptied box for a step not done and sent one report over and over. To have a text sent more than once, quote it that many times or say "twice" or "3 times".
- **Typing once.** Text in a document stays where it is, so it is counted by field: once a text was typed into a field as often as the task asks, it is not offered for that field again, whether or not the field shows it. Deleting or replacing the field's text starts the count again. Return is then not offered there either, if it was pressed, and confirmed, as often as the task mentions it. A task that gives a number ("3 times") does not limit Return. When everything quoted was sent and the model is only unsure whether to stop, the run ends as `done`.
- **Message bodies.** The body of a Mail message is a web page that can be typed in. macOS offers Writing Tools on such a page, and by that sign it is treated as a text field: typed into (after a click, which it needs first), replaced, and read back in the result. Text of several lines is offered only for multi-line fields; sent to a one-line field, its first line went into a mail's subject and the rest elsewhere.
- **Deleting text.** When the task says to delete, clear, remove or overwrite, a field that holds text also gets "Delete all the text in the field", which presses Cmd+A and Delete in that field. It exists only for text fields and message bodies. Deleting anything else stays refused.
- **Disabled buttons.** A disabled control is not offered. When the task names one, as with Mail's Send while the recipient is unconfirmed, the result says that it is there but disabled, so the caller does not keep asking. Mail enables Send only in its active window, so with `--bring-to-front` the window is first brought forward once and read again; the app that was in front gets the screen back when the run ends.
- **Repeated clicks.** The same click chosen a fourth time in a row, with the window unchanged, ends the run as `repeating`.
- **Repeated keys.** Return or Escape chosen a fourth time in a row ends the run as `repeating`, unless the task speaks of times, twice or blank lines.
- **Waiting for a reply.** When the task says to wait until a reply, response or answer is complete, the run does not end on the model's word: it stopped while one was still being written. The agent waits until no Stop button or "is responding" line is left and the window has been still for 3 s, for up to 3 minutes, and then ends as `waiting`. A window that never stops changing also ends that way, and an app that shows neither sign is judged by the 3 s alone.
- **Errors and refusals.** A step is called refused only when the Driver gave a reason for not sending it. A general error is reported as "error, may still have happened": Safari opened a tab and returned one.
- **A lost Return.** A background app sometimes drops a Return key, and TextEdit did so on every run for a while. With `--bring-to-front`, a Return in a native multi-line field that the Driver could not confirm is pressed once more with the app briefly in front, provided the window still looks the same 0.4 s later. It is never repeated in a one-line field or on a web page, where it could submit a form twice. If an app takes a Return late, at the very end of its text, the result is one extra blank line.
- **Pictures.** With `--screenshot` and a chat or Responses model, the model may also reply `click_at` with a point in the screenshot. `--picture-only` sends the picture and no control list, for a window that draws its own controls. A point is given on a scale of 0 to 1000 across the picture's width and height, and the agent converts it. The scale is stated because a vision model asked for pixels answered in pixels on some turns and in 0 to 1000 on others; with the scale stated its clicks were within 2 px of the target's centre.
- **Large windows.** A chat model is shown at most `--max-elements` controls (default 150); past that, disabled controls go first, then unnamed ones that take no text, then the menu bar. A decisions request is cut by size instead, to about 10,000 characters. A window that fits is sent whole. In one that does not, the state stops repeating the controls the options already name, and the least useful options go, with fields, the menu bar and controls the task names kept longest. If the server still answers that the input is too large, the request is cut by a third and sent again.
- **Web pages.** The Driver walks 250 nodes by default, which on a long page can end in the navigation bar. A window that was cut short is read to 4,000 nodes from then on, because a form opened on a long page can come last; the result is read in full (up to 12,000 characters of text).
- **Speed.** The cursor's glide animation is off by default (`--cursor fast`), so an action takes 0.35 to 0.6 s here. `--post-action-wait none` removes most of the rest, at the cost of the Driver's own check for a new window or dialog.

A chat model can only reply with one of eight actions: `click`, `click_at`, `type`, `key`, `scroll`, `wait`, `done`, `fail`. Each names a control by its number in the current list and by its name, or with `click_at` a point in the attached picture. When the number and the name disagree, the name wins if exactly one control has it, and otherwise the reply is refused. It cannot name a Driver tool, a process or a window, and a reply that is anything else sends nothing. Three such replies in a row end the run. Each driver result goes back to the model as a line of history.

The agent sends real input to the window you name, and the window's text goes to the model endpoint you name. Text in the window is given to the model as content, with an instruction not to obey it; that reduces but does not remove the risk of a page steering the model, so use `--confirm` on windows that show content you do not trust.

To measure the agent's reaction time, the harness runs it as a loop policy:

```sh
python3 reaction.py --policy agent --decide-stub --post-action-wait none --cursor hidden
python3 reaction.py --policy agent --decide-url http://127.0.0.1:8000/v1 --decide-model my-model
```

`--decide-api responses` selects the Responses API there, and `--decide-api systemone` a decisions endpoint, for the agent and for the plain decide slot.

Measured with waits off and cursor hidden. The decisions model is `pplx-decider-flash-v1.3`, self-hosted on the local network, and the chat model is `qwen3.8-flash-next` on the same Mac. The decisions rows hit 20 of 20 targets, and no row had a false click. The record is in `evidence/macos-2026-12-18-systemone.json`.

| Configuration | p50 | p90 | perceive | decide | act→hit | tail | hits/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tree, decisions model picks the button | 145 | 164 | 8 | 48 | 91 | 156 | 1.59 |
| agent, decisions model picks the action | 174 | 185 | 7 | 71 | 93 | 156 | 1.54 |
| agent, chat model writes the action (10 of 10) | 886 | 934 | 157 | 624 | 92 | 156 | 0.77 |

As a loop policy the agent keeps no history: each target is a fresh decision. Shown its earlier clicks on `GO`, the decisions model took the next one for already done and hit 0 of 10.

With the stub, which decides in under 1 ms, the agent reacted in 97 ms p50 with the waits off. Those are the loop's cost around a model, with no model in it.

## As an MCP tool

`mcp_server.py` serves the agent over MCP (stdio), so a chat application can hand it a task. It sits on top of `cua-driver mcp` and does not replace it. With the Driver's own tools the chat model makes one call per click. Here it makes one call per task, and the model the server was started with decides each step.

```json
{
  "command": "python3",
  "args": [
    "/path/to/reaction-time/mcp_server.py",
    "--model-url", "http://HOST:PORT/v1", "--model", "my-decisions-model",
    "--model-api", "systemone",
    "--writer-url", "http://HOST:PORT/v1", "--writer-model", "my-chat-model",
    "--bring-to-front"
  ]
}
```

| Tool | What it does |
| --- | --- |
| `run_task` | Takes `app` and `task`, with optional `window_title` and `max_steps`. Returns when the task ends or needs approval. |
| `approve_action` | Takes `run_id` and `approve`. Sends or refuses the action a paused task is waiting on. |
| `stop_task` | Takes `run_id`. Stops the task. Actions already sent are not undone. |

A result has the status, each step taken, and what the window showed at the end: its on-screen text and the contents of its text fields, with line breaks kept. That lets the chat model read an answer or check what was typed (a decisions model's `done` carries none). Text that appeared during the task comes first, marked NEW, because a chat model overlooked a reply that stood below a sidebar and a long history; it is left out when most of the window is new. The text is marked as what the app displayed, to be acted on only if the user asked to follow the app's replies.

- **Approval.** Opening a picture and changing a system setting are asked about; deleting and opening secrets are refused as `blocked` and cannot be approved (see Staying in control). If the client supports MCP elicitation, the person is asked directly. If not, `run_task` returns `needs_approval` with the pending action, and the task waits up to ten minutes for `approve_action`. The tool's description tells the chat model to ask the user and never to approve on its own, but nothing enforces that: with a client that has no elicitation, the chat model is the one that answers. `--allow-risky` turns every check off.
- **Progress and stopping.** Each step is sent as a progress notification when the call asks for progress. A cancelled call, or `stop_task`, stops the task before its next step.
- **One task at a time.** There is one desktop. A second `run_task` is refused while one is running or waiting.
- **An app with no window.** An app that is running with no window open is reopened in the background, as a click on its Dock icon would.

Run live through an MCP client with the decisions model: a nine-key calculation returned in 8.5 s with `Edit field: 133` in its result; "make a new document, then type" in a TextEdit that had no window took 2.5 s; and "quit the calculator" quit it. A window titled `.env` was blocked with none of its text in the result, a PNG in Preview waited for approval, and Edit > Delete was blocked. In Manifold Desktop, a chat model chained two calls: a 16-key calculation, then a new TextEdit document with the result it had read typed on the second line. Both were right. Not yet run against a real client: the elicitation path, progress, and cancel (covered by the offline tests with a scripted client).

For research, ask for one page per call, with the address in double quotes, and let the chat model read the page text in the result. Checked on Safari: opening a new window on a subreddit's newest posts took 8.8 s, and the result held all 25 posts. Before requests were cut to size, the same site failed on the first step, at about 4,500 tokens against a server batch of 4,096.

`--screenshot` sends the decisions model a picture with the list of controls. It can still pick only from the list. On one long form it raised the confidence of right picks (0.82 to 0.99, 0.92 to 0.98) for about 0.15 s more per decision. It also broke the long calculation, which skipped the division key in 5 of 5 runs and passed 4 of 4 without the picture, so leave it off unless the list alone is not enough. A wordy request for an empty box "under the NAME label" still went to the wrong box in one of two tries, so name the field: `Type "x" into the NAME field`.

If the tool fails with `No route to host` for a model on the local network while the same address works from a terminal, macOS is refusing local-network access to the application that started the server. This happened when an ad-hoc-signed app had been rebuilt while it was running; quitting and reopening it fixed it.

## The task suite

`tasks.py` runs the agent on real apps and checks each result outside the model, by reading the app. A pass is the right result on screen and a run that stopped on its own with `done`. The model saying `done` is never taken as proof.

```sh
python3 tasks.py --list
python3 tasks.py --model-url http://127.0.0.1:8000/v1 --model my-model \
  --repeat 3 --bring-to-front --out results/tasks.json
```

Add `--model-api systemone` for a decisions model, and `--writer-url` with `--writer-model` to give it a chat model for `text-compose`.

It sends real input to Calculator, to TextEdit and to the bundled form. In TextEdit it works only in an empty scratch document it opens, and it closes without saving only the documents that were not open before the task.

Three runs of each task with two models. The decisions model is `pplx-decider-flash-v1.3` on the local network, with `qwen3.8-flash-next` as its writer for `text-compose`. The chat model is `qwen3.8-flash-next` (a vision model, IQ4_NL, served by llama.cpp on the same Mac) over Chat Completions. The records are `evidence/macos-2026-12-19-tasks-decisions.json` and `evidence/macos-2026-12-19-tasks-chat.json`.

| Task | What it asks | Decisions model | Steps | Seconds | Chat model | Steps | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `form-fill` | Fill two fields and submit | 3/3 | 4 | 2.0 | 3/3 | 4 | 4.1 |
| `picture-click` | Click three targets from the screenshot alone | n/a | – | – | 3/3 | 6 | 7.6 |
| `calc-multiply` | 12 × 7 | 3/3 | 6 | 3.9 | 3/3 | 6 | 7.0 |
| `calc-subtract` | 99 − 45 | 3/3 | 7 | 4.5 | 3/3 | 7 | 8.1 |
| `calc-decimal` | 3.5 × 4 | 3/3 | 7 | 4.6 | 3/3 | 7 | 8.1 |
| `calc-chain` | 256 ÷ 8 + 9 | 3/3 | 9 | 5.9 | 3/3 | 9 | 11.0 |
| `calc-long` | 1024 ÷ 16 − 14 + 100 | 3/3 | 16 | 11.0 | 3/3 | 16 | 19.3 |
| `calc-sign` | Enter 7 and change its sign | 3/3 | 3 | 2.0 | 3/3 | 3 | 3.5 |
| `calc-menu` | Switch to Scientific from the View menu | 3/3 | 3 | 2.8 | 3/3 | 3 | 4.3 |
| `text-type` | Type a quoted sentence | 3/3 | 2 | 0.8 | 3/3 | 2 | 2.2 |
| `text-lines` | Two lines with Return between | 3/3 | 4 | 1.9 | 3/3 | 4 | 4.6 |
| `text-compose` | Word and type a sentence of its own | 3/3 | 2 | 1.6 | 3/3 | 2 | 2.4 |
| `text-fonts` | Format > Font > Show Fonts | 3/3 | 4 | 3.6 | 3/3 | 4 | 5.9 |
| `text-new-window` | File > New, then type in the new document | 3/3 | 4 | 2.2 | 3/3 | 4 | 4.5 |

39 of 39 and 42 of 42. One more pass of all fourteen over the Responses API with the chat model was 14 of 14 (`evidence/macos-2026-12-19-tasks-responses.json`). `picture-click` cannot be done by a decisions model, which picks from a list and cannot name a point. It ends when its window closes after the third target, not with `done`. The calculations are stated as goals ("work out 256 divided by 8, plus 9"), not as button lists.

What the suite turned up, each fixed in the agent or in the suite:

- **On-screen text needs its name.** Shown a bare `2`, the decisions model chose Clear over the next digit (0.47 for the digit). Shown `Edit field: 2`, it chose the digit at 0.91.
- **A decisions model does not split a number into keys.** After the first digit of 1024 it scored the next digit at 0.09 and preferred Clear. With the digits spelled out in the question the weakest step of that calculation scored 0.91.
- **A chat model slips on ids when the names are numbers.** Asked for the button `4` at `[10]`, it pressed `[11]`, and four calculator tasks failed. Having it give the name as well, and letting the name correct the id, took the suite from 8 of 12 to 24 of 24.
- **A chat model repeated finished steps.** It pressed Submit again after the form had gone through, and clicked a field before typing in it. The prompt now says a step listed as sent is done and that typing needs no click first: the form went from 10 steps to 4.
- **The scale of a picture point has to be stated.** See Pictures above.
- **A new window appears after the click returns.** The agent typed into the old document after File > New. It now watches for a new window after a menu item, a control ending in an ellipsis, or a Cmd shortcut.
- **A window made in the background cannot be read.** See Windows above. This first looked like an effect of TextEdit's Fonts panel being open. It is not: the document reads normally with the panel showing.
- **One list of risky words was too blunt.** It held up Submit, Send and Return, the point of most tasks, along with Delete. Pictures and settings are now asked about, destruction and secrets refused, and the rest goes ahead.
- **Two mistakes were in the suite.** Calculator applies operator precedence, so "1024 ÷ 16 − 14 × 3" is 22 and not the 150 the task expected; the agent had pressed every key correctly. And the Fonts panel stays in the window list when hidden, so the check now asks whether it is on screen.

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

Each of the three APIs has been run against one real model: see the task suite above.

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
- Each model path has now run against a real model, but only one of each kind: one decisions model, and one chat model that also served as the writer and the vision model. Another model may need different wording. One example: asked to click "whenever one of them is magenta", the vision model clicked the wrong column once in four clicks; asked to "click the middle of the magenta button", it hit 33 of 33.
- The check in `guard.py` reads names, in English. An icon button with no name, a file that does not look secret by its name, or a secret shown on an ordinary page passes it. Pictures on a web page are not asked about. A menu command that opens the selected file is judged only once the file's window is up.
- A decisions model is sensitive to the wording of the history it is shown. The Driver reports most clicks as `unverifiable`, meaning sent but not confirmed. Shown that word, the model treated finished steps as not done: in Calculator it pressed the six right buttons, then cleared the result and started again. The history now says `sent`, and on a replay of that state `done` went from 0.13 to 0.99. This is one model; another may need different wording.
- The task suite is fourteen tasks in two simple apps and one fixture. It shows the loop holds up there. It says little about a browser or a large app.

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

`test_mcp_server.py` covers the MCP server with a scripted agent: the handshake, the tool list, bad arguments, approval by tool and by elicitation, the wait for an answer running out, progress, cancelling and stopping.

These cover the pairing and scoring, candidate extraction, colour detection, the loop's change gating and retry, and the endpoint adapter against a loopback stub. For the agent they cover reading a window, checking a model's reply, the driver call each action becomes, the stub's rules, the Responses API's request and reply shapes, the options offered to a decisions model and its request, what is refused, asked about and let through, window following, unreadable windows, picture points and their scale, the check of an id against a name, spelling out numbers, the writer model, trimming a long control list, and whole runs against a fake form: to done, through a refused action, and stopping on bad replies, a dry run, a declined confirmation and the step limit. They need no desktop, Driver or network.
