#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

"""A task suite for the agent: real apps, outcomes checked outside the model.

Each task sets an app up, gives the agent one instruction, and then checks the
result by reading the app itself. Whether the model said "done" is recorded
but never counts as a pass: a pass is the right result on screen and a run
that stopped on its own.

It sends real input to Calculator, to TextEdit (only to an empty scratch
document it opens and closes without saving) and to the bundled form fixture.
macOS only.

    python3 tasks.py --model-url http://HOST:PORT/v1 --model NAME --model-api systemone
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import agent
import reaction
from reaction import Driver, tool_ok

Check = Tuple[bool, str]


class Context:
    """What a task's setup, check and teardown work with."""

    def __init__(self, driver: Driver, session: str):
        self.driver = driver
        self.session = session
        self.target: Dict[str, Any] = {}
        self.fixture: Optional[reaction.Fixture] = None
        self.scratch: Optional[Path] = None
        self.documents: List[str] = []

    def elements(self) -> List[Dict[str, Any]]:
        result = self.driver.call("get_window_state", dict(
            self.target, session=self.session, tree_format="elements", include_screenshot=False
        ))
        if not tool_ok(result):
            raise reaction.DriverError(reaction.tool_failure(result))
        state = result["structuredContent"]
        return list(state.get("elements") or []) + list(state.get("observations") or [])

    def click(self, role: str, label: str) -> bool:
        """Press a control by role and name, for setup and teardown only."""
        for element in self.elements():
            if element.get("role") == role and element.get("label") == label \
                    and element.get("element_token"):
                self.driver.call("click", {"element_token": element["element_token"],
                                           "session": self.session})
                time.sleep(0.3)
                return True
        return False

    def windows(self) -> List[Dict[str, Any]]:
        result = self.driver.call("list_windows", {"pid": self.target["pid"]})
        return list((result.get("structuredContent") or {}).get("windows") or [])


def open_app(context: Context, app: str, title: str = "") -> None:
    options = argparse.Namespace(pid=None, window_id=None, app=app, window_title=title)
    context.target = agent.resolve_target(context.driver, options)


# ── Calculator ─────────────────────────────────────────────────────────────


def calculator(context: Context) -> None:
    open_app(context, "Calculator")
    # A known start: Basic mode, nothing entered.
    if context.click("AXMenuBarItem", "View"):
        if not context.click("AXMenuItem", "Basic"):
            context.driver.call("press_key", dict(context.target, key="escape"))
    for _ in range(2):
        if not (context.click("AXButton", "All Clear") or context.click("AXButton", "Clear")):
            break


def display(context: Context) -> str:
    texts = [str(e.get("value") or "") for e in context.elements()
             if e.get("role") == "AXStaticText"]
    # A negative number reads "(, negative 7, )" to accessibility.
    last = (texts[-1] if texts else "").replace("\u2212", "-").replace("negative ", "-")
    return "".join(ch for ch in last if ch.isdigit() or ch in ".-")


def shows(expected: str) -> Callable[[Context], Check]:
    def check(context: Context) -> Check:
        got = display(context)
        return got == expected, f"display shows {got!r}, expected {expected!r}"
    return check


def scientific(context: Context) -> Check:
    labels = {e.get("label") for e in context.elements() if e.get("role") == "AXButton"}
    found = bool(labels & {"Sine", "sin", "Cosine", "cos"})
    return found, "scientific keys are " + ("shown" if found else "not shown")


# ── TextEdit ───────────────────────────────────────────────────────────────


def document_names() -> List[str]:
    done = subprocess.run(
        ["osascript", "-e", 'tell application "TextEdit" to get name of every document'],
        capture_output=True, text=True, timeout=20,
    )
    return [name.strip() for name in done.stdout.split(",") if name.strip()]


def textedit(context: Context) -> None:
    context.documents = document_names()
    folder = Path(tempfile.mkdtemp(prefix="cua-agent-task-"))
    context.scratch = folder / f"scratch-{os.getpid()}-{int(time.time() * 1000) % 100000}.txt"
    context.scratch.write_text("")
    subprocess.run(["open", "-g", "-a", "TextEdit", str(context.scratch)], check=True)
    for _ in range(40):
        time.sleep(0.25)
        try:
            open_app(context, "TextEdit", context.scratch.stem)
        except SystemExit:
            continue
        hide_fonts(context)
        return
    raise RuntimeError("TextEdit did not open the scratch document")


def close_scratch(context: Context) -> None:
    """Close, without saving, the scratch document and any document the task made.

    Only documents that were not open before the task are closed.
    """
    if context.scratch is None:
        return
    for name in document_names():
        if name in context.documents:
            continue
        script = ('tell application "TextEdit" to close (every document whose name is '
                  f'"{name}") saving no')
        subprocess.run(["osascript", "-e", script], capture_output=True, timeout=20)
    context.scratch.unlink(missing_ok=True)
    try:
        context.scratch.parent.rmdir()
    except OSError:
        pass


def document_is(expected: str) -> Callable[[Context], Check]:
    def check(context: Context) -> Check:
        got = next((str(e.get("value") or "") for e in context.elements()
                    if e.get("role") == "AXTextArea"), "")
        return got == expected, f"document holds {got!r}, expected {expected!r}"
    return check


def document_mentions(*words: str) -> Callable[[Context], Check]:
    """For text a model worded itself: one line, and it has the words asked for."""
    def check(context: Context) -> Check:
        got = next((str(e.get("value") or "") for e in context.elements()
                    if e.get("role") == "AXTextArea"), "").strip()
        ok = bool(got) and "\n" not in got and len(got) <= 200 \
            and all(word in got.lower() for word in words)
        return ok, f"document holds {got!r}, expected one line mentioning {list(words)}"
    return check


def fonts_shown(context: Context) -> bool:
    """The Fonts panel exists once it has been used; on screen is what counts."""
    return any(w.get("title") == "Fonts" and w.get("is_on_screen") for w in context.windows())


def hide_fonts(context: Context) -> None:
    if context.target and fonts_shown(context):
        context.click("AXMenuBarItem", "Format")
        context.click("AXMenuItem", "Font")
        context.click("AXMenuItem", "Hide Fonts")


def fonts_panel_open(context: Context) -> Check:
    # The panel can come up a moment after the menu item is clicked. Checked too
    # early, it fails this try and is left open, which fails the next one.
    deadline = time.monotonic() + 3
    while not fonts_shown(context) and time.monotonic() < deadline:
        time.sleep(0.1)
    found = fonts_shown(context)
    return found, "the Fonts panel is " + ("showing" if found else "not showing")


def close_fonts_and_scratch(context: Context) -> None:
    hide_fonts(context)
    close_scratch(context)


def new_document_is(expected: str) -> Callable[[Context], Check]:
    """A document made by the task holds the text; the scratch one stays empty."""
    def check(context: Context) -> Check:
        scratch = context.scratch.name if context.scratch else ""
        made = [n for n in document_names() if n not in context.documents and n != scratch]
        if len(made) != 1:
            return False, f"expected one new document, found {made}"
        script = f'tell application "TextEdit" to get text of document "{made[0]}"'
        done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                              timeout=20)
        got = done.stdout.rstrip("\n")
        return got == expected, f"new document {made[0]!r} holds {got!r}, expected {expected!r}"
    return check


# ── The bundled form fixture ───────────────────────────────────────────────


def form(context: Context) -> None:
    context.fixture = reaction.Fixture([reaction.build_fixture(), "--mode", "form"])
    context.target = {"pid": context.fixture.ready["pid"],
                      "window_id": context.fixture.ready["window_id"]}


def form_received(context: Context) -> Check:
    assert context.fixture is not None
    context.fixture.done.wait(2.0)
    event = next((e for e in context.fixture.snapshot() if e.get("event") == "submit"), None)
    got = {k: event.get(k) for k in agent.FORM_EXPECTED} if event else None
    return got == agent.FORM_EXPECTED, f"the form received {got}"


def grid(context: Context) -> None:
    """The reaction grid: three targets, then the window closes itself."""
    context.fixture = reaction.Fixture([
        reaction.build_fixture(), "--trials", "3", "--gap-ms", "500", "500",
        "--timeout-ms", "30000",
    ])
    context.target = {"pid": context.fixture.ready["pid"],
                      "window_id": context.fixture.ready["window_id"]}
    context.fixture.start()


def targets_hit(wanted: int) -> Callable[[Context], Check]:
    def check(context: Context) -> Check:
        assert context.fixture is not None
        clicks = [e for e in context.fixture.snapshot() if e.get("event") == "click"]
        hits = sum(1 for e in clicks if e.get("hit"))
        return hits == wanted and hits == len(clicks), \
            f"{hits} targets hit, {len(clicks) - hits} clicks elsewhere, expected {wanted} and 0"
    return check


def close_form(context: Context) -> None:
    if context.fixture is not None:
        context.fixture.close()


# ── The tasks ──────────────────────────────────────────────────────────────


class Task:
    def __init__(self, name: str, prompt: str, setup: Callable[[Context], None],
                 check: Callable[[Context], Check],
                 teardown: Optional[Callable[[Context], None]] = None, max_steps: int = 16,
                 allow_risky: bool = False, composes: bool = False, picture: bool = False,
                 ends: str = "done"):
        self.name = name
        self.prompt = prompt
        self.setup = setup
        self.check = check
        self.teardown = teardown
        self.max_steps = max_steps
        self.allow_risky = allow_risky
        # The text to type is not given in quotes, so some model has to word it.
        self.composes = composes
        # Done from the screenshot alone, with the control list withheld.
        self.picture = picture
        # How a correct run stops. "window_gone" is for a window that closes
        # itself when the work is finished.
        self.ends = ends


CALC = "Use the calculator to work out {}. Enter it one button at a time, press Equals, then stop."

TASKS = [
    Task("form-fill", agent.FORM_TASK, form, form_received, close_form, allow_risky=True),
    Task("picture-click", "The picture shows a grid of buttons. One of them is magenta. "
         "Click the middle of the magenta button. A new one turns magenta after each click. "
         "If no button is magenta, wait.",
         grid, targets_hit(3), close_form, allow_risky=True, picture=True, ends="window_gone"),
    Task("calc-multiply", CALC.format("12 times 7"), calculator, shows("84")),
    Task("calc-subtract", CALC.format("99 minus 45"), calculator, shows("54")),
    Task("calc-decimal", CALC.format("3.5 times 4"), calculator, shows("14")),
    Task("calc-chain", CALC.format("256 divided by 8, plus 9"), calculator, shows("41")),
    Task("calc-long", CALC.format("1024 divided by 16, minus 14, plus 100"), calculator,
         shows("150"), max_steps=20),
    Task("calc-sign", "In the calculator, enter 7, then change its sign, then stop.",
         calculator, shows("-7")),
    Task("calc-menu", "Switch the calculator to Scientific mode: open the View menu and "
         "choose Scientific, then stop.", calculator, scientific, calculator),
    Task("text-type", 'Type "Hello from the cua agent" into the document, then stop.',
         textedit, document_is("Hello from the cua agent"), close_scratch),
    Task("text-lines", 'Type "first line" into the document, then press the Return key in the '
         'document, then type "second line" into the document, then stop.',
         textedit, document_is("first line\nsecond line"), close_scratch),
    Task("text-compose", "Type one short sentence about the weather that mentions both the "
         "moon and the rain, then stop.", textedit, document_mentions("moon", "rain"),
         close_scratch, composes=True),
    Task("text-fonts", "Show the Fonts panel: open the Format menu, then the Font submenu, "
         "then choose Show Fonts, then stop.", textedit, fonts_panel_open,
         close_fonts_and_scratch),
    Task("text-new-window", 'Make a new document: open the File menu and choose New. Then type '
         '"written in the new window" into the new document, then stop.',
         textedit, new_document_is("written in the new window"), close_scratch),
]


def run_task(task: Task, driver: Driver, model: Any, writer: Any,
             options: argparse.Namespace, attempt: int) -> Dict[str, Any]:
    session = f"task-{os.getpid()}-{task.name}-{attempt}"
    context = Context(driver, session)
    record: Dict[str, Any] = {"task": task.name, "attempt": attempt}
    try:
        task.setup(context)
        reaction.configure_cursor(driver, session, options.cursor)
        runner = agent.Agent(
            driver, model, context.target, task.prompt, session, options.post_action_wait,
            options.screenshot or task.picture, allow_risky=task.allow_risky, writer=writer,
            picture_only=task.picture,
            min_probability=options.min_probability, bring_to_front=options.bring_to_front,
            log=(lambda line: print("    " + line, file=sys.stderr)) if options.verbose else None,
        )
        started = reaction.now_ns()
        outcome = runner.run(task.max_steps)
        record.update(
            status=outcome["status"], steps=len(outcome["steps"]),
            seconds=round((reaction.now_ns() - started) / 1e9, 2),
            actions=[step["action"] for step in outcome["steps"]],
        )
        time.sleep(0.4)  # let the app finish drawing what the last action did
        context.target = dict(runner.target)
        correct, detail = task.check(context)
        record.update(correct=correct, detail=detail,
                      passed=correct and outcome["status"] == task.ends)
    except (reaction.DriverError, RuntimeError, SystemExit, subprocess.SubprocessError) as error:
        record.update(status="setup_error", passed=False, correct=False, detail=str(error)[:200])
    finally:
        try:
            if task.teardown:
                task.teardown(context)
            driver.call("end_session", {"session": session})
        except Exception:  # a failed cleanup must not hide the result
            pass
    return record


def print_table(records: List[Dict[str, Any]]) -> None:
    print(f"\n{'task':<16} {'passed':>7} {'right result':>13} {'steps':>6} {'seconds':>8}  notes")
    print("-" * 78)
    for name in dict.fromkeys(r["task"] for r in records):
        runs = [r for r in records if r["task"] == name]
        finished = [r for r in runs if "steps" in r]
        notes = sorted({f"{r['status']}: {r['detail']}" for r in runs if not r["passed"]})
        steps = statistics.median(r["steps"] for r in finished) if finished else 0
        seconds = statistics.median(r["seconds"] for r in finished) if finished else 0
        print(f"{name:<16} {sum(r['passed'] for r in runs):>4}/{len(runs):<2} "
              f"{sum(r['correct'] for r in runs):>10}/{len(runs):<2} {steps:>6g} {seconds:>8.1f}"
              f"  {'; '.join(notes)[:90]}")
    total = len(records)
    print("-" * 78)
    print(f"{'all':<16} {sum(r['passed'] for r in records):>4}/{total}")
    print("\npassed: the right result, and the run stopped on its own, with done or, for "
          "picture-click, when its window closed.")


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="*", help="task names to run; default all")
    parser.add_argument("--list", action="store_true", help="list the tasks and exit")
    parser.add_argument("--repeat", type=int, default=1, help="runs of each task")
    parser.add_argument("--model-url")
    parser.add_argument("--model")
    parser.add_argument("--model-api", choices=reaction.APIS, default="chat")
    parser.add_argument("--model-key-env")
    parser.add_argument("--model-extra", default="{}")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--writer-url")
    parser.add_argument("--writer-model")
    parser.add_argument("--writer-api", choices=["chat", "responses"], default="chat")
    parser.add_argument("--writer-key-env")
    parser.add_argument("--screenshot", action="store_true")
    parser.add_argument("--min-probability", type=float, default=0.5)
    parser.add_argument("--bring-to-front", action="store_true",
                        help="activate an app whose window cannot be read in the background")
    parser.add_argument("--post-action-wait", choices=["default", "none"], default="default")
    parser.add_argument("--cursor", choices=["default", "fast", "hidden"], default="fast")
    parser.add_argument("--driver", default="cua-driver")
    parser.add_argument("--driver-args", default="mcp")
    parser.add_argument("--verbose", action="store_true", help="print every step")
    parser.add_argument("--out", type=Path, help="write every run as JSON to this file")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    options = parse(argv)
    if options.list:
        for task in TASKS:
            print(f"{task.name:<16} {task.prompt}")
        return 0
    if sys.platform != "darwin":
        raise SystemExit("the task suite drives macOS apps")
    chosen = [t for t in TASKS if not options.only or t.name in options.only]
    if options.model_api == "systemone":
        # A decisions model picks from a list. It cannot word text or name a point.
        skipped = [t.name for t in chosen
                   if t.picture or (t.composes and not options.writer_url)]
        chosen = [t for t in chosen if t.name not in skipped]
        if skipped:
            print(f"skipped, not possible with a decisions model alone: {skipped}")
    if not chosen:
        raise SystemExit("no such task; see --list")
    model, closers = agent.open_model(
        options.model_url, options.model, options.model_key_env, options.model_extra,
        options.max_tokens, False, options.model_api,
    )
    writer = None
    if options.writer_url:
        writer, more = agent.open_model(
            options.writer_url, options.writer_model, options.writer_key_env, "{}", 400, False,
            options.writer_api,
        )
        closers += more
    driver = Driver([options.driver] + options.driver_args.split())
    records: List[Dict[str, Any]] = []
    try:
        for task in chosen:
            for attempt in range(1, options.repeat + 1):
                record = run_task(task, driver, model, writer, options, attempt)
                records.append(record)
                mark = "PASS" if record["passed"] else "FAIL"
                print(f"{mark}  {task.name} #{attempt}: {record['status']}, {record['detail']}",
                      file=sys.stderr)
    finally:
        driver.close()
        for close in closers:
            close()
    print_table(records)
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(json.dumps(
            {"environment": reaction.environment(options.driver), "model": options.model,
             "model_api": options.model_api, "runs": records}, indent=2) + "\n")
        print(f"wrote {options.out}")
    return 0 if all(r["passed"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
