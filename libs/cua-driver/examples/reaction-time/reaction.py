#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

"""Reaction-time harness: how long from a screen change to a click landing.

A fixture window shows one target at a time and timestamps, on its own clock,
when the target appeared and when a click reached it. This harness drives the
fixture through Cua Driver with a loop policy and reports the fixture's
numbers, split into perceive, decide, act and the tail the caller waits after
the click has landed. The fixture is the oracle: nothing here is taken from a
driver receipt.

It sends real input, but only to the fixture process it started. Run it on a
desktop where a small always-on-top window for about a minute is acceptable.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
TARGET_LABEL = "GO"
# A failed observation is retried; this many in a row is a real fault.
MAX_CONSECUTIVE_OBSERVE_ERRORS = 20


def now_ns() -> int:
    """The fixture's clock, so both sides' timestamps subtract directly."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


# ── Driver and fixture processes ───────────────────────────────────────────


class DriverError(RuntimeError):
    pass


class Driver:
    """One persistent stdio MCP connection. Single-threaded and synchronous."""

    def __init__(self, command: List[str]):
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self._id = 0
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "reaction-time", "version": "0"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, message: Dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(message) + "\n").encode())
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise DriverError("driver closed the connection")
            reply = json.loads(line)
            if reply.get("id") != self._id:
                continue  # a notification
            if "error" in reply:
                raise DriverError(json.dumps(reply["error"])[:400])
            return reply["result"]

    def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return self._rpc("tools/call", {"name": tool, "arguments": arguments})

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def tool_ok(result: Dict[str, Any]) -> bool:
    return not result.get("isError")


def tool_failure(result: Dict[str, Any]) -> str:
    return json.dumps(result.get("structuredContent") or result.get("content"))[:300]


class Fixture:
    """The fixture process and a thread that collects its JSON events."""

    def __init__(self, command: List[str]):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.events: List[Dict[str, Any]] = []
        self.done = threading.Event()
        self._lock = threading.Lock()
        assert self.proc.stdout is not None
        first = self.proc.stdout.readline()
        if not first:
            raise RuntimeError("fixture exited before it was ready")
        self.ready = json.loads(first)
        if self.ready.get("event") != "ready":
            raise RuntimeError(f"unexpected first fixture event: {self.ready}")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            with self._lock:
                self.events.append(event)
            if event.get("event") == "done":
                break
        self.done.set()

    def start(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(b"start\n")
        self.proc.stdin.flush()

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.events)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def build_fixture() -> str:
    """Compile the macOS fixture next to this file when it is missing or old."""
    if sys.platform != "darwin":
        raise SystemExit(
            "The bundled fixture is macOS only. Pass --fixture with a program that speaks "
            "the same protocol (see README.md)."
        )
    source = HERE / "fixture_macos.swift"
    binary = HERE / ".build" / "reaction-fixture"
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        binary.parent.mkdir(exist_ok=True)
        print("building fixture…", file=sys.stderr)
        subprocess.run(
            ["swiftc", "-O", "-swift-version", "5", str(source), "-o", str(binary)], check=True
        )
    return str(binary)


# ── Observing ──────────────────────────────────────────────────────────────


class Candidate:
    """One thing the loop could do: a driver tool and its arguments."""

    def __init__(self, id: str, label: str, arguments: Dict[str, Any], tool: str = "click"):
        self.id = id
        self.label = label
        self.arguments = arguments
        self.tool = tool


class Observation:
    """What one read showed. The loop decides again only when `signature` changes."""

    def __init__(self, signature: Hashable, candidates: List[Candidate]):
        self.signature = signature
        self.candidates = candidates


def button_candidates(elements: List[Dict[str, Any]], action: Dict[str, Any]) -> List[Candidate]:
    """Every button in a `tree_format: "elements"` read, in tree order."""
    return [
        Candidate(
            str(element.get("automation_id") or element.get("element_index")),
            str(element.get("label") or ""),
            dict(action, element_token=element["element_token"]),
        )
        for element in elements
        if "Button" in str(element.get("role", "")) and element.get("element_token")
    ]


_HIGH = [255 if value > 200 else 0 for value in range(256)]
_LOW = [255 if value < 90 else 0 for value in range(256)]


def find_target_center(image: Any) -> Optional[Tuple[float, float]]:
    """Centre of the magenta target in a PIL image, in that image's pixels."""
    from PIL import ImageChops

    red, green, blue = image.convert("RGB").split()
    mask = ImageChops.multiply(
        ImageChops.multiply(red.point(_HIGH), green.point(_LOW)), blue.point(_HIGH)
    )
    box = mask.getbbox()
    if box is None or (box[2] - box[0]) * (box[3] - box[1]) < 16:
        return None
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


class TreePolicy:
    """Poll the accessibility tree; press a button by element token."""

    def __init__(self, base: Dict[str, Any], action: Dict[str, Any], _options: argparse.Namespace):
        self.read = dict(base, include_screenshot=False, tree_format="elements")
        self.action = dict(action, session=base["session"])

    def observe(self, driver: Driver) -> Observation:
        result = driver.call("get_window_state", self.read)
        if not tool_ok(result):
            raise DriverError("get_window_state: " + tool_failure(result))
        candidates = button_candidates(
            result["structuredContent"].get("elements") or [], self.action
        )
        return Observation(tuple((c.id, c.label) for c in candidates), candidates)


class PixelPolicy:
    """Poll screenshots; click the target's pixel position."""

    def __init__(self, base: Dict[str, Any], action: Dict[str, Any], options: argparse.Namespace):
        try:
            import PIL  # noqa: F401
        except ImportError:
            raise SystemExit("--policy pixels needs Pillow (pip install Pillow)")
        self.read = dict(
            base,
            include_accessibility_tree=False,
            max_image_dimension=options.max_image_dimension,
            screenshot_format=options.image_format,
        )
        self.action = dict(action, **base)

    def observe(self, driver: Driver) -> Observation:
        from PIL import Image

        result = driver.call("get_window_state", self.read)
        if not tool_ok(result):
            raise DriverError("get_window_state: " + tool_failure(result))
        data = next((c["data"] for c in result["content"] if c.get("type") == "image"), None)
        if data is None:
            raise DriverError("get_window_state returned no image")
        center = find_target_center(Image.open(io.BytesIO(base64.b64decode(data))))
        if center is None:
            return Observation(None, [])
        key = f"{round(center[0] / 16)},{round(center[1] / 16)}"
        click = dict(self.action, x=round(center[0], 1), y=round(center[1], 1))
        return Observation(key, [Candidate(key, TARGET_LABEL, click)])


POLLING = {"tree": TreePolicy, "pixels": PixelPolicy}
POLICIES = ["tree", "pixels", "wait-step", "agent"]


# ── Deciding ───────────────────────────────────────────────────────────────


class ReflexDecider:
    """No model: take the candidate labelled as the target.

    `delay_ms` stands in for a model's latency, paid on every decision,
    including the ones that find nothing to click.
    """

    def __init__(self, delay_ms: float = 0.0):
        self.delay_ms = delay_ms

    def decide(self, observation: Observation) -> Optional[Candidate]:
        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000)
        return next((c for c in observation.candidates if c.label == TARGET_LABEL), None)


SYSTEM_PROMPT = (
    "You choose which on-screen control to click. Reply with the number of exactly one "
    "option, or 0 if no option fits. Reply with the number only."
)


def choice_prompt(candidates: List[Candidate]) -> str:
    options = "\n".join(
        f'{number}. button "{c.label}"' for number, c in enumerate(candidates, start=1)
    )
    return f'Goal: click the button labelled "{TARGET_LABEL}".\nOptions:\n{options}'


def parse_choice(reply: str, count: int) -> Optional[int]:
    """Zero-based option index from a model reply; None for 0 or anything else."""
    match = re.search(r"-?\d+", reply or "")
    if match is None:
        return None
    number = int(match.group())
    return number - 1 if 1 <= number <= count else None


APIS = ["chat", "responses", "systemone"]


def responses_request(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Chat-style messages as the Responses API's `instructions` and `input`."""
    body: Dict[str, Any] = {"input": []}
    for message in messages:
        content = message["content"]
        if message["role"] == "system" and isinstance(content, str):
            body["instructions"] = content
            continue
        if isinstance(content, list):
            content = [
                {"type": "input_image", "image_url": part["image_url"]["url"]}
                if part.get("type") == "image_url"
                else {"type": "input_text", "text": part.get("text", "")}
                for part in content
            ]
        body["input"].append({"role": message["role"], "content": content})
    return body


def responses_text(reply: Dict[str, Any]) -> str:
    """The text of a Responses API reply: its message items, not its reasoning."""
    return "".join(
        part.get("text") or ""
        for item in reply.get("output") or [] if item.get("type") == "message"
        for part in item.get("content") or [] if part.get("type") == "output_text"
    )


class ChatClient:
    """An OpenAI-compatible model endpoint over one kept-open HTTP connection.

    `api` picks the wire format: "chat" posts to `/chat/completions`,
    "responses" to `/responses`. Callers pass chat-style messages to
    `complete` either way. "systemone" is a decisions endpoint, `/systemone`:
    it generates no text, and `choose` asks it to pick one of a closed set of
    options.
    The connection stays open so each request pays no new handshake. An API
    key is read from the named environment variable and is only ever sent
    over https or to this machine. A null in `extra` drops that field from
    the request, for a model that refuses it (`{"temperature": null}`).
    """

    def __init__(self, url: str, model: str, key_env: Optional[str], extra: Dict[str, Any],
                 max_tokens: int, timeout_s: float = 30.0, api: str = "chat"):
        if api not in APIS:
            raise SystemExit(f"the model API must be one of {APIS}")
        self.api = api
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise SystemExit(
                "the model URL must be an http(s) base URL such as http://host:8000/v1"
            )
        route = {"responses": "/responses", "systemone": "/systemone"}.get(
            api, "/chat/completions"
        )
        base = parts.path.rstrip("/")
        # A full …/v1/systemone URL is taken as it is.
        self.path = base if base.endswith(route) else base + route
        secure = parts.scheme == "https"
        factory = http.client.HTTPSConnection if secure else http.client.HTTPConnection
        self._connect = lambda: factory(parts.netloc, timeout=timeout_s)
        self.connection = self._connect()
        self.headers = {"Content-Type": "application/json"}
        key = os.environ.get(key_env) if key_env else None
        if key_env and not key:
            raise SystemExit(f"the API key variable {key_env} is not set")
        if key:
            if parts.scheme != "https" and parts.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise SystemExit("an API key is only sent over https or to this machine")
            self.headers["Authorization"] = f"Bearer {key}"
        # The Responses API names the limit differently and refuses one under 16.
        limit = {"max_output_tokens": max(max_tokens, 16)} if api == "responses" else {
            "max_tokens": max_tokens
        }
        body = dict({"model": model, "temperature": 0}, **limit)
        if api == "systemone":
            body = {"model": model}
        body.update(extra)
        self.body = {key: value for key, value in body.items() if value is not None}

    def _post(self, payload: bytes) -> Dict[str, Any]:
        for attempt in (0, 1):
            try:
                self.connection.request("POST", self.path, body=payload, headers=self.headers)
                response = self.connection.getresponse()
                text = response.read()
                if response.status != 200:
                    raise RuntimeError(
                        f"model endpoint returned {response.status}: {text[:200]!r}"
                    )
                return json.loads(text)
            except (http.client.HTTPException, ConnectionError, OSError):
                # A dropped keep-alive connection is reopened once.
                self.connection.close()
                self.connection = self._connect()
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def complete(self, messages: List[Dict[str, Any]]) -> str:
        """The assistant's reply text for these messages."""
        if self.api == "responses":
            payload = dict(self.body, **responses_request(messages))
            return responses_text(self._post(json.dumps(payload).encode()))
        reply = self._post(json.dumps(dict(self.body, messages=messages)).encode())
        return (reply.get("choices") or [{}])[0].get("message", {}).get("content") or ""

    def choose(self, state: str, instructions: str, criteria: Dict[str, str],
               images: Optional[List[str]] = None) -> Tuple[Optional[str], Dict[str, float]]:
        """One System One choice: the picked option id and every option's probability.

        The id is None when the reply names none of the options that were
        offered, so a caller never acts on an id it did not supply.
        """
        question = {"type": "choice", "instructions": instructions, "criteria": criteria}
        payload = dict(self.body, state=state, questions={"action": question})
        if images:
            payload["images"] = images
        reply = self._post(json.dumps(payload).encode())
        answer = (reply.get("answers") or {}).get("action") or {}
        picked = answer.get("choice")
        raw = answer.get("probabilities")
        scores = {
            str(option): float(score) for option, score in (raw or {}).items()
            if isinstance(score, (int, float)) and not isinstance(score, bool)
        } if isinstance(raw, dict) else {}
        return (picked if picked in criteria else None), scores

    def close(self) -> None:
        self.connection.close()


class ModelDecider:
    """Ask an OpenAI-compatible chat endpoint to pick one candidate by number.

    The model sees only the candidates' labels. It cannot name a tool, an
    argument or a coordinate: its answer is looked up in the caller's table.
    With the "systemone" API the candidates are the options of one decision
    and no text is generated at all.
    """

    def __init__(self, url: str, model: str, key_env: Optional[str], extra: Dict[str, Any],
                 max_tokens: int, timeout_s: float = 30.0, api: str = "chat"):
        self.client = ChatClient(url, model, key_env, extra, max_tokens, timeout_s, api)
        self.invalid = 0

    def close(self) -> None:
        self.client.close()

    def decide(self, observation: Observation) -> Optional[Candidate]:
        if not observation.candidates:
            return None
        if self.client.api == "systemone":
            options = {f"b{n}": f'The button labelled "{c.label}"'
                       for n, c in enumerate(observation.candidates)}
            options["none"] = "No button has that label"
            picked, _ = self.client.choose(
                "A window with these buttons: "
                + ", ".join(f'"{c.label}"' for c in observation.candidates),
                f'Which button is labelled "{TARGET_LABEL}"?', options,
            )
            if picked is None:
                self.invalid += 1
            return observation.candidates[int(picked[1:])] if picked not in (None, "none") else None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": choice_prompt(observation.candidates)},
        ]
        text = self.client.complete(messages)
        index = parse_choice(text, len(observation.candidates))
        if index is None:
            if not re.fullmatch(r"\s*0\s*\.?\s*", text):
                self.invalid += 1
            return None
        return observation.candidates[index]


# ── The loops ──────────────────────────────────────────────────────────────


def run_polling(
    policy: Any, decider: Any, driver: Driver, fixture: Fixture
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Observe as fast as the driver answers; decide whenever the view changes."""
    attempts: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {"polls_ns": [], "decisions_ns": [], "observe_errors": 0}
    last_signature: Hashable = object()
    consecutive = 0
    while not fixture.done.is_set():
        obs_start = now_ns()
        try:
            observation = policy.observe(driver)
        except DriverError:
            # The window goes away when the fixture finishes. A capture can
            # also fail once in a while; only a run of failures is a fault.
            if fixture.done.is_set() or fixture.proc.poll() is not None:
                break
            stats["observe_errors"] += 1
            consecutive += 1
            if consecutive >= MAX_CONSECUTIVE_OBSERVE_ERRORS:
                if fixture.done.wait(1.0):
                    break
                raise
            continue
        consecutive = 0
        obs_end = now_ns()
        stats["polls_ns"].append(obs_end - obs_start)
        if observation.signature == last_signature:
            continue
        last_signature = observation.signature
        choice = decider.decide(observation)
        act_start = now_ns()
        stats["decisions_ns"].append(act_start - obs_end)
        if choice is None:
            continue
        result = driver.call(choice.tool, choice.arguments)
        act_end = now_ns()
        attempts.append(
            {
                "obs_start": obs_start,
                "obs_end": obs_end,
                "act_start": act_start,
                "act_end": act_end,
                "ok": tool_ok(result),
                "route": (result.get("structuredContent") or {}).get("route"),
            }
        )
    return attempts, stats


def run_wait_step(
    driver: Driver, fixture: Fixture, base: Dict[str, Any], action: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """One run_steps call per target: the driver waits for it and clicks.

    The driver's own lookup wait applies (3 s), so a call that finds no
    target comes back slowly. A call refused at once is a harness or driver
    fault, and a run of them stops the loop instead of spinning.
    """
    step = dict(action, role="button", name=TARGET_LABEL)
    attempts: List[Dict[str, Any]] = []
    refused = 0
    while not fixture.done.is_set():
        start = now_ns()
        result = driver.call("run_steps", dict(base, steps=[{"click": step}]))
        end = now_ns()
        ok = tool_ok(result) and bool((result.get("structuredContent") or {}).get("ok"))
        refused = 0 if ok or end - start > 100_000_000 else refused + 1
        if refused >= MAX_CONSECUTIVE_OBSERVE_ERRORS and not fixture.done.wait(1.0):
            raise DriverError("run_steps: " + tool_failure(result))
        attempts.append(
            {"obs_start": start, "obs_end": None, "act_start": start, "act_end": end, "ok": ok,
             "route": "run_steps"}
        )
    return attempts, {"polls_ns": [], "decisions_ns": [], "observe_errors": 0}


# ── Scoring (pure, tested offline) ─────────────────────────────────────────


def _ms(delta_ns: Optional[int]) -> Optional[float]:
    return None if delta_ns is None else round(delta_ns / 1e6, 2)


def pair_trials(
    events: List[Dict[str, Any]], attempts: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """One row per fixture trial, joined to the attempt that produced its hit.

    Reaction time comes only from fixture events. The attempt adds the split.
    An attempt with no `obs_end` is one where the driver did the watching
    itself (wait-step), so the caller-side stages do not exist.
    """
    trials: Dict[int, Dict[str, Any]] = {}
    for event in events:
        kind, index = event.get("event"), event.get("trial")
        if kind == "shown":
            trials[index] = {
                "trial": index, "cell": event["cell"], "shown_ns": event["t_ns"],
                "outcome": "open", "false_clicks": 0,
            }
        elif kind == "click" and event.get("hit") and index in trials:
            trials[index].update(outcome="hit", end_ns=event["t_ns"])
        elif kind == "click" and not event.get("hit") and index in trials:
            trials[index]["false_clicks"] += 1
        elif kind == "timeout" and index in trials:
            trials[index].update(outcome="timeout", end_ns=event["t_ns"])

    rows = []
    for index in sorted(trials):
        row = trials[index]
        shown, end = row.pop("shown_ns"), row.pop("end_ns", None)
        row["reaction_ms"] = _ms(end - shown) if row["outcome"] == "hit" else None
        for stage in ("perceive_ms", "decide_ms", "act_to_hit_ms", "return_tail_ms"):
            row[stage] = None
        if row["outcome"] == "hit":
            # The attempt in flight when the hit landed: started at or before
            # the hit and still open after the target appeared.
            owners = [a for a in attempts if a["act_start"] <= end and a["act_end"] >= shown]
            if owners:
                owner = max(owners, key=lambda a: a["act_start"])
                row["return_tail_ms"] = _ms(owner["act_end"] - end)
                row["route"] = owner.get("route")
                if owner.get("obs_end") is not None:
                    row["perceive_ms"] = _ms(owner["obs_end"] - shown)
                    row["decide_ms"] = _ms(owner["act_start"] - owner["obs_end"])
                    row["act_to_hit_ms"] = _ms(end - owner["act_start"])
        rows.append(row)
    return rows


def percentile(values: List[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 1)


def summarize(
    trials: List[Dict[str, Any]], events: List[Dict[str, Any]], stats: Dict[str, Any], warmup: int
) -> Dict[str, Any]:
    measured = [t for t in trials if t["trial"] >= warmup and t["outcome"] != "open"]
    hits = [t for t in measured if t["outcome"] == "hit"]
    reactions = [t["reaction_ms"] for t in hits]

    def median_of(stage: str) -> Optional[float]:
        return percentile([t[stage] for t in hits if t[stage] is not None], 0.5)

    # Clicks that hit no live target, from the fixture's own log. A click that
    # arrives between trials carries trial -1 and is always counted.
    false_clicks = sum(
        1 for e in events
        if e.get("event") == "click" and not e.get("hit")
        and (e.get("trial") == -1 or e.get("trial", -1) >= warmup)
    )
    shown = {e["trial"]: e["t_ns"] for e in events if e.get("event") == "shown"}
    hit_times = [e["t_ns"] for e in events
                 if e.get("event") == "click" and e.get("hit") and e["trial"] >= warmup]
    span_ns = (max(hit_times) - shown[min(t["trial"] for t in hits)]) if hits else 0
    return {
        "trials": len(measured),
        "hits": len(hits),
        "timeouts": len(measured) - len(hits),
        "false_clicks": false_clicks,
        "reaction_ms": {
            "p50": percentile(reactions, 0.5), "p90": percentile(reactions, 0.9),
            "min": min(reactions) if reactions else None,
            "max": max(reactions) if reactions else None,
        },
        "stage_p50_ms": {
            "perceive": median_of("perceive_ms"), "decide": median_of("decide_ms"),
            "act_to_hit": median_of("act_to_hit_ms"), "return_tail": median_of("return_tail_ms"),
        },
        "poll_p50_ms": percentile([p / 1e6 for p in stats["polls_ns"]], 0.5),
        "decisions": len(stats["decisions_ns"]),
        "decision_p50_ms": percentile([d / 1e6 for d in stats["decisions_ns"]], 0.5),
        "observe_errors": stats["observe_errors"],
        "hits_per_second": round(len(hits) / (span_ns / 1e9), 2) if span_ns > 0 else None,
    }


# ── One run ────────────────────────────────────────────────────────────────


def configure_cursor(driver: Driver, session: str, mode: str) -> None:
    """`hidden` is what Driver's own experimental realtime mode applies."""
    calls: List[Tuple[str, Dict[str, Any]]] = []
    if mode == "hidden":
        calls = [
            ("set_agent_cursor_enabled", {"session": session, "enabled": False}),
            ("set_agent_cursor_motion", {"session": session, "glide_duration_ms": 1}),
        ]
    elif mode == "fast":
        calls = [(
            "set_agent_cursor_motion",
            {"session": session, "glide_duration_ms": 1, "dwell_after_click_ms": 0},
        )]
    for tool, arguments in calls:
        result = driver.call(tool, arguments)
        if not tool_ok(result):
            raise DriverError(f"{tool}: {tool_failure(result)}")


def make_decider(options: argparse.Namespace) -> Any:
    if options.policy == "agent":
        # The whole agent in agent.py: its prompt, its model, its actions.
        import agent

        model, closers = agent.open_model(
            options.decide_url, options.decide_model, options.decide_key_env,
            options.decide_extra, options.decide_max_tokens or 200, options.decide_stub,
            options.decide_api,
        )
        return agent.HarnessDecider(model, closers)
    if options.decide_stub:
        raise SystemExit("--decide-stub answers the agent's prompt, so it needs --policy agent")
    if not options.decide_url:
        return ReflexDecider(options.decide_ms)
    if options.policy != "tree":
        raise SystemExit("--decide-url chooses among labelled controls, so it needs --policy tree")
    if not options.decide_model:
        raise SystemExit("--decide-url needs --decide-model")
    return ModelDecider(
        options.decide_url, options.decide_model, options.decide_key_env,
        json.loads(options.decide_extra), options.decide_max_tokens or 8,
        api=options.decide_api,
    )


def _timed_out(*_: Any) -> None:
    raise TimeoutError("run timed out")


def run_once(options: argparse.Namespace) -> Dict[str, Any]:
    decider = make_decider(options)
    fixture_command = [
        options.fixture or build_fixture(),
        "--trials", str(options.trials + options.warmup),
        "--gap-ms", str(options.gap_ms[0]), str(options.gap_ms[1]),
        "--timeout-ms", str(options.timeout_ms),
        "--seed", str(options.seed),
    ]
    session = f"reaction-{os.getpid()}-{now_ns() % 100000}"
    fixture = Fixture(fixture_command)
    driver = None
    # A stuck driver call must not leave the fixture window on screen.
    budget = (options.trials + options.warmup) * (options.gap_ms[1] + options.timeout_ms) / 1000
    signal.signal(signal.SIGALRM, _timed_out)
    signal.alarm(int(budget) + 30)
    try:
        driver = Driver([options.driver] + options.driver_args.split())
        base = {
            "pid": fixture.ready["pid"], "window_id": fixture.ready["window_id"],
            "session": session,
        }
        action: Dict[str, Any] = {}
        if options.post_action_wait != "default":
            action["post_action_wait"] = options.post_action_wait
        configure_cursor(driver, session, options.cursor)

        if options.policy == "wait-step":
            fixture.start()
            attempts, stats = run_wait_step(driver, fixture, base, action)
        else:
            if options.policy == "agent":
                policy = decider.policy(driver, base, options.post_action_wait)
            else:
                policy = POLLING[options.policy](base, action, options)
            policy.observe(driver)  # warm the capture plan and the tree walk
            fixture.start()
            attempts, stats = run_polling(policy, decider, driver, fixture)
        events = fixture.snapshot()
        try:
            driver.call("end_session", {"session": session})
        except DriverError:
            pass
    finally:
        signal.alarm(0)
        fixture.close()
        if driver is not None:
            driver.close()
        if hasattr(decider, "close"):
            decider.close()

    trials = pair_trials(events, attempts)
    summary = summarize(trials, events, stats, options.warmup)
    summary["invalid_decisions"] = getattr(decider, "invalid", 0)
    summary["stopped_decisions"] = getattr(decider, "stopped", 0)
    return {
        "config": {
            "policy": options.policy, "decide_ms": options.decide_ms,
            "decide_model": "stub" if options.decide_stub else (
                options.decide_model if options.decide_url else None
            ),
            "decide_api": options.decide_api,
            "post_action_wait": options.post_action_wait, "cursor": options.cursor,
            "gap_ms": options.gap_ms, "trials": options.trials, "warmup": options.warmup,
            "seed": options.seed, "max_image_dimension": options.max_image_dimension,
            "image_format": options.image_format,
        },
        "summary": summary,
        "trials": trials,
        "failed_actions": sum(1 for a in attempts if not a["ok"]),
    }


# ── Reporting ──────────────────────────────────────────────────────────────

# The standard comparison: the driver's defaults, then each wait removed.
SUITE = [
    ("tree, driver defaults", {"policy": "tree"}),
    ("tree, no post-action wait", {"policy": "tree", "post_action_wait": "none"}),
    ("tree, no wait, cursor hidden",
     {"policy": "tree", "post_action_wait": "none", "cursor": "hidden"}),
    ("pixels, no wait, cursor hidden",
     {"policy": "pixels", "post_action_wait": "none", "cursor": "hidden"}),
    ("wait-step, no wait, cursor hidden",
     {"policy": "wait-step", "post_action_wait": "none", "cursor": "hidden"}),
    ("tree + 200 ms decide, no wait, hidden",
     {"policy": "tree", "post_action_wait": "none", "cursor": "hidden", "decide_ms": 200.0}),
    # No gap between targets: hits/s is the loop's sustained click rate.
    ("tree, back to back, no wait, hidden",
     {"policy": "tree", "post_action_wait": "none", "cursor": "hidden", "gap_ms": [0, 0]}),
    ("pixels, back to back, no wait, hidden",
     {"policy": "pixels", "post_action_wait": "none", "cursor": "hidden", "gap_ms": [0, 0]}),
]


def environment(driver: str) -> Dict[str, Any]:
    def run(command: List[str]) -> str:
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=10)
            return done.stdout.strip()
        except Exception:
            return ""

    return {
        "driver_version": (run([driver, "--version"]).splitlines() or [""])[0],
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "machine": run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine(),
    }


def cell(value: Optional[float], width: int = 7) -> str:
    return f"{'–':>{width}}" if value is None else f"{value:>{width}.0f}"


def print_table(rows: List[Tuple[str, Dict[str, Any]]]) -> None:
    wide = max([40] + [len(label) for label, _ in rows])
    header = (
        f"{'configuration':<{wide}} {'hits':>7} {'false':>5} {'p50':>7} {'p90':>7} {'max':>7}"
        f" {'perceive':>8} {'decide':>7} {'act→hit':>7} {'tail':>7} {'poll':>6} {'hits/s':>6}"
    )
    print(header)
    print("-" * len(header))
    for label, result in rows:
        s, stage = result["summary"], result["summary"]["stage_p50_ms"]
        rate = s["hits_per_second"]
        print(
            f"{label:<{wide}} {str(s['hits']) + '/' + str(s['trials']):>7} {s['false_clicks']:>5}"
            f" {cell(s['reaction_ms']['p50'])} {cell(s['reaction_ms']['p90'])}"
            f" {cell(s['reaction_ms']['max'])} {cell(stage['perceive'], 8)}"
            f" {cell(stage['decide'])} {cell(stage['act_to_hit'])} {cell(stage['return_tail'])}"
            f" {cell(s['poll_p50_ms'], 6)} {'–' if rate is None else format(rate, '.2f'):>6}"
        )
        notes = [f"{s[key]} {text}" for key, text in (
            ("observe_errors", "failed observations"),
            ("invalid_decisions", "unparseable decisions"),
            ("stopped_decisions", "times the model declared the task over"),
        ) if s.get(key)]
        if result["failed_actions"]:
            notes.append(f"{result['failed_actions']} refused actions")
        if notes:
            print(f"{'':<{wide}} note: {', '.join(notes)}")
    print("\nAll times in ms. p50/p90/max: screen change to click landing, on the fixture's clock.")
    print("perceive: change until the observation showing it returned. act→hit: action call")
    print("start until the click landed. tail: wait after the landing until the call returned.")


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--policy", choices=POLICIES, default="tree")
    parser.add_argument("--suite", action="store_true",
                        help="run the standard comparison instead of one configuration")
    parser.add_argument("--post-action-wait", choices=["default", "none"], default="default")
    parser.add_argument("--cursor", choices=["default", "fast", "hidden"], default="default",
                        help="agent cursor overlay for this run's session")
    decide = parser.add_argument_group("deciding")
    decide.add_argument("--decide-ms", type=float, default=0.0,
                        help="simulated decision latency, paid on every view change")
    decide.add_argument("--decide-url",
                        help="OpenAI-compatible base URL (…/v1) that picks the control instead")
    decide.add_argument("--decide-model", help="model name for --decide-url")
    decide.add_argument("--decide-api", choices=APIS, default="chat",
                        help="chat: /chat/completions (default); responses: /responses; "
                             "systemone: a decisions endpoint, /systemone")
    decide.add_argument("--decide-key-env", help="environment variable holding the API key")
    decide.add_argument("--decide-extra", default="{}",
                        help="JSON merged into the request body, e.g. to turn thinking off")
    decide.add_argument("--decide-max-tokens", type=int,
                        help="reply length limit; default 8 for a number, 200 for the agent")
    decide.add_argument("--decide-stub", action="store_true",
                        help="with --policy agent: the bundled stand-in instead of a model")
    parser.add_argument("--trials", type=int, default=20, help="measured trials")
    parser.add_argument("--warmup", type=int, default=3, help="leading trials left out")
    parser.add_argument("--gap-ms", type=int, nargs=2, default=[300, 700], metavar=("MIN", "MAX"),
                        help="delay from one hit to the next target; 0 0 measures sustained rate")
    parser.add_argument("--timeout-ms", type=int, default=3000, help="fixture gives up on a target")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-image-dimension", type=int, default=512)
    parser.add_argument("--image-format", choices=["png", "jpeg"], default="png")
    parser.add_argument("--driver", default="cua-driver", help="driver executable to measure")
    parser.add_argument("--driver-args", default="mcp")
    parser.add_argument("--fixture", help="fixture executable; default builds the bundled one")
    parser.add_argument("--label", default="", help="name for this run in the saved result")
    parser.add_argument("--out", type=Path, help="write the full result as JSON to this file")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    options = parse(argv)
    rows: List[Tuple[str, Dict[str, Any]]] = []
    if options.suite:
        for label, overrides in SUITE:
            run = argparse.Namespace(**dict(vars(options), **overrides))
            print(f"running: {label}", file=sys.stderr)
            rows.append((label, run_once(run)))
    else:
        decide = (", stub model" if options.decide_stub
                  else f", {options.decide_model}" if options.decide_url
                  else f", decide {options.decide_ms:g} ms" if options.decide_ms else "")
        label = options.label or (
            f"{options.policy}{decide}, wait {options.post_action_wait}, cursor {options.cursor}")
        rows.append((label, run_once(options)))
    print_table(rows)
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(json.dumps(
            {"environment": environment(options.driver),
             "runs": [dict(result, label=label) for label, result in rows]}, indent=2) + "\n")
        print(f"\nwrote {options.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
