#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

"""A stand-in for a chat model, so the agent runs with no model at all.

It is not a model. It serves the OpenAI-compatible `/chat/completions` and
`/responses` routes and the System One decisions route `/systemone` on this
machine, and answers the agent's prompt by rule, for the two task shapes
the bundled fixtures use:

  Click the "GO" button whenever one appears. …        (repeat: click or wait)
  Type "x" into the Name field, …, then click Submit.   (steps, in order)

Use it to check the loop, the prompt and the driver calls end to end. What it
says about speed is the loop's cost with a decision that takes no time.

    python3 stub_model.py --port 8765      # then --model-url http://127.0.0.1:8765/v1
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

CONTROL = re.compile(r'^\[(\d+)\] ([a-z ]+?) "(.*?)"', re.M)
STEP = re.compile(r'type "([^"]*)" into the "?(\w+)"? field|click (?:the )?"?(\w+)"?', re.I)


def _find(controls: List[Tuple[int, str, str]], label: str, field: bool,
          exact: bool = False) -> Optional[int]:
    for number, role, name in controls:
        same = name == label if exact else name.lower() == label.lower()
        if same and ("field" in role or "text" in role) == field:
            return number
    return None


def stub_reply(prompt: str) -> str:
    """The stub's one-action JSON reply to the agent's user prompt."""
    task = (re.search(r"^Task: (.*)$", prompt, re.M) or [None, ""])[1]
    screen, _, steps = prompt.partition("\nSteps so far:\n")
    controls = [(int(n), role, name) for n, role, name in CONTROL.findall(screen)]

    if "whenever" in task.lower():
        label = (re.search(r'"([^"]+)"', task) or [None, ""])[1]
        number = _find(controls, label, field=False, exact=True)
        return json.dumps({"action": "click", "id": number} if number else {"action": "wait"})

    # Steps in order. The next one is the count of steps that went through.
    finished = [
        line for line in steps.splitlines()
        if re.match(r"\d+\. ", line) and "refused" not in line
        and not re.match(r"\d+\. (waited|your reply)", line)
    ]
    plan = list(STEP.finditer(task))
    if len(finished) >= len(plan):
        return json.dumps({"action": "done", "answer": ""})
    text, field, button = plan[len(finished)].groups()
    number = _find(controls, field or button, field=bool(field))
    if number is None:
        return json.dumps({"action": "wait"})
    if field:
        return json.dumps({"action": "type", "id": number, "text": text})
    return json.dumps({"action": "click", "id": number})


def stub_decision(body: Dict[str, Any]) -> Dict[str, Any]:
    """A System One reply: the option that matches the stub's rule-made action."""
    question = (body.get("questions") or {}).get("action") or {}
    criteria: Dict[str, str] = question.get("criteria") or {}
    task_line = str(question.get("instructions") or "").split("\n")[0]
    state = str(body.get("state") or "").replace("Steps already taken:", "Steps so far:")
    action = json.loads(stub_reply(f"{task_line}\n\n{state}"))
    kind = action["action"]
    picked = kind
    if kind == "click":
        picked = f"click_{action['id']}"
    elif kind == "type":
        picked = next(
            (option for option, meaning in criteria.items()
             if option.startswith(f"type_{action['id']}_") and f'"{action["text"]}"' in meaning),
            "wait",
        )
    scores = {option: (1.0 if option == picked else 0.0) for option in criteria}
    return {"model": body.get("model"), "answers": {"action": {
        "type": "choice", "choice": picked, "confidence": 1.0, "probabilities": scores}}}


def _prompt_text(body: Dict[str, Any]) -> str:
    turns = body.get("messages") or body.get("input") or [{}]
    content = turns[-1].get("content") or ""
    if isinstance(content, list):  # text and image parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep the connection open between requests

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.server.requests.append(body)  # type: ignore[attr-defined]
        self.server.paths.append(self.path)  # type: ignore[attr-defined]
        reply: Dict[str, Any] = {}
        text = "" if self.path.endswith("/systemone") else stub_reply(_prompt_text(body))
        if self.path.endswith("/systemone"):
            reply = stub_decision(body)
        elif self.path.endswith("/chat/completions"):
            reply = {"choices": [{"message": {"role": "assistant", "content": text}}]}
        elif self.path.endswith("/responses"):
            # A reasoning item first, as a reasoning model sends one.
            reply = {"status": "completed", "output": [
                {"type": "reasoning", "summary": []},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": text}]},
            ]}
        data = json.dumps(reply).encode()
        self.send_response(200 if reply else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_: Any) -> None:
        pass


class StubModel:
    """The stub served on a loopback port. `url` is its base URL."""

    def __init__(self, port: int = 0):
        self.server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self.server.daemon_threads = True
        self.server.requests = []  # type: ignore[attr-defined]
        self.server.paths = []  # type: ignore[attr-defined]
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def requests(self) -> List[Dict[str, Any]]:
        return self.server.requests  # type: ignore[attr-defined]

    @property
    def paths(self) -> List[str]:
        return self.server.paths  # type: ignore[attr-defined]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    stub = StubModel(options.port)
    print(f"stub model at {stub.url} (Ctrl-C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        stub.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
