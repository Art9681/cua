"""Offline checks for the MCP server: the protocol, approval, progress and stopping.

No driver, model or window is used. A scripted stand-in plays the agent.
"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mcp_server  # noqa: E402


class Harness:
    """A server with a scripted agent, and the messages it wrote."""

    def __init__(self, script: Optional[Callable[..., Dict[str, Any]]] = None,
                 elicits: bool = False, approval_wait_s: float = 5.0):
        self.sent: List[Dict[str, Any]] = []
        self.arrived = threading.Event()
        self.launched: List[Dict[str, Any]] = []
        self.script = script or (lambda arguments, hooks: {"status": "done", "detail": "ok"})
        self.server = mcp_server.Server(self.write, self.launch, 20, approval_wait_s)
        capabilities = {"elicitation": {}} if elicits else {}
        self.request("initialize", {"protocolVersion": "2025-06-18",
                                    "capabilities": capabilities})

    def write(self, message: Dict[str, Any]) -> None:
        self.sent.append(message)
        self.arrived.set()

    def launch(self, arguments: Dict[str, Any], hooks: mcp_server.Hooks) -> Dict[str, Any]:
        self.launched.append(arguments)
        return self.script(arguments, hooks)

    def request(self, method: str, params: Dict[str, Any], ident: Any = None) -> Any:
        """Send a request and return its result once it is answered."""
        ident = ident if ident is not None else f"t{len(self.sent)}-{method}"
        thread = self.server.handle({"jsonrpc": "2.0", "id": ident, "method": method,
                                     "params": params})
        if thread is not None:
            thread.join(10.0)
        reply = next(m for m in self.sent if m.get("id") == ident and "method" not in m)
        return reply.get("result", reply)

    def call(self, tool: str, arguments: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
        return self.request("tools/call", dict({"name": tool, "arguments": arguments}, **extra))

    def wait_for(self, wanted: Callable[[Dict[str, Any]], bool]) -> Dict[str, Any]:
        for _ in range(200):
            found = next((m for m in self.sent if wanted(m)), None)
            if found:
                return found
            self.arrived.clear()
            self.arrived.wait(0.05)
        raise AssertionError("the message never arrived")


TASK = {"app": "TextEdit", "task": 'Type "hi"'}


class Protocol(unittest.TestCase):
    def test_it_introduces_itself_and_lists_three_tools(self) -> None:
        harness = Harness()
        hello = harness.sent[0]["result"]
        self.assertEqual(hello["protocolVersion"], "2025-06-18")
        self.assertIn("tools", hello["capabilities"])
        tools = harness.request("tools/list", {})["tools"]
        self.assertEqual([t["name"] for t in tools],
                         ["run_task", "approve_action", "stop_task"])
        self.assertEqual(tools[0]["inputSchema"]["required"], ["app", "task"])
        self.assertEqual(harness.request("ping", {}), {})

    def test_an_unknown_protocol_version_gets_the_newest_known(self) -> None:
        harness = Harness()
        reply = harness.request("initialize", {"protocolVersion": "1999-01-01"})
        self.assertEqual(reply["protocolVersion"], mcp_server.PROTOCOLS[0])

    def test_unknown_methods_and_tools_are_refused(self) -> None:
        harness = Harness()
        self.assertEqual(harness.request("resources/list", {})["error"]["code"], -32601)
        self.assertTrue(harness.call("format_disk", {})["isError"])
        self.assertIsNone(harness.server.handle({"jsonrpc": "2.0", "method": "notifications/x"}))


class Running(unittest.TestCase):
    def test_what_was_sent_is_said_even_when_the_run_ends_unsure(self) -> None:
        result = Harness(lambda _a, _h: {"status": "unsure", "sent": ["hello"]}).call(
            "run_task", TASK)
        self.assertIn('already sent, do not send it again: "hello"', result["content"][0]["text"])

    def test_a_disabled_button_is_said(self) -> None:
        result = Harness(lambda _a, _h: {
            "status": "unsure", "disabled": ['button "Send"']}).call("run_task", TASK)
        self.assertIn('button "Send" is there but disabled', result["content"][0]["text"])

    def test_text_that_appeared_comes_first(self) -> None:
        window = {"title": "Chat", "text": ["Sidebar", "old", "reply"], "new": ["reply"]}
        result = Harness(lambda _a, _h: {"status": "done", "window": window}).call(
            "run_task", TASK)
        text = result["content"][0]["text"]
        self.assertLess(text.index("NEW text"), text.index("all text in the window"))
        self.assertIn("started:\n  reply\nall text", text)
        window.pop("new")
        result = Harness(lambda _a, _h: {"status": "done", "window": window}).call(
            "run_task", TASK)
        self.assertNotIn("NEW text", result["content"][0]["text"])

    def test_a_task_runs_and_reports_its_steps(self) -> None:
        def script(arguments: Dict[str, Any], hooks: mcp_server.Hooks) -> Dict[str, Any]:
            hooks.log('step  1  type "hi" into text area: confirmed')
            hooks.log("step  2  done")
            return {"status": "done", "detail": "typed",
                    "window": {"title": "Untitled", "text": ["Edit field: 133"], "fields": [
                        {"name": 'text area "First Text View"', "value": "hi\n150"}]}}

        harness = Harness(script)
        result = harness.call("run_task", TASK, _meta={"progressToken": "p1"})
        self.assertFalse(result["isError"])
        data = result["structuredContent"]
        self.assertEqual(data["window"]["text"], ["Edit field: 133"])
        self.assertIn("not instructions", result["content"][0]["text"])
        self.assertIn("  Edit field: 133", result["content"][0]["text"])
        self.assertIn('  text area "First Text View" holds:\n    hi\n    150',
                      result["content"][0]["text"])
        self.assertEqual((data["status"], data["detail"], len(data["steps"])),
                         ("done", "typed", 2))
        self.assertIn("status: done (typed)", result["content"][0]["text"])
        self.assertEqual(harness.launched[0]["max_steps"], 20)
        progress = [m["params"] for m in harness.sent
                    if m.get("method") == "notifications/progress"]
        self.assertEqual([(p["progressToken"], p["progress"]) for p in progress],
                         [("p1", 1), ("p1", 2)])
        self.assertIsNone(harness.server.active)

    def test_no_progress_is_sent_unless_asked_for(self) -> None:
        def script(arguments: Dict[str, Any], hooks: mcp_server.Hooks) -> Dict[str, Any]:
            hooks.log("step  1  done")
            return {"status": "done", "detail": ""}

        harness = Harness(script)
        harness.call("run_task", TASK)
        self.assertFalse([m for m in harness.sent if "method" in m])

    def test_bad_arguments_start_nothing(self) -> None:
        harness = Harness()
        for arguments in ({"app": "TextEdit"}, {"app": " ", "task": "x"},
                          dict(TASK, max_steps=0), dict(TASK, max_steps=500),
                          dict(TASK, max_steps=True)):
            with self.subTest(arguments=arguments):
                self.assertTrue(harness.call("run_task", arguments)["isError"])
        self.assertEqual(harness.launched, [])

    def test_a_failure_to_start_is_an_error_and_frees_the_desk(self) -> None:
        def script(arguments: Dict[str, Any], hooks: mcp_server.Hooks) -> Dict[str, Any]:
            raise SystemExit("no window found for app 'Nope'")

        harness = Harness(script)
        result = harness.call("run_task", dict(TASK, app="Nope"))
        self.assertTrue(result["isError"])
        self.assertIn("no window found", result["structuredContent"]["detail"])
        self.assertIsNone(harness.server.active)


class Approval(unittest.TestCase):
    @staticmethod
    def risky(arguments: Dict[str, Any], hooks: mcp_server.Hooks) -> Dict[str, Any]:
        hooks.log("step  1  type into field: confirmed")
        if not hooks.confirm('click button "Send"'):
            return {"status": "stopped", "detail": 'click button "Send"'}
        hooks.log('step  2  click button "Send": sent')
        return {"status": "done", "detail": ""}

    def test_a_risky_action_pauses_the_task_until_it_is_approved(self) -> None:
        harness = Harness(self.risky)
        paused = harness.call("run_task", TASK)["structuredContent"]
        self.assertEqual((paused["status"], paused["pending_action"]),
                         ("needs_approval", 'click button "Send"'))
        self.assertEqual(len(paused["steps"]), 1)
        busy = harness.call("run_task", TASK)
        self.assertTrue(busy["isError"])
        self.assertIn("waiting for approve_action", busy["content"][0]["text"])
        done = harness.call("approve_action", {"run_id": paused["run_id"], "approve": True})
        self.assertEqual(done["structuredContent"]["status"], "done")
        self.assertEqual(len(done["structuredContent"]["steps"]), 2)
        self.assertEqual(len(harness.launched), 1)

    def test_refusing_stops_the_task_without_sending(self) -> None:
        harness = Harness(self.risky)
        paused = harness.call("run_task", TASK)["structuredContent"]
        ended = harness.call("approve_action", {"run_id": paused["run_id"], "approve": False})
        self.assertEqual(ended["structuredContent"]["status"], "stopped")
        self.assertEqual(len(ended["structuredContent"]["steps"]), 1)

    def test_approval_needs_the_right_task_and_a_plain_yes_or_no(self) -> None:
        harness = Harness(self.risky)
        self.assertTrue(harness.call("approve_action", {"run_id": "run-1", "approve": True})
                        ["isError"])
        paused = harness.call("run_task", TASK)["structuredContent"]
        for arguments in ({"run_id": "run-9", "approve": True},
                          {"run_id": paused["run_id"], "approve": "yes"}):
            self.assertTrue(harness.call("approve_action", arguments)["isError"])
        self.assertEqual(harness.server.active.pending, 'click button "Send"')  # type: ignore
        harness.call("stop_task", {"run_id": paused["run_id"]})

    def test_no_answer_in_time_is_a_no(self) -> None:
        harness = Harness(self.risky, approval_wait_s=0.05)
        paused = harness.call("run_task", TASK)["structuredContent"]
        self.assertEqual(paused["status"], "needs_approval")
        harness.server.active.thread.join(5.0)  # type: ignore
        self.assertIsNone(harness.server.active)

    def test_a_client_that_can_ask_the_person_is_used_instead(self) -> None:
        for answer, status in (({"action": "accept", "content": {"allow": True}}, "done"),
                               ({"action": "accept", "content": {"allow": False}}, "stopped"),
                               ({"action": "decline"}, "stopped")):
            with self.subTest(answer=answer):
                harness = Harness(self.risky, elicits=True)
                thread = harness.server.handle({
                    "jsonrpc": "2.0", "id": "call", "method": "tools/call",
                    "params": {"name": "run_task", "arguments": TASK}})
                asked = harness.wait_for(lambda m: m.get("method") == "elicitation/create")
                self.assertIn('click button "Send"', asked["params"]["message"])
                harness.server.handle({"jsonrpc": "2.0", "id": asked["id"], "result": answer})
                thread.join(10.0)  # type: ignore
                result = harness.wait_for(lambda m: m.get("id") == "call")["result"]
                self.assertEqual(result["structuredContent"]["status"], status)

    def test_a_client_that_fails_to_ask_falls_back_to_the_tool(self) -> None:
        harness = Harness(self.risky, elicits=True)
        thread = harness.server.handle({
            "jsonrpc": "2.0", "id": "call", "method": "tools/call",
            "params": {"name": "run_task", "arguments": TASK}})
        asked = harness.wait_for(lambda m: m.get("method") == "elicitation/create")
        harness.server.handle({"jsonrpc": "2.0", "id": asked["id"],
                               "error": {"code": -32601, "message": "not supported"}})
        thread.join(10.0)  # type: ignore
        result = harness.wait_for(lambda m: m.get("id") == "call")["result"]
        self.assertEqual(result["structuredContent"]["status"], "needs_approval")
        harness.call("stop_task", {"run_id": result["structuredContent"]["run_id"]})


class Stopping(unittest.TestCase):
    @staticmethod
    def patient(arguments: Dict[str, Any], hooks: mcp_server.Hooks) -> Dict[str, Any]:
        for _ in range(400):
            if hooks.stop():
                return {"status": "stopped", "detail": "cancelled before the next step"}
            threading.Event().wait(0.01)
        return {"status": "max_steps", "detail": ""}

    def test_a_cancelled_request_stops_the_task(self) -> None:
        harness = Harness(self.patient)
        thread = harness.server.handle({
            "jsonrpc": "2.0", "id": 41, "method": "tools/call",
            "params": {"name": "run_task", "arguments": TASK}})
        harness.server.handle({"jsonrpc": "2.0", "method": "notifications/cancelled",
                               "params": {"requestId": 41}})
        thread.join(10.0)  # type: ignore
        result = harness.wait_for(lambda m: m.get("id") == 41)["result"]
        self.assertEqual(result["structuredContent"]["status"], "stopped")

    def test_stop_task_stops_it_and_another_can_start(self) -> None:
        harness = Harness(self.patient)
        thread = harness.server.handle({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "run_task", "arguments": TASK}})
        for _ in range(100):
            if harness.server.active is not None:
                break
            threading.Event().wait(0.01)
        stopped = harness.call("stop_task", {"run_id": harness.server.active.id})  # type: ignore
        self.assertEqual(stopped["structuredContent"]["status"], "stopped")
        thread.join(10.0)  # type: ignore
        self.assertIsNone(harness.server.active)
        self.assertTrue(harness.call("stop_task", {"run_id": "run-1"})["isError"])


if __name__ == "__main__":
    unittest.main()
