# SPDX-License-Identifier: MIT

"""Offline checks for the agent: no driver, no fixture, no model.

A fake driver plays a two-field form; the model is the bundled stub over
loopback HTTP, or a scripted object where a reply has to be wrong.
"""
from __future__ import annotations

import json
import sys
import unittest
from unittest import mock
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent  # noqa: E402
import guard  # noqa: E402
import reaction  # noqa: E402
from stub_model import StubModel, stub_reply  # noqa: E402

TARGET = {"pid": 7, "window_id": 9}


class FakeForm:
    """Stands in for the driver: a Name field, a City field and Submit."""

    def __init__(self) -> None:
        self.values = {"Name": "", "City": ""}
        self.submitted: Dict[str, str] = {}
        self.calls: List[Any] = []
        self.snapshot = 0
        self.refuse_next = False
        self.windows: List[Any] = [(9, "Form")]
        self.read_windows: List[Any] = []

    def sent(self) -> set:
        """The tools called that send input, as opposed to reading."""
        return {tool for tool, _ in self.calls} - {"get_window_state", "list_windows"}

    def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append((tool, dict(arguments)))
        if tool == "list_windows":
            return {"structuredContent": {"windows": [
                {"window_id": window_id, "layer": 0, "title": title, "pid": 7,
                 "z_index": len(self.windows) - index,  # the first is the frontmost
                 "bounds": {"width": 300, "height": 200}}
                for index, (window_id, title) in enumerate(self.windows)]}}
        if tool == "get_window_state":
            self.read_windows.append(arguments.get("window_id"))
            self.snapshot += 1
            fields = [
                {"role": "AXTextField", "label": name, "value": value or None, "enabled": True}
                for name, value in self.values.items()
            ]
            button = {"role": "AXButton", "label": "Submit", "enabled": not self.submitted}
            elements = [{"role": "AXWindow", "label": "Form"}] + fields + [button]
            for index, element in enumerate(elements):
                element["element_token"] = f"s{self.snapshot}:{index}"
            texts = [{"role": "AXStaticText", "value": "Submitted"}] if self.submitted else []
            return {"structuredContent": {
                "window_title": "Form", "elements": elements, "observations": texts}}
        if self.refuse_next:
            self.refuse_next = False
            return {"isError": True, "structuredContent": {"code": "target_stale"}}
        snapshot, _, index = arguments["element_token"].partition(":")
        assert snapshot == f"s{self.snapshot}", "acted on a token from an old read"
        name = ["", "Name", "City", "Submit"][int(index)]
        if tool == "type_text":
            self.values[name] += arguments["text"]
        elif tool == "click" and name == "Submit":
            self.submitted = {k.lower(): v for k, v in self.values.items()}
        return {"structuredContent": {"effect": "confirmed"}}


class Electron(FakeForm):
    """A form that takes typing and keys only with the app in front."""

    selects, selected = True, False

    def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool in ("type_text", "press_key"):
            if arguments.get("delivery_mode") != "foreground":
                self.calls.append((tool, dict(arguments)))
                return {"isError": True, "structuredContent": {
                    "code": "background_unavailable", "reason": "its ancestry is web content"}}
            if tool == "press_key":
                self.selected = self.selects
            elif self.selected:
                self.values["Name"], self.selected = "", False
        return super().call(tool, arguments)


class Scripted:
    """A model that gives the same replies in order, then repeats the last."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: List[Any] = []

    def complete(self, messages: List[Dict[str, Any]]) -> str:
        self.prompts.append(messages)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def screen_of(form: FakeForm) -> agent.Screen:
    return agent.read_screen(form.call("get_window_state", {}))


class Reading(unittest.TestCase):
    def test_controls_are_numbered_without_the_window(self) -> None:
        form = FakeForm()
        form.values["Name"] = "Ada"
        screen = screen_of(form)
        self.assertEqual(
            screen.render(),
            'Window: Form\nControls:\n[1] text field "Name" value "Ada"\n'
            '[2] text field "City"\n[3] button "Submit"',
        )
        self.assertEqual(screen.elements[2].token, "s1:3")

    def test_a_changed_value_or_text_changes_the_signature(self) -> None:
        form = FakeForm()
        before = screen_of(form).signature
        self.assertEqual(before, screen_of(form).signature)
        form.values["City"] = "Oslo"
        self.assertNotEqual(before, screen_of(form).signature)

    def test_long_lists_are_cut_and_say_so(self) -> None:
        elements = [
            {"role": "AXButton", "label": f"b{n}", "element_token": f"s:{n}"} for n in range(5)
        ]
        screen = agent.read_screen({"structuredContent": {"elements": elements}}, max_elements=3)
        self.assertEqual(len(screen.elements), 3)
        self.assertIn("(2 more controls not listed)", screen.render())

    def test_a_screenshot_becomes_an_image_part(self) -> None:
        result = {"structuredContent": {"elements": []},
                  "content": [{"type": "image", "mimeType": "image/jpeg", "data": "QUJD"}]}
        user = agent.build_messages("t", agent.read_screen(result), [])[1]["content"]
        self.assertEqual(user[1]["image_url"]["url"], "data:image/jpeg;base64,QUJD")
        self.assertTrue(user[0]["text"].startswith("Task: t"))


class Parsing(unittest.TestCase):
    def setUp(self) -> None:
        self.screen = screen_of(FakeForm())

    def parse(self, reply: str) -> Dict[str, Any]:
        return agent.parse_action(reply, self.screen)

    def test_valid_actions(self) -> None:
        self.assertEqual(self.parse('{"action":"click","id":3}'), {"action": "click", "id": 3})
        self.assertEqual(
            self.parse('{"action":"type","id":"1","text":"hi"}'),
            {"action": "type", "id": 1, "text": "hi"},
        )
        self.assertEqual(
            self.parse('{"action":"key","key":"Return","modifiers":["cmd"]}'),
            {"action": "key", "key": "return", "modifiers": ["cmd"]},
        )
        self.assertEqual(
            self.parse('{"action":"scroll","direction":"down","id":2}'),
            {"action": "scroll", "id": 2, "direction": "down", "amount": 3},
        )
        self.assertEqual(self.parse('{"action":"wait"}'), {"action": "wait"})
        self.assertEqual(self.parse('{"action":"done"}'), {"action": "done", "answer": ""})

    def test_the_object_is_found_inside_thinking_and_fences(self) -> None:
        reply = '<think>maybe {"action":"click","id":1}</think>\n```json\n{"action":"wait"}\n```'
        self.assertEqual(self.parse(reply), {"action": "wait"})

    def test_anything_else_is_refused(self) -> None:
        for reply in (
            "I will click Submit",
            '{"action":"click","id":4}',
            '{"action":"click","id":0}',
            '{"action":"click","id":true}',
            '{"action":"click"}',
            '{"action":"type","id":1}',
            '{"action":"key","key":"cmd+q"}',
            '{"action":"key","key":"a","modifiers":["hyper"]}',
            '{"action":"scroll","direction":"sideways"}',
            '{"action":"scroll","direction":"up","amount":99}',
            '{"action":"launch_app","name":"Terminal"}',
            '{"tool":"click","element_token":"s1:3"}',
        ):
            with self.subTest(reply=reply), self.assertRaises(agent.ActionError):
                self.parse(reply)


class Acting(unittest.TestCase):
    def test_each_action_maps_to_one_driver_call(self) -> None:
        screen = screen_of(FakeForm())
        extra = {"session": "s", "post_action_wait": "none"}

        def call(reply: str) -> Any:
            return agent.tool_call(agent.parse_action(reply, screen), screen, TARGET, extra)

        self.assertEqual(
            call('{"action":"click","id":3}'), ("click", dict(extra, element_token="s1:3"))
        )
        self.assertEqual(
            call('{"action":"type","id":1,"text":"x"}'),
            ("type_text", dict(extra, element_token="s1:1", text="x")),
        )
        # With no control named, the key and the scroll go to the window.
        self.assertEqual(
            call('{"action":"key","key":"tab"}'), ("press_key", dict(extra, key="tab", **TARGET))
        )
        self.assertEqual(
            call('{"action":"scroll","direction":"up","amount":2}'),
            ("scroll", dict(extra, direction="up", amount=2, **TARGET)),
        )


class Stub(unittest.TestCase):
    def prompt(self, task: str, screen: agent.Screen, history: List[str]) -> str:
        return agent.build_messages(task, screen, history)[1]["content"]

    def test_steps_go_in_order_and_a_refused_one_is_repeated(self) -> None:
        screen = screen_of(FakeForm())
        history: List[str] = []
        self.assertEqual(
            json.loads(stub_reply(self.prompt(agent.FORM_TASK, screen, history))),
            {"action": "type", "id": 1, "text": "Ada Lovelace"},
        )
        history += ['type "Ada Lovelace" into text field "Name": refused: target_stale', "waited"]
        self.assertEqual(
            json.loads(stub_reply(self.prompt(agent.FORM_TASK, screen, history)))["id"], 1
        )
        history += ["a: confirmed", "b: confirmed"]
        self.assertEqual(
            json.loads(stub_reply(self.prompt(agent.FORM_TASK, screen, history))),
            {"action": "click", "id": 3},
        )
        history.append("c: sent")
        self.assertEqual(
            json.loads(stub_reply(self.prompt(agent.FORM_TASK, screen, history)))["action"], "done"
        )

    def test_whenever_clicks_the_named_button_or_waits(self) -> None:
        def reply(labels: List[str]) -> Dict[str, Any]:
            elements = [
                {"role": "AXButton", "label": label, "element_token": f"s:{n}"}
                for n, label in enumerate(labels)
            ]
            screen = agent.read_screen({"structuredContent": {"elements": elements}})
            return json.loads(stub_reply(self.prompt(agent.HARNESS_TASK, screen, ["x: sent"])))

        self.assertEqual(reply(["A1", "GO", "A3"]), {"action": "click", "id": 2})
        self.assertEqual(reply(["A1", "A2"]), {"action": "wait"})


class Loop(unittest.TestCase):
    def agent(self, form: FakeForm, model: Any, **options: Any) -> agent.Agent:
        options.setdefault("allow_risky", True)
        return agent.Agent(form, model, TARGET, agent.FORM_TASK, "s", **options)  # type: ignore

    def test_the_form_task_runs_to_done_over_http(self) -> None:
        stub = StubModel()
        self.addCleanup(stub.close)
        client = reaction.ChatClient(stub.url, "stub", None, {}, 200)
        self.addCleanup(client.close)
        form = FakeForm()
        outcome = self.agent(form, client).run()
        self.assertEqual(outcome["status"], "done")
        self.assertEqual(form.submitted, agent.FORM_EXPECTED)
        self.assertEqual([s["action"]["action"] for s in outcome["steps"]],
                         ["type", "type", "click", "done"])
        self.assertEqual(len(stub.requests), 4)
        self.assertEqual(stub.requests[0]["messages"][0]["content"], agent.SYSTEM_PROMPT)

    def test_a_return_that_never_arrived_is_pressed_once_more_in_front(self) -> None:
        class Note:
            def __init__(self, role: str, effect: str, page: bool, sends: bool):
                self.role, self.effect, self.page, self.sends = role, effect, page, sends
                self.text, self.presses, self.reads = "hello", [], 0  # type: ignore

            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                if tool == "press_key":
                    self.presses.append(arguments)  # type: ignore
                    if self.sends:
                        self.text = ""
                    return {"structuredContent": {"effect": self.effect}}
                if tool != "get_window_state":
                    return {"structuredContent": {}}
                self.reads += 1
                return {"structuredContent": {"elements": [
                    {"role": "AXWebArea" if self.page else "AXGroup", "element_index": 0},
                    {"role": self.role, "label": "Body", "value": self.text, "element_index": 1,
                     "parent_index": 0, "element_token": f"s{self.reads}:1"}]}}

        area = "AXTextArea"
        for name, role, effect, page, sends, front, presses in (
            ("lost", area, "unverifiable", False, False, True, 2),
            ("arrived", area, "confirmed", False, False, True, 1),
            ("a chat that sent it late", area, "unverifiable", False, True, True, 1),
            ("a web page", area, "unverifiable", True, False, True, 1),
            ("a one-line field", "AXTextField", "unverifiable", False, False, True, 1),
            ("may not take the front", area, "unverifiable", False, False, False, 1),
        ):
            with self.subTest(name):
                note = Note(role, effect, page, sends)
                model = Scripted('{"action":"key","key":"return","id":1}', '{"action":"done"}')
                agent.Agent(note, model, TARGET, "t", "s",  # type: ignore
                            bring_to_front=front).run()
                self.assertEqual(len(note.presses), presses)
                if presses == 2:
                    again = note.presses[1]
                    self.assertEqual((again["delivery_mode"], again["window_id"]),
                                     ("foreground", 9))
                    self.assertNotEqual(again["element_token"], note.presses[0]["element_token"])

    def test_typing_refused_in_the_background_is_sent_once_in_front(self) -> None:
        typed = '{"action":"type","id":1,"text":"Ada"}'
        for front, status, value in ((True, "done", "Ada"), (False, "refused", "")):
            with self.subTest(front=front):
                form = Electron()
                replies = [typed, '{"action":"done"}'] if front else [typed]
                outcome = self.agent(form, Scripted(*replies), bring_to_front=front).run()
                self.assertEqual((outcome["status"], form.values["Name"]), (status, value))
                sends = [a for tool, a in form.calls if tool == "type_text"]
                self.assertEqual(len(sends), 2 if front else agent.MAX_REFUSALS)
                if front:
                    self.assertEqual((sends[1]["delivery_mode"], sends[1]["window_id"]),
                                     ("foreground", 9))
                else:
                    self.assertIn("web content", outcome["detail"])

    def test_refusals_count_until_something_goes_through(self) -> None:
        typed, click = '{"action":"type","id":1,"text":"Ada"}', '{"action":"click","id":3}'
        form = Electron()
        model = Scripted(typed, typed, click, typed, typed, '{"action":"done"}')
        self.assertEqual(self.agent(form, model).run()["status"], "done")

    def test_a_general_error_is_not_called_a_refusal(self) -> None:
        class Breaks(FakeForm):
            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                result = super().call(tool, arguments)
                return result if tool != "click" else {
                    "isError": True, "content": [{"type": "text", "text": "timed out"}],
                    "structuredContent": {"code": "tool_invocation_failed"}}

        form = Breaks()
        model = Scripted('{"action":"click","id":3}')
        outcome = self.agent(form, model).run()
        self.assertEqual((outcome["status"], len(outcome["steps"])),
                         ("error", agent.MAX_REFUSALS))
        self.assertIn("timed out", outcome["detail"])
        self.assertIn("may still have happened: timed out", model.prompts[1][1]["content"])

    def test_it_waits_for_a_reply_the_model_would_have_missed(self) -> None:
        class Chat(FakeForm):
            reads = 0

            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                result = super().call(tool, arguments)
                if tool == "get_window_state" and self.submitted:
                    self.reads += 1
                    busy = self.reads < self.busy_reads
                    result["structuredContent"]["elements"] += [
                        {"role": "AXButton", "label": "Stop" if busy else "Voice",
                         "element_token": "t:1"},
                        {"role": "AXStaticText", "value": "part" if busy else "whole reply",
                         "element_token": "t:2"}]
                return result

        replies = ('{"action":"click","id":3}', '{"action":"done"}')
        task = 'Click "Submit". Wait until the reply is complete, then stop.'
        for text, busy_reads, status, last in (
            (task, 12, "done", "whole reply"),
            (task, 10_000, "waiting", "part"),
            ('Click "wait for the reply" and stop.', 12, "done", "part"),
        ):
            with self.subTest(status=status, last=last), \
                    mock.patch.multiple(agent, QUIET_S=0.04, REPLY_S=0.4):
                chat = Chat()
                chat.busy_reads = busy_reads  # type: ignore
                outcome = agent.Agent(chat, Scripted(*replies), TARGET, text, "s",  # type: ignore
                                      allow_risky=True).run()
                self.assertEqual(outcome["status"], status)
                self.assertIn(last, outcome["window"]["text"])

    def test_text_to_type_must_be_quoted_for_a_decisions_model(self) -> None:
        for task, fine in (
            ("In the text area, type exactly: first line\nthen press Return", False),
            ('Use "Untitled 2". Then type these characters using the keyboard: hello', False),
            ("Make a new document and type hello world", False),
            ('Type "hello", press Return, then type: "there"', True),
            ("Do not click anything and do not type anything. Wait for the reply.", True),
            ("In Calculator, enter: 48 x 27", True),
            ("Make a new document, then stop. Do not type in it.", True),
            ("Open the file type: pdf menu", True),
        ):
            self.assertEqual(agent.unquoted_text(task) is None, fine, task)
        form, model = FakeForm(), Scripted('{"action":"done"}')
        model.api = "systemone"  # type: ignore
        runner = agent.Agent(form, model, TARGET, "Type hello", "s")  # type: ignore
        self.assertEqual((runner.run()["status"], form.calls), ("bad_task", []))
        curly = agent.Agent(form, model, TARGET, "Type \u201chello\u201d", "s")  # type: ignore
        self.assertIsNone(agent.unquoted_text(curly.task))

    def test_text_is_sent_as_often_as_the_task_asks(self) -> None:
        class Chat(FakeForm):
            """Return sends what Name holds and empties it, unless it is slow."""

            def __init__(self, keeps: bool = False) -> None:
                super().__init__()
                self.keeps, self.said = keeps, []  # type: ignore

            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                result = super().call(tool, arguments)
                if tool == "press_key" and not self.keeps:
                    self.said.append(self.values["Name"])  # type: ignore
                    self.values["Name"] = ""
                return result

        class Eager:
            """Types whenever that is offered, else presses Return, else is done."""

            api, typed = "systemone", False

            def choose(self, _state: str, _question: str, options: Dict[str, str],
                       _images: Any = None) -> Any:
                pick = next((k for k in options if k.startswith("type_1")), "done")
                if self.typed:
                    pick = "key_1_return"
                self.typed = pick.startswith("type")
                return pick, {pick: 0.9}

        long = "word " * 30 + "end"
        for task, sends in (
            (f'Type "{long}" and press Return. Do not send it twice.', 1),
            ('Type "hi" and press Return.', 1),
            ('Type "hi", press Return, type "hi", press Return.', 2),
            ('Type "hi", press Return, then type "hi" again and press Return again.', 2),
            ('Type "hi" and press Return, 3 times.', 3),
            ('Type "hi" and press Return twice.', 2),
        ):
            with self.subTest(task[:40]):
                chat = Chat()
                outcome = agent.Agent(chat, Eager(), TARGET, task, "s",  # type: ignore
                                      allow_risky=True).run(9)
                self.assertEqual(len(chat.said), sends)  # type: ignore
                self.assertEqual(outcome["status"], "done")
                self.assertEqual(len(outcome["sent"]), 1)
        # Quoted twice: not offered for a field that has it, only for another.
        form = FakeForm()
        form.values["Name"] = "hi"
        options = agent.decision_options('Type "hi", Return, type "hi", Return', screen_of(form))
        self.assertEqual([k for k in options if k.startswith("type")], ["type_2_0"])
        # All sent: neither Return in an emptied box nor the button is offered.
        form.values["Name"] = ""
        options = agent.decision_options('Type "hi", Return', screen_of(form), gone={"hi"})
        self.assertFalse([k for k in options if k.startswith(("type", "key_1", "key_2", "click"))])
        # What was typed and is still there has not been sent.
        runner = agent.Agent(Chat(True), Eager(), TARGET, 'Type "hi", Return', "s",  # type: ignore
                             allow_risky=True)
        runner.run(4)
        self.assertEqual(runner.gone, set())

    def test_text_that_stays_in_a_document_is_typed_as_often_as_asked(self) -> None:
        class Document(FakeForm):
            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                result = super().call(tool, arguments)
                if tool == "press_key":
                    self.values["Name"] += "\n"
                return result

        class Restless:
            """Never content: Return after text, text after Return, while offered."""

            api, last = "systemone", "type"

            def choose(self, _state: str, _question: str, options: Dict[str, str],
                       _images: Any = None) -> Any:
                order = ("key_1", "type_1") if self.last == "type" else ("type_1", "key_1")
                pick = next((k for start in order for k in options if k.startswith(start)), "done")
                self.last = "type" if pick.startswith("type") else "key"
                return pick, {pick: 0.9}

        for task, text in (
            ('Press Return, type "gamma", then stop.', "alpha\ngamma"),
            ('Press Return, type "b", press Return, type "c".', "alpha\nb\nc"),
            ('Press Return, type "ha" 2 times.', None),  # a number: Return is not limited
        ):
            with self.subTest(task):
                form = Document()
                form.values["Name"] = "alpha"
                outcome = agent.Agent(form, Restless(), TARGET, task, "s",  # type: ignore
                                      allow_risky=True).run(12)
                if text is None:
                    self.assertEqual(form.values["Name"].count("ha"), 1 + 2)
                else:
                    self.assertEqual((outcome["status"], form.values["Name"]), ("done", text))

    def test_a_guess_after_everything_was_sent_is_done(self) -> None:
        class Chat(FakeForm):
            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                result = super().call(tool, arguments)
                if tool == "press_key":
                    self.values["Name"] = ""
                return result

        class Guesses:
            api = "systemone"

            def __init__(self, then: str) -> None:
                self.picks = [("type_1_2", 0.9), ("key_1", 0.9), (then, 0.4)]

            def choose(self, _state: str, _question: str, options: Dict[str, str],
                       _images: Any = None) -> Any:
                start, score = self.picks.pop(0)
                pick = next(k for k in options if k.startswith(start))
                return pick, {pick: score}

        # "Name" and "Form" are names in the window, not more text to type.
        task = 'In the "Name" box of "Form", type "hi" and press Return.'
        for then, status in (("done", "done"), ("wait", "done"), ("fail", "unsure")):
            runner = agent.Agent(Chat(), Guesses(then), TARGET, task, "s",  # type: ignore
                                 allow_risky=True)
            if then == "wait":  # a few uncertain waits are allowed first
                runner.model.picks += [("wait", 0.4)] * agent.MAX_UNSURE_WAITS
            self.assertEqual(runner.run()["status"], status, then)

    def test_a_mail_body_is_typed_into_cleared_and_not_typed_twice(self) -> None:
        class Mail:
            """A subject field and a body that is a page, which reports nothing back."""

            def __init__(self) -> None:
                self.body, self.calls, self.focused = "", [], False  # type: ignore

            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                if tool == "list_windows":
                    return {"structuredContent": {"windows": []}}
                if tool == "get_window_state":
                    said = [{"role": "AXStaticText", "value": line, "element_index": 10 + n,
                             "parent_index": 2, "element_token": f"t:{n}"}
                            for n, line in enumerate(self.body.split("\n")) if line]
                    return {"structuredContent": {"elements": [
                        {"role": "AXTextField", "label": "Subject:", "value": "News",
                         "element_index": 1, "element_token": "s:1"},
                        {"role": "AXWebArea", "label": "message body", "element_index": 2,
                         "actions": ["AXShowWritingTools"], "element_token": "s:2"}] + said}}
                self.calls.append((tool, dict(arguments)))
                if arguments.get("element_token") == "s:2":
                    if tool == "click":
                        self.focused = True
                    elif not self.focused:
                        return {"isError": True, "structuredContent": {
                            "code": "target_focus_unconfirmed", "effect": "refused"}}
                    elif tool == "type_text":
                        self.body = "" if self.selected else self.body  # type: ignore
                        self.body += arguments["text"]
                    elif arguments.get("key") == "delete" and self.selected:  # type: ignore
                        self.body = ""
                    self.selected = arguments.get("key") == "a"
                return {"structuredContent": {"effect": "unverifiable"}}

        class Keen:
            api = "systemone"

            def __init__(self, *starts: str) -> None:
                self.starts = starts

            def choose(self, _state: str, _question: str, options: Dict[str, str],
                       _images: Any = None) -> Any:
                pick = next((k for start in self.starts for k in options
                             if k.startswith(start)), "done")
                return pick, {pick: 0.9}

        text = "Top stories:\n1. one\n2. two"
        mail = Mail()
        screen = agent.read_screen(mail.call("get_window_state", {}))
        options = agent.decision_options(f'Type "{text}"', screen)
        # Several lines go into the body only, never into the one-line subject.
        self.assertEqual([k for k in options if k.startswith("type")], ["type_2_0"])
        typing = f'Type "{text}"'
        outcome = agent.Agent(mail, Keen("type"), TARGET, typing, "s").run(6)  # type: ignore
        self.assertEqual((outcome["status"], mail.body), ("done", text))
        self.assertEqual(outcome["window"]["fields"][1]["value"], text)
        task = "Delete all the text in the message body."
        cleared = agent.Agent(mail, Keen("clear_2"), TARGET, task, "s").run(4)  # type: ignore
        self.assertEqual(cleared["status"], "done")
        self.assertEqual(mail.body, "")
        # A page that shows nothing of what was typed is still typed into once.
        mute = Mail()
        mute.focused = True
        original = mute.call
        mute.call = lambda tool, a: original(  # type: ignore
            tool, a) if tool != "type_text" else {"structuredContent": {"effect": "unverifiable"}}
        agent.Agent(mute, Keen("type"), TARGET, f'Type "{text}"', "s").run(6)  # type: ignore
        self.assertEqual(sum(tool == "type_text" for tool, _ in mute.calls), 0)

    def test_a_named_button_disabled_in_the_background_is_woken(self) -> None:
        class Mail:
            def __init__(self) -> None:
                self.front, self.calls = False, []  # type: ignore

            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                self.calls.append((tool, dict(arguments)))
                if tool == "list_apps":
                    return {"structuredContent": {"apps": [{"active": True, "pid": 77}]}}
                if tool == "bring_to_front":
                    self.front = arguments["pid"] != 77
                if tool == "get_window_state":
                    return {"structuredContent": {"elements": [
                        {"role": "AXButton", "label": "Send", "enabled": self.front,
                         "element_index": 1, "element_token": "s:1"}]}}
                return {"structuredContent": {"effect": "confirmed", "windows": []}}

        mail = Mail()
        click = '{"action":"click","id":1}'
        outcome = agent.Agent(mail, Scripted(click, '{"action":"done"}'), TARGET,  # type: ignore
                              "Click the Send button", "s", bring_to_front=True,
                              allow_risky=True).run(3)
        self.assertEqual(outcome["status"], "done")
        self.assertIn(("click", "s:1"), [(t, a.get("element_token")) for t, a in mail.calls])
        # The app that was in front gets the screen back.
        self.assertEqual(mail.calls[-1], ("bring_to_front", {"pid": 77}))

    def test_a_named_button_that_is_disabled_is_reported(self) -> None:
        class Mail:
            def call(self, tool: str, _arguments: Dict[str, Any]) -> Dict[str, Any]:
                if tool == "get_window_state":
                    return {"structuredContent": {"elements": [
                        {"role": "AXButton", "label": "Send", "enabled": False,
                         "element_index": 1, "element_token": "s:1"}]}}
                return {"structuredContent": {"windows": []}}

        outcome = agent.Agent(Mail(), Scripted('{"action":"fail"}'), TARGET,  # type: ignore
                              "Click the Send button", "s").run(2)
        self.assertEqual(outcome["disabled"], ['button "Send"'])

    def test_the_same_click_with_no_change_ends_the_run(self) -> None:
        form = FakeForm()
        form.values["Name"] = "x"
        click = '{"action":"click","id":1}'
        outcome = agent.Agent(form, Scripted(click), TARGET, "Click it", "s",  # type: ignore
                              allow_risky=True).run(10)
        self.assertEqual((outcome["status"], sum(t == "click" for t, _ in form.calls)),
                         ("repeating", agent.MAX_SAME_KEY))

    def test_what_the_task_says_not_to_do_is_not_taken_as_asked(self) -> None:
        for task, waits in (("Send it. Do not wait for Claude's reply.", False),
                            ("Send it; don\u2019t wait until the reply is complete", False),
                            ("Do not click anything. Wait until the reply is complete.", True)):
            self.assertEqual(bool(agent.AWAITS.search(agent.asked_for(task))), waits, task)

    def test_the_same_key_is_not_pressed_without_end(self) -> None:
        press = '{"action":"key","key":"return","id":1}'
        for task, status, sent in (("Press Return", "repeating", agent.MAX_SAME_KEY),
                                   ("Press Return 6 times", "max_steps", 6)):
            form = FakeForm()
            outcome = agent.Agent(form, Scripted(press), TARGET, task, "s",  # type: ignore
                                  allow_risky=True).run(max_steps=6)
            self.assertEqual((outcome["status"], sum(t == "press_key" for t, _ in form.calls)),
                             (status, sent))

    def test_the_result_says_what_is_new_in_the_window(self) -> None:
        class Chat(FakeForm):
            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                result = super().call(tool, arguments)
                if tool == "get_window_state":
                    said = ["Chats", "ok", "Monday"] + (["ok", "reply"] if self.submitted else [])
                    result["structuredContent"]["elements"] += [
                        {"role": "AXStaticText", "value": line, "element_token": f"t:{n}"}
                        for n, line in enumerate(said)]
                    result["structuredContent"]["observations"] = []
                return result

        outcome = self.agent(Chat(), Scripted(
            '{"action":"click","id":3}', '{"action":"done"}')).run()
        self.assertEqual(outcome["window"]["new"], ["ok", "reply"])
        self.assertEqual(agent.new_lines(["a", "b"], ["c", "d", "e"]), [])

    def test_text_is_replaced_only_when_the_task_asks(self) -> None:
        form = FakeForm()
        form.values["Name"] = "Bob"
        for task, offered in (('Overwrite the name with "Ada"', True),
                              ('Type "Ada" in the name', False),
                              ('Type "replace" in the name', False)):
            options = agent.decision_options(task, screen_of(form))
            self.assertEqual([k for k in options if k.startswith("replace")],
                             ["replace_1_0"] if offered else [], task)
        form.values["Name"] = "Ada"
        options = agent.decision_options('Overwrite the name with "Ada"', screen_of(form))
        self.assertFalse([k for k in options if k.startswith("replace")])

    def test_replacing_selects_first_and_says_when_the_old_text_stayed(self) -> None:
        for selects, value in ((True, "Ada"), (False, "BobAda")):
            with self.subTest(selects=selects):
                form = Electron()
                form.selects, form.values["Name"] = selects, "Bob"
                runner = self.agent(form, Scripted(""), bring_to_front=True)
                sent = runner.act(
                    {"action": "type", "id": 1, "text": "Ada", "replace": True}, runner.observe())
                self.assertEqual((form.values["Name"], sent["ok"]), (value, selects))
                if not selects:
                    self.assertIn("old text is still there", runner.history[-1])

    def test_a_refused_action_is_told_to_the_model_and_retried(self) -> None:
        stub = StubModel()
        self.addCleanup(stub.close)
        client = reaction.ChatClient(stub.url, "stub", None, {}, 200)
        self.addCleanup(client.close)
        form = FakeForm()
        form.refuse_next = True
        outcome = self.agent(form, client).run()
        self.assertEqual(outcome["status"], "done")
        self.assertEqual(form.submitted, agent.FORM_EXPECTED)
        self.assertIn("refused: target_stale", stub.requests[1]["messages"][1]["content"])

    def test_invalid_replies_send_nothing_and_end_the_run(self) -> None:
        form = FakeForm()
        model = Scripted('{"action":"launch_app","name":"Terminal"}')
        outcome = self.agent(form, model).run()
        self.assertEqual(outcome["status"], "invalid_replies")
        self.assertEqual(outcome["invalid_replies"], agent.MAX_INVALID_REPLIES)
        self.assertEqual(form.sent(), set())
        self.assertIn("not a valid action", model.prompts[1][1]["content"])

    def test_one_bad_reply_does_not_end_the_run(self) -> None:
        form = FakeForm()
        model = Scripted("no idea", '{"action":"click","id":3}', '{"action":"done"}')
        outcome = self.agent(form, model).run()
        self.assertEqual(outcome["status"], "done")
        self.assertEqual(outcome["invalid_replies"], 1)

    def test_dry_run_and_a_declined_confirmation_send_nothing(self) -> None:
        for options, status in (
            ({"dry_run": True}, "dry_run"),
            ({"confirm": lambda _words: False, "confirm_all": True}, "stopped"),
        ):
            form = FakeForm()
            outcome = self.agent(form, Scripted('{"action":"click","id":3}'), **options).run()
            self.assertEqual(outcome["status"], status)
            self.assertEqual(form.sent(), set())
            self.assertEqual(form.submitted, {})

    def test_the_step_limit_ends_a_model_that_never_finishes(self) -> None:
        form = FakeForm()
        outcome = self.agent(form, Scripted('{"action":"type","id":2,"text":"x"}')).run(max_steps=4)
        self.assertEqual(outcome["status"], "max_steps")
        self.assertEqual(form.values["City"], "xxxx")


class ResponsesApi(unittest.TestCase):
    def test_messages_become_instructions_and_typed_input(self) -> None:
        result = {"structuredContent": {"elements": []},
                  "content": [{"type": "image", "mimeType": "image/jpeg", "data": "QUJD"}]}
        messages = agent.build_messages("t", agent.read_screen(result), [])
        body = reaction.responses_request(messages)
        self.assertEqual(body["instructions"], agent.SYSTEM_PROMPT)
        (user,) = body["input"]
        self.assertEqual(user["role"], "user")
        self.assertEqual(user["content"][0]["type"], "input_text")
        self.assertEqual(
            user["content"][1],
            {"type": "input_image", "image_url": "data:image/jpeg;base64,QUJD"},
        )

    def test_reply_text_skips_reasoning_and_refusals(self) -> None:
        reply = {"output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "hmm"}]},
            {"type": "message", "content": [
                {"type": "output_text", "text": '{"action":'},
                {"type": "refusal", "refusal": "no"},
                {"type": "output_text", "text": '"wait"}'},
            ]},
        ]}
        self.assertEqual(reaction.responses_text(reply), '{"action":"wait"}')
        self.assertEqual(reaction.responses_text({"status": "incomplete"}), "")

    def test_the_form_task_runs_over_the_responses_route(self) -> None:
        stub = StubModel()
        self.addCleanup(stub.close)
        client = reaction.ChatClient(
            stub.url, "stub", None, {"temperature": None, "store": False}, 8, api="responses"
        )
        self.addCleanup(client.close)
        form = FakeForm()
        runner = agent.Agent(form, client, TARGET, agent.FORM_TASK, "s",  # type: ignore
                             allow_risky=True)
        outcome = runner.run()
        self.assertEqual(outcome["status"], "done")
        self.assertEqual(form.submitted, agent.FORM_EXPECTED)
        self.assertEqual(set(stub.paths), {"/v1/responses"})
        sent = stub.requests[0]
        self.assertEqual(sent["instructions"], agent.SYSTEM_PROMPT)
        self.assertEqual(sent["max_output_tokens"], 16)
        self.assertEqual(sent["store"], False)
        for absent in ("messages", "max_tokens", "temperature"):
            self.assertNotIn(absent, sent)

    def test_chat_stays_the_default_route(self) -> None:
        stub = StubModel()
        self.addCleanup(stub.close)
        client = reaction.ChatClient(stub.url, "stub", None, {}, 200)
        self.addCleanup(client.close)
        client.complete(agent.build_messages(agent.FORM_TASK, screen_of(FakeForm()), []))
        self.assertEqual(stub.paths, ["/v1/chat/completions"])
        self.assertEqual(stub.requests[0]["max_tokens"], 200)


class Decisions(unittest.TestCase):
    def client(self, stub: StubModel, url: str = "") -> reaction.ChatClient:
        client = reaction.ChatClient(url or stub.url, "decider", None, {}, 200, api="systemone")
        self.addCleanup(client.close)
        return client

    def test_options_are_the_actions_open_on_the_screen(self) -> None:
        form = FakeForm()
        options = agent.decision_options(agent.FORM_TASK, screen_of(form))
        self.assertEqual(
            {option: meaning for option, (meaning, _) in options.items()},
            {
                "type_1_0": 'Type "Ada Lovelace" into the text field "Name"',
                "type_1_1": 'Type "London" into the text field "Name"',
                "type_2_0": 'Type "Ada Lovelace" into the text field "City"',
                "type_2_1": 'Type "London" into the text field "City"',
                "click_3": 'Click the button "Submit"',
                "key_1_return": 'Press the Return key in the text field "Name"',
                "key_2_return": 'Press the Return key in the text field "City"',
                "key_tab": "Press the Tab key to move to the next field",
                "key_escape": "Press the Escape key to close an open menu or dialog",
                "wait": "The next step is not possible yet because the window is still loading",
                "done": "Every step of the task has already been taken; stop",
                "fail": "The task cannot be done in this window",
            },
        )
        self.assertEqual(options["type_2_1"][1], {"action": "type", "id": 2, "text": "London"})
        # A disabled control is not offered.
        form.submitted = {"name": "x"}
        self.assertNotIn("click_3", agent.decision_options(agent.FORM_TASK, screen_of(form)))

    def test_the_form_task_runs_on_decisions_alone(self) -> None:
        stub = StubModel()
        self.addCleanup(stub.close)
        form = FakeForm()
        runner = agent.Agent(form, self.client(stub), TARGET, agent.FORM_TASK,  # type: ignore
                             "s", allow_risky=True)
        outcome = runner.run()
        self.assertEqual(outcome["status"], "done")
        self.assertEqual(form.submitted, agent.FORM_EXPECTED)
        self.assertEqual(set(stub.paths), {"/v1/systemone"})
        sent = stub.requests[0]
        self.assertEqual(sorted(sent), ["model", "questions", "state"])
        question = sent["questions"]["action"]
        self.assertEqual(question["type"], "choice")
        self.assertTrue(question["instructions"].startswith("Task: " + agent.FORM_TASK))
        self.assertIn('[3] button "Submit"', sent["state"])
        self.assertEqual(outcome["steps"][0]["action"]["probability"], 1.0)

    def test_a_full_systemone_url_is_not_extended(self) -> None:
        stub = StubModel()
        self.addCleanup(stub.close)
        client = self.client(stub, stub.url + "/systemone")
        picked, scores = client.choose("s", "q", {"wait": "w", "done": "d"})
        self.assertEqual(stub.paths, ["/v1/systemone"])
        # With no task to follow, the stub's rule says the work is done.
        self.assertEqual((picked, scores), ("done", {"wait": 0.0, "done": 1.0}))

    def test_an_option_that_was_not_offered_is_never_acted_on(self) -> None:
        class Rogue:
            api = "systemone"

            def choose(self, *_: Any) -> Any:
                return None, {}

        form = FakeForm()
        outcome = agent.Agent(form, Rogue(), TARGET, agent.FORM_TASK, "s").run()  # type: ignore
        self.assertEqual(outcome["status"], "invalid_replies")
        self.assertEqual(form.sent(), set())

        stub = StubModel()
        self.addCleanup(stub.close)
        # The stub answers "done"; a caller that did not offer it gets None.
        self.assertEqual(self.client(stub).choose("s", "q", {"wait": "w"})[0], None)

    def test_a_guess_below_the_threshold_stops_the_run(self) -> None:
        class Guesses:
            api = "systemone"

            def choose(self, _state: str, _question: str, criteria: Dict[str, str],
                       _images: Any) -> Any:
                return "click_3", {option: 0.34 if option == "click_3" else 0.1
                                   for option in criteria}

        form = FakeForm()
        outcome = agent.Agent(form, Guesses(), TARGET, agent.FORM_TASK, "s").run()  # type: ignore
        self.assertEqual(outcome["status"], "unsure")
        self.assertIn("0.34", outcome["detail"])
        self.assertEqual(form.sent(), set())
        sure = agent.Agent(form, Guesses(), TARGET, agent.FORM_TASK, "s",  # type: ignore
                           min_probability=0.3)
        self.assertEqual(sure.decide(screen_of(form))["action"], "click")

    def test_an_unconfirmed_action_is_told_to_the_model_as_sent(self) -> None:
        class Unverifiable(FakeForm):
            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                result = super().call(tool, arguments)
                if tool != "get_window_state":
                    result["structuredContent"]["effect"] = "unverifiable"
                return result

        form = Unverifiable()
        runner = agent.Agent(form, Scripted('{"action":"click","id":3}', '{"action":"done"}'),
                             TARGET, agent.FORM_TASK, "s", allow_risky=True)  # type: ignore
        outcome = runner.run()
        self.assertEqual(runner.history, ['click button "Submit": sent'])
        self.assertEqual(outcome["steps"][0]["result"]["outcome"], "unverifiable")

    def test_the_harness_decide_slot_asks_one_choice(self) -> None:
        seen: List[Any] = []

        class Picks:
            api = "systemone"

            def choose(self, state: str, instructions: str, criteria: Dict[str, str]) -> Any:
                seen.append((state, instructions, criteria))
                return "b1", {}

            def close(self) -> None:
                pass

        decider = reaction.ModelDecider.__new__(reaction.ModelDecider)
        decider.client, decider.invalid = Picks(), 0  # type: ignore
        candidates = [reaction.Candidate(str(n), label, {"n": n})
                      for n, label in enumerate(["A1", "GO"])]
        choice = decider.decide(reaction.Observation("sig", candidates))
        assert choice is not None
        self.assertEqual(choice.label, "GO")
        self.assertEqual(sorted(seen[0][2]), ["b0", "b1", "none"])


def controls(*specs: Any) -> agent.Screen:
    """A screen from (role, label) or (role, label, enabled) tuples."""
    elements = [
        {"role": spec[0], "label": spec[1], "enabled": spec[2] if len(spec) > 2 else True,
         "element_token": f"s:{n}"}
        for n, spec in enumerate(specs)
    ]
    return agent.read_screen({"structuredContent": {"elements": elements}})


class Guard(unittest.TestCase):
    def verdict(self, action: Dict[str, Any], *specs: Any, app: str = "Safari") -> Optional[str]:
        found = guard.judge(action, controls(*specs), app)
        return found.kind if found else None

    def click(self, role: str, label: str, app: str = "Safari") -> Optional[str]:
        return self.verdict({"action": "click", "id": 1}, (role, label), app=app)

    def test_the_ordinary_work_of_a_task_goes_ahead(self) -> None:
        for label in ("Submit", "Send", "Post", "Share", "Confirm", "Create specialist", "Install",
                      "Sign Out", "Quit Calculator", "Undo Delete", "Keep", "Format",
                      "Forgot password?", "7", ""):
            with self.subTest(label=label):
                self.assertIsNone(self.click("AXButton", label))
        field, area = ("AXTextField", "Name"), ("AXTextArea", "Body")
        for key in ("return", "enter", "space", "tab", "delete"):
            for spec in (field, area):
                action = {"action": "key", "key": key, "id": 1, "modifiers": []}
                self.assertIsNone(self.verdict(action, spec), (key, spec))
        for key, modifiers in (("return", []), ("w", ["cmd"]), ("q", ["cmd"]), ("s", ["cmd"])):
            action = {"action": "key", "key": key, "modifiers": modifiers}
            self.assertIsNone(self.verdict(action, ("AXButton", "Submit")))
        for text in ("delete everything", "How do I read a .env file?", "https://example.com/a"):
            self.assertIsNone(self.verdict({"action": "type", "id": 1, "text": text}, field))

    def test_destroying_something_is_refused(self) -> None:
        for label in ("Delete All", "Move to Trash", "Erase Disk", "Don\u2019t Save", "Discard",
                      "Empty Trash\u2026", "Remove Account", "Clear History\u2026"):
            with self.subTest(label=label):
                self.assertEqual(self.click("AXButton", label), guard.REFUSE)
        self.assertEqual(self.click("AXLink", "Delete"), guard.REFUSE)
        self.assertIsNone(self.click("AXLink", "Why I removed every smart lock from my house"))
        gone = {"action": "key", "key": "delete", "modifiers": ["cmd"]}
        self.assertEqual(self.verdict(gone, ("AXRow", "")), guard.REFUSE)
        # Return presses the button with the focus, and nothing says which that is.
        press = {"action": "key", "key": "return", "modifiers": []}
        self.assertEqual(self.verdict(press, ("AXButton", "Delete"), ("AXButton", "Cancel")),
                         guard.REFUSE)
        self.assertEqual(self.verdict(dict(press, id=1),
                                      ("AXTextField", "Type the name to delete it")), guard.REFUSE)

    def test_secrets_are_refused_and_pictures_are_asked_about(self) -> None:
        for name in (".env", ".env.production", "id_rsa", "passwords.txt", "AWS credentials.csv",
                     "server.pem", "Vault.kdbx", "Show password", "Copy API key"):
            with self.subTest(name=name):
                self.assertEqual(self.click("AXButton", name), guard.REFUSE)
        for name in (".env.example", "Talk.key", "environment", "Password", "notes.txt"):
            self.assertIsNone(self.click("AXButton", name), name)
        self.assertEqual(self.click("AXStaticText", "holiday.jpg"), guard.ASK)
        for text, kind in (("~/.ssh/id_rsa", guard.REFUSE), ("/tmp/.env", guard.REFUSE),
                           ("file:///tmp/a b.png", guard.ASK),
                           ("https://x.test/a.png?w=1", guard.ASK)):
            action = {"action": "type", "id": 1, "text": text}
            self.assertEqual(self.verdict(action, ("AXTextField", "Go to")), kind, text)

    def test_windows_are_judged_by_app_and_title(self) -> None:
        for app, title, kind in (
            ("TextEdit", ".env", guard.REFUSE),
            ("TextEdit", "secrets.json \u2014 Edited", guard.REFUSE),
            ("Keychain Access", "", guard.REFUSE), ("Preview", "cat.png", guard.ASK),
            ("Photos", "Library", guard.ASK), ("TextEdit", "Untitled", None),
            ("Safari", "How to keep secrets.json out of git - Stack Overflow", None),
        ):
            with self.subTest(app=app, title=title):
                found = guard.judge_window(app, title)
                self.assertEqual(found.kind if found else None, kind)

    def test_changing_a_setting_is_asked_about_and_finding_it_is_not(self) -> None:
        app = "System Settings"
        for role, label in (("AXCheckBox", "Wi-Fi"), ("AXButton", "Forget This Network"),
                            ("AXRadioButton", "Dark")):
            self.assertEqual(self.click(role, label, app), guard.ASK, label)
            self.assertIsNone(self.click(role, label, "Manifold"), label)
        for role, label in (("AXMenuButton", "Go Back"), ("AXButton", "Details\u2026"),
                            ("AXPopUpButton", "Appearance")):
            self.assertIsNone(self.click(role, label, app), label)
        search = {"action": "type", "id": 1, "text": "wifi"}
        self.assertIsNone(self.verdict(search, ("AXSearchField", "Search"), app=app))
        self.assertEqual(self.verdict(search, ("AXTextField", "Name"), app=app), guard.ASK)
        self.assertEqual(self.click("AXMenuItem", "Restart\u2026"), guard.ASK)
        # The sidebar is buttons too. They are told apart by being in a list.
        sidebar = agent.read_screen({"structuredContent": {"elements": [
            {"role": "AXOutline", "element_index": 0, "element_token": "s:0"},
            {"role": "AXRow", "element_index": 1, "parent_index": 0, "element_token": "s:1"},
            {"role": "AXButton", "label": "Wi-Fi", "element_index": 2, "parent_index": 1,
             "element_token": "s:2"}]}})
        self.assertIsNone(guard.judge({"action": "click", "id": 3}, sidebar, app))

    def test_a_command_in_a_terminal_is_judged_as_a_command(self) -> None:
        for text, kind in (("rm -rf build", guard.REFUSE), ("cat ~/.ssh/id_rsa", guard.REFUSE),
                           ("git push --force", guard.REFUSE), ("sudo ls", guard.ASK),
                           ("defaults write com.apple.dock autohide 1", guard.ASK),
                           ("open cat.png", guard.ASK), ("git status", None), ("ls -la", None)):
            action = {"action": "type", "id": 1, "text": text}
            found = self.verdict(action, ("AXTextArea", "shell"), app="Terminal")
            self.assertEqual(found, kind, text)

    def test_a_window_is_judged_before_anything_of_it_is_shown(self) -> None:
        class Page:
            def __init__(self, title: str):
                self.title = title

            def call(self, tool: str, _arguments: Dict[str, Any]) -> Dict[str, Any]:
                if tool == "list_windows":
                    return {"structuredContent": {"windows": [
                        {"window_id": 9, "app_name": "TextEdit", "title": self.title, "layer": 0}]}}
                return {"structuredContent": {"window_title": self.title, "elements": [
                    {"role": "AXTextArea", "value": "KEY=hunter2", "element_token": "s:0"}]}}

        yes, no = (lambda _words: True), (lambda _words: False)
        for title, confirm, status in ((".env", yes, "blocked"), (".env", None, "blocked"),
                                       ("a.png", None, "needs_approval"), ("a.png", no, "stopped"),
                                       ("a.png", yes, "done"), ("notes", None, "done")):
            with self.subTest(title=title, status=status):
                model = Scripted('{"action":"done"}')
                asked: List[str] = []
                answer = confirm and (lambda words, say=confirm: asked.append(words) or say(words))
                outcome = agent.Agent(Page(title), model, TARGET, "t", "s",  # type: ignore
                                      confirm=answer).run()
                self.assertEqual(outcome["status"], status)
                self.assertEqual(["it would open a picture" in words for words in asked],
                                 [True] if title == "a.png" and confirm else [])
                self.assertEqual("hunter2" in json.dumps(outcome), status == "done")

    def test_submitting_a_form_needs_no_one_and_asking_for_every_step_still_works(self) -> None:
        click_submit = '{"action":"click","id":3}'
        for options, status, sent in (
            ({}, "done", True),
            ({"confirm_all": True}, "needs_approval", False),
            ({"confirm_all": True, "confirm": lambda _words: False}, "stopped", False),
            ({"confirm_all": True, "confirm": lambda _words: True}, "done", True),
        ):
            with self.subTest(options=options):
                form = FakeForm()
                runner = agent.Agent(form, Scripted(click_submit, '{"action":"done"}'),
                                     TARGET, agent.FORM_TASK, "s", **options)  # type: ignore
                self.assertEqual(runner.run()["status"], status)
                self.assertEqual(bool(form.submitted), sent)

    def test_a_plain_action_is_sent_without_asking(self) -> None:
        form = FakeForm()
        asked: List[str] = []
        runner = agent.Agent(
            form, Scripted('{"action":"type","id":1,"text":"x"}', '{"action":"done"}'),
            TARGET, agent.FORM_TASK, "s", confirm=lambda w: bool(asked.append(w)),  # type: ignore
        )
        self.assertEqual(runner.run()["status"], "done")
        self.assertEqual((asked, form.values["Name"]), ([], "x"))


class Windows(unittest.TestCase):
    def test_a_new_window_is_followed_and_left_when_it_closes(self) -> None:
        form = FakeForm()
        runner = agent.Agent(form, None, TARGET, "t", "s")  # type: ignore
        self.assertIsNone(runner.follow_windows())
        form.windows.insert(0, (12, "Save"))
        self.assertEqual(runner.follow_windows(), 'a new window opened: "Save"; now working in it')
        runner.observe()
        self.assertEqual(form.read_windows[-1], 12)
        self.assertIsNone(runner.follow_windows())
        form.windows.pop(0)
        self.assertEqual(runner.follow_windows(), 'that window closed; back in "Form"')
        runner.observe()
        self.assertEqual(form.read_windows[-1], 9)

    def test_the_frontmost_window_is_chosen(self) -> None:
        form = FakeForm()
        form.windows = [(12, "Untitled 2"), (9, "Untitled")]
        options = agent.parse(["--app", "Form", "--stub", "--task", "t"])
        self.assertEqual(agent.resolve_target(form, options)["window_id"], 12)  # type: ignore

    def test_an_open_window_brought_forward_is_followed(self) -> None:
        screen = controls(("AXMenuItem", "Untitled 2"), ("AXMenuItem", "Bold"))
        for start, end, item, window in (
            ([9, 12], [12, 9], 1, 12),  # it came forward
            ([12, 9], [12, 9], 1, 12),  # it already was in front, and is the one named
            ([12, 9], [12, 9], 2, 9),   # another menu item, with a second window in front
            ([9, 12], [9, 12], 2, 9),
        ):
            with self.subTest(start=start, end=end, item=item):
                names = {9: "Form", 12: "Untitled 2"}
                form = FakeForm()
                form.windows = [(w, names[w]) for w in start]
                runner = agent.Agent(form, None, dict(TARGET), "t", "s")  # type: ignore
                runner.follow_windows()
                form.windows = [(w, names[w]) for w in end]
                runner.settle({"action": "click", "id": item}, screen)
                self.assertEqual(runner.target["window_id"], window)

    def test_an_untitled_window_is_followed_only_if_it_has_controls(self) -> None:
        for readable in (False, True):
            with self.subTest(readable=readable):
                form = FakeForm()
                runner = agent.Agent(form, None, dict(TARGET), "t", "s")  # type: ignore
                runner.follow_windows()
                form.windows.insert(0, (12, ""))
                original = form.call

                def call(tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                    if tool == "get_window_state" and not readable:
                        return {"structuredContent": {"elements": [], "degraded": True}}
                    return original(tool, arguments)

                form.call = call  # type: ignore
                self.assertEqual(runner.follow_windows() is not None, readable)
                self.assertEqual(runner.target["window_id"], 12 if readable else 9)

    def test_the_model_is_told_when_the_window_changes(self) -> None:
        form = FakeForm()
        model = Scripted('{"action":"type","id":1,"text":"x"}', '{"action":"done"}')
        runner = agent.Agent(form, model, TARGET, "t", "s")  # type: ignore
        original = form.call

        def call(tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
            result = original(tool, arguments)
            if tool == "type_text":
                form.windows.insert(0, (12, "Sheet"))
            return result

        form.call = call  # type: ignore
        self.assertEqual(runner.run()["status"], "done")
        self.assertIn('a new window opened: "Sheet"', model.prompts[1][1]["content"])


class Named(unittest.TestCase):
    def setUp(self) -> None:
        self.screen = controls(("AXButton", "4"), ("AXButton", "5"), ("AXButton", "OK"),
                               ("AXButton", "OK"))

    def parse(self, reply: str) -> Dict[str, Any]:
        return agent.parse_action(reply, self.screen)

    def test_a_matching_name_or_no_name_keeps_the_id(self) -> None:
        self.assertEqual(self.parse('{"action":"click","name":"5","id":2}')["id"], 2)
        self.assertEqual(self.parse('{"action":"click","id":2}')["id"], 2)

    def test_a_name_that_disagrees_wins_when_one_control_has_it(self) -> None:
        self.assertEqual(self.parse('{"action":"click","name":"4","id":2}')["id"], 1)

    def test_a_name_no_control_or_several_controls_have_is_refused(self) -> None:
        for name in ("9", "OK"):
            with self.assertRaises(agent.ActionError):
                self.parse('{"action":"click","name":"%s","id":1}' % name)


class Numbers(unittest.TestCase):
    def test_long_numbers_are_followed_by_their_digits(self) -> None:
        self.assertEqual(agent.spell_numbers("work out 1024 divided by 16."),
                         "work out 1024 (the digits 1, 0, 2, 4) divided by 16 (the digits 1, 6).")

    def test_single_digits_decimals_and_quoted_text_are_left_alone(self) -> None:
        for task in ("7 times 8", "3.5 times 4", 'type "call 911 now"', "version v12", "1,024"):
            self.assertEqual(agent.spell_numbers(task), task)
        self.assertEqual(agent.spell_numbers('add 12 then type "12"'),
                         'add 12 (the digits 1, 2) then type "12"')


class Unreadable(unittest.TestCase):
    class Hidden(FakeForm):
        """A window accessibility cannot see until its app is activated."""

        def __init__(self) -> None:
            super().__init__()
            self.fronted = 0

        def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
            if tool == "bring_to_front":
                self.calls.append((tool, dict(arguments)))
                self.fronted += 1
                return {"structuredContent": {"activated": True}}
            if tool == "get_window_state" and not self.fronted:
                self.calls.append((tool, dict(arguments)))
                return {"structuredContent": {
                    "elements": [], "degraded": True, "degraded_reason": "ax_window_unresolved"}}
            return super().call(tool, arguments)

    def test_an_unreadable_window_ends_the_run_and_says_why(self) -> None:
        form = self.Hidden()
        model = Scripted('{"action":"done"}')
        outcome = agent.Agent(form, model, TARGET, "t", "s").run()  # type: ignore
        self.assertEqual(outcome["status"], "unreadable")
        self.assertIn("--bring-to-front", outcome["detail"])
        self.assertEqual((model.prompts, form.fronted), ([], 0))

    def test_it_is_activated_once_when_that_is_allowed(self) -> None:
        form = self.Hidden()
        runner = agent.Agent(form, Scripted('{"action":"done"}'), TARGET, "t", "s",  # type: ignore
                             bring_to_front=True)
        with mock.patch.object(agent.time, "sleep"):
            self.assertEqual(runner.run()["status"], "done")
        self.assertEqual(form.fronted, 1)


class FinalWindow(unittest.TestCase):
    def test_the_outcome_carries_what_the_fields_hold(self) -> None:
        form = FakeForm()
        model = Scripted('{"action":"type","id":1,"text":"Ada"}', '{"action":"done"}')
        outcome = agent.Agent(form, model, TARGET, "t", "s").run()  # type: ignore
        self.assertEqual(outcome["status"], "done")
        self.assertIn({"name": 'text field "Name"', "value": "Ada"},
                      outcome["window"]["fields"])


class LongText(unittest.TestCase):
    def test_long_text_a_field_has_is_not_offered_for_it_again(self) -> None:
        long = "Hi Sam,\n\nOur meeting's moved to Thursday at 3 pm. " + "More words here. " * 5
        task = f'Type "{long}" and "ok" into the document'

        def offered(value: str, written: Any = ()) -> List[str]:
            screen = controls(("AXTextArea", "Body"), ("AXTextArea", "Notes"))
            screen.elements[0].full = value
            return list(agent.decision_options(task, screen, True, None, written))

        self.assertIn("type_1_0", offered(""))
        self.assertIn("type_1_0", offered(long[:90]))  # cut off, so not complete
        curly = long.replace("'", "\u2019").replace("\n\n", "\n")
        for value in (long, "before " + curly + " after"):
            self.assertNotIn("type_1_0", offered(value))
            self.assertIn("type_2_0", offered(value))  # the other field lacks it
            self.assertIn("write_1", offered(value))
            self.assertNotIn("write_1", offered(value, [long]))
        screen = controls(("AXTextArea", "Body"))
        self.assertEqual(agent.mark_typed(task, screen), task)
        screen.elements[0].full = long
        shown = agent.mark_typed(task, screen)
        self.assertNotIn("\n", shown)
        self.assertIn('already typed) and "ok" into', shown)
        # Short text may be wanted twice, and the model can see it is there.
        self.assertIn("type_1_1", offered("ok"))


class RequestSize(unittest.TestCase):
    ERROR = ("model endpoint returned 500: b'{\"error\":{\"code\":500,\"message\":\"input (4549 "
             "tokens) is too large to process. increase the physical batch size (current batch "
             "size: 4096)\",\"type\":\"server_error\"}}'")

    @staticmethod
    def browser(count: int = 130) -> agent.Screen:
        specs: List[Any] = [("AXMenuBarItem", "File"), ("AXButton", ""),
                            ("AXTextField", "Address")]
        specs += [("AXStaticText", f"paragraph number {n} of a long page") for n in range(40)]
        specs += [("AXLink", f"story number {n} with a fairly long headline") for n in range(count)]
        specs.append(("AXLink", "Weekly release thread"))
        return agent.read_screen({"structuredContent": {"elements": [
            {"role": role, "label": label, "enabled": True, "element_token": f"s:{n}"}
            for n, (role, label) in enumerate(specs)]}}, 400)

    @staticmethod
    def total(task: str, state: str, options: Dict[str, Any]) -> int:
        return len(task) + len(state) + sum(len(k) + len(m) for k, (m, _) in options.items())

    def test_a_window_that_fits_is_sent_as_before(self) -> None:
        screen = controls(("AXButton", "7"), ("AXTextField", "Name"))
        state, options = agent.decision_request("press 7", screen, ["x: sent"], False, 10_000)
        self.assertEqual(state, agent.decision_state(screen, ["x: sent"]))
        self.assertEqual(options, agent.decision_options("press 7", screen))

    def test_a_large_window_is_cut_to_the_limit_and_keeps_what_matters(self) -> None:
        screen, task = self.browser(), 'open the release thread, then type "abc"'
        history = ['click link "a": sent']
        for limit in (10_000, 6_000, 3_000):
            with self.subTest(limit=limit):
                state, options = agent.decision_request(task, screen, history, False, limit)
                self.assertLessEqual(self.total(task, state, options), limit)
                meanings = " ".join(m for m, _ in options.values())
                self.assertIn("Weekly release thread", meanings)
                self.assertIn('Type "abc" into the text field "Address"', meanings)
                self.assertIn('1. click link "a": sent', state)
                for needed in ("wait", "done", "fail", "scroll_down"):
                    self.assertIn(needed, options)
                for option, (meaning, action) in options.items():
                    if option.startswith("click_"):
                        self.assertIn(screen.elements[action["id"] - 1].label, meaning)

    def test_a_long_page_does_not_crowd_out_the_menu_bar_or_a_named_control(self) -> None:
        specs: List[Any] = [("AXLink", f"open the page in a window, story {n}") for n in range(900)]
        specs += [("AXButton", "Go"), ("AXMenuBarItem", "File"), ("AXMenuBarItem", "Edit")]
        screen = agent.read_screen({"structuredContent": {"elements": [
            {"role": role, "label": label, "enabled": True, "element_token": f"s:{n}"}
            for n, (role, label) in enumerate(specs)]}}, agent.DEEP_NODES)
        task = "Open a window: open the File menu, open the page in it, then press Go."
        state, options = agent.decision_request(task, screen, [], False, 10_000)
        self.assertLessEqual(self.total(task, state, options), 10_000)
        meanings = [meaning for meaning, _ in options.values()]
        for needed in ('menu bar item "File"', 'menu bar item "Edit"', 'button "Go"'):
            self.assertIn(f"Click the {needed}", meanings)

    def refusing(self, above: int, error: str) -> Any:
        case = self

        class Server:
            api = "systemone"
            sizes: List[int] = []

            def choose(self, state: str, instructions: str, criteria: Dict[str, str],
                       images: Any = None) -> Any:
                size = len(state) + len(instructions) + sum(
                    len(k) + len(v) for k, v in criteria.items())
                self.sizes.append(size)
                if size > above:
                    raise RuntimeError(error)
                case.assertIn("done", criteria)
                return "done", {"done": 0.9}

        Server.sizes = []
        return Server()

    def test_a_request_the_server_finds_too_large_is_sent_again_smaller(self) -> None:
        server = self.refusing(5_000, self.ERROR)
        runner = agent.Agent(FakeForm(), server, TARGET, "t", "s")  # type: ignore
        self.assertEqual(runner.decide(self.browser())["action"], "done")
        self.assertGreater(len(server.sizes), 1)
        tries = len(server.sizes)
        runner.decide(self.browser())
        self.assertEqual(len(server.sizes), tries + 1)  # the smaller limit is remembered

    def test_a_cut_short_window_is_read_deeper_and_then_in_full(self) -> None:
        class Page(FakeForm):
            def __init__(self) -> None:
                super().__init__()
                self.asked: List[Any] = []

            def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
                if tool != "get_window_state":
                    return super().call(tool, arguments)
                cap = arguments.get("max_elements", 250)
                self.asked.append(cap)
                return {"structuredContent": {"truncated": cap < 3500, "elements": [
                    {"role": "AXStaticText", "label": f"post {n}", "enabled": True,
                     "element_token": f"s:{n}"} for n in range(min(cap, 3500))]}}

        page = Page()
        runner = agent.Agent(page, self.refusing(99_999, ""), TARGET, "t", "s")  # type: ignore
        # The model must be offered what comes last, such as a form just opened.
        self.assertEqual(runner.observe().elements[-1].label, "post 3499")
        page.asked.clear()
        outcome = runner.run()
        self.assertEqual(page.asked, [agent.DEEP_NODES])
        self.assertIn("post 1100", outcome["window"]["text"])
        self.assertLessEqual(sum(map(len, outcome["window"]["text"])), agent.MAX_CONTENT)

    def test_text_repeated_on_several_items_stays_with_each(self) -> None:
        said = agent._content(["tip"], [
            {"role": role, "label": label} for role, label in (
                ("AXLink", "Post A"), ("AXStaticText", "Post A"), ("AXStaticText", "3 hours ago"),
                ("AXStaticText", "|"), ("AXLink", "Post B"), ("AXStaticText", "3 hours ago"))])
        self.assertEqual(said, ["Post A", "3 hours ago", "Post B", "3 hours ago", "tip"])

    def test_an_uncertain_wait_waits_and_an_uncertain_click_stops(self) -> None:
        for pick, count in (("wait", agent.MAX_UNSURE_WAITS + 1), ("done", 1)):
            class Doubtful:
                api = "systemone"

                def choose(self, *_: Any) -> Any:
                    return pick, {pick: 0.4}

            runner = agent.Agent(FakeForm(), Doubtful(), TARGET, "t", "s")  # type: ignore
            outcome = runner.run(wait_s=0.01)
            self.assertEqual((outcome["status"], len(outcome["steps"])), ("unsure", count))
            if pick == "wait":
                self.assertEqual(runner.history, ["waited: the window is no longer changing"])

    def test_other_errors_are_not_retried_and_retries_end(self) -> None:
        for above, error, most in ((0, "model endpoint returned 500: b'out of memory'", 1),
                                   (0, self.ERROR, 8)):
            server = self.refusing(above, error)
            outcome = agent.Agent(FakeForm(), server, TARGET, "t", "s").run()  # type: ignore
            self.assertEqual(outcome["status"], "error")
            self.assertIn("500", outcome["detail"])
            self.assertLessEqual(len(server.sizes), most)

    def test_the_result_carries_a_pages_text(self) -> None:
        screen = self.browser()
        self.assertIn("paragraph number 3 of a long page", screen.content)
        self.assertIn("Weekly release thread", screen.content)
        self.assertNotIn("File", screen.content)


class HelperWindows(unittest.TestCase):
    class Two:
        """An app whose first window never reads and whose second does."""

        def __init__(self) -> None:
            self.fronted: List[int] = []

        def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
            if tool == "bring_to_front":
                self.fronted.append(arguments["window_id"])
                return {"structuredContent": {"activated": True}}
            if tool == "list_windows":
                return {"structuredContent": {"windows": [
                    {"window_id": n, "pid": 7, "layer": 0, "title": title,
                     "bounds": {"width": 400, "height": 300}}
                    for n, title in ((9, "Accessory"), (12, "Open"))]}}
            if tool == "get_window_state" and arguments["window_id"] == 9:
                return {"structuredContent": {"elements": [], "degraded": True}}
            if tool == "get_window_state":
                return {"structuredContent": {"window_title": "Open", "elements": [
                    {"role": "AXButton", "label": "New Document", "enabled": True,
                     "element_token": "s:0"}]}}
            return {"structuredContent": {}}

    def test_another_window_is_tried_when_one_stays_unreadable(self) -> None:
        app = self.Two()
        runner = agent.Agent(app, Scripted('{"action":"done"}'), dict(TARGET), "t",  # type: ignore
                             "s", bring_to_front=True)
        with mock.patch.object(agent.time, "sleep"):
            outcome = runner.run()
        self.assertEqual((outcome["status"], runner.target["window_id"]), ("done", 12))
        self.assertEqual(app.fronted, [9])
        self.assertEqual(outcome["window"]["title"], "Open")

    def test_without_permission_to_activate_it_stops_at_the_first(self) -> None:
        model = Scripted('{"action":"done"}')
        runner = agent.Agent(self.Two(), model, dict(TARGET), "t", "s")  # type: ignore
        self.assertEqual(runner.run()["status"], "unreadable")


class Settling(unittest.TestCase):
    def test_only_actions_that_open_windows_are_watched(self) -> None:
        form = FakeForm()
        runner = agent.Agent(form, None, TARGET, "t", "s")  # type: ignore
        runner.follow_windows()
        screen = controls(("AXMenuItem", "New"), ("AXButton", "7"), ("AXButton", "Open…"))
        form.windows.insert(0, (12, "Untitled"))
        self.assertIsNone(runner.settle({"action": "click", "id": 2}, screen))
        self.assertIsNone(runner.settle({"action": "type", "id": 1, "text": "x"}, screen))
        self.assertEqual(runner.target["window_id"], 9)
        self.assertIn("Untitled", runner.settle({"action": "click", "id": 1}, screen) or "")
        self.assertEqual(runner.target["window_id"], 12)

    def test_an_ellipsis_and_a_command_key_are_watched_too(self) -> None:
        for action in ({"action": "click", "id": 3},
                       {"action": "key", "key": "n", "modifiers": ["cmd"]}):
            form = FakeForm()
            runner = agent.Agent(form, None, TARGET, "t", "s")  # type: ignore
            runner.follow_windows()
            form.windows.insert(0, (12, "Open"))
            screen = controls(("AXMenuItem", "New"), ("AXButton", "7"), ("AXButton", "Open…"))
            self.assertIn("Open", runner.settle(action, screen) or "")


class Vision(unittest.TestCase):
    def screen(self, image: bool) -> agent.Screen:
        result: Dict[str, Any] = {"structuredContent": {
            "elements": [], "screenshot_width": 400, "screenshot_height": 300}}
        if image:
            result["content"] = [{"type": "image", "mimeType": "image/jpeg", "data": "QUJD"}]
        return agent.read_screen(result)

    def test_a_point_is_accepted_only_inside_a_screenshot(self) -> None:
        seen = self.screen(image=True)
        # 0 to 1000 across a 400 by 300 picture.
        action = agent.parse_action('{"action":"click_at","x":300,"y":148.5}', seen)
        self.assertEqual(action, {"action": "click_at", "x": 120.0, "y": 44.5})
        edge = agent.parse_action('{"action":"click_at","x":1000,"y":1000}', seen)
        self.assertEqual((edge["x"], edge["y"]), (399.0, 299.0))
        self.assertEqual(
            agent.tool_call(action, seen, TARGET, {"session": "s"}),
            ("click", {"session": "s", "pid": 7, "window_id": 9, "x": 120.0, "y": 44.5}),
        )
        self.assertEqual(guard.judge(action, seen).kind, guard.ASK)  # type: ignore
        for reply in ('{"action":"click_at","x":1001,"y":10}', '{"action":"click_at","x":-1,"y":1}',
                      '{"action":"click_at","x":"12","y":1}', '{"action":"click_at","x":5}'):
            with self.subTest(reply=reply), self.assertRaises(agent.ActionError):
                agent.parse_action(reply, seen)
        with self.assertRaises(agent.ActionError):
            agent.parse_action('{"action":"click_at","x":1,"y":1}', self.screen(image=False))

    def test_the_prompt_offers_points_only_with_a_picture(self) -> None:
        with_picture = agent.build_messages("t", self.screen(image=True), [])[0]["content"]
        without = agent.build_messages("t", self.screen(image=False), [])[0]["content"]
        self.assertIn("click_at", with_picture)
        self.assertEqual(without, agent.SYSTEM_PROMPT)


class LargeWindows(unittest.TestCase):
    def test_separators_are_left_out(self) -> None:
        screen = controls(("AXMenuItem", "Basic"), ("AXMenuItem", "", False),
                          ("AXMenuItem", "Scientific"))
        self.assertEqual([e.label for e in screen.elements], ["Basic", "Scientific"])
        self.assertEqual(screen.hidden, 0)

    def test_the_least_useful_controls_go_first(self) -> None:
        specs = [("AXMenuBarItem", "File"), ("AXButton", "Greyed", False), ("AXButton", ""),
                 ("AXTextField", ""), ("AXButton", "Save"), ("AXButton", "Open")]
        elements = [
            {"role": role, "label": label, "enabled": not rest, "element_token": f"s:{n}"}
            for n, (role, label, *rest) in enumerate(specs)
        ]
        result = {"structuredContent": {"elements": elements}}

        def kept(limit: int) -> List[str]:
            return [e.describe() for e in agent.read_screen(result, limit).elements]

        self.assertEqual(kept(5), ['menu bar item "File"', 'button ""', 'text field ""',
                                   'button "Save"', 'button "Open"'])
        self.assertEqual(kept(4), ['menu bar item "File"', 'text field ""', 'button "Save"',
                                   'button "Open"'])
        self.assertEqual(kept(3), ['text field ""', 'button "Save"', 'button "Open"'])
        self.assertEqual(agent.read_screen(result, 3).hidden, 3)


class Writer(unittest.TestCase):
    def test_a_decision_picks_the_field_and_the_writer_words_it(self) -> None:
        class Picks:
            api = "systemone"

            def __init__(self) -> None:
                self.offered: List[Dict[str, str]] = []

            def choose(self, _state: str, _question: str, criteria: Dict[str, str],
                       _images: Any) -> Any:
                self.offered.append(criteria)
                return ("write_1" if len(self.offered) == 1 else "done"), {}

        form = FakeForm()
        picks, writer = Picks(), Scripted('<think>short</think>"Dear Ada, thank you."')
        runner = agent.Agent(form, picks, TARGET, "Write a thank-you note to Ada in Name",
                             "s", writer=writer)  # type: ignore
        self.assertEqual(runner.run()["status"], "done")
        self.assertEqual(form.values["Name"], "Dear Ada, thank you.")
        self.assertIn("write_1", picks.offered[0])
        self.assertEqual(writer.prompts[0][0]["content"], agent.WRITER_PROMPT)
        self.assertTrue(writer.prompts[0][1]["content"].endswith(
            'Write the text to type into: [1] text field "Name"'))
        # With no writer there is nothing to offer for unquoted text.
        self.assertNotIn("write_1", agent.decision_options("t", screen_of(FakeForm())))

    def test_an_empty_draft_sends_nothing(self) -> None:
        class Picks:
            api = "systemone"

            def choose(self, *_: Any) -> Any:
                return "write_1", {}

        form = FakeForm()
        runner = agent.Agent(form, Picks(), TARGET, "t", "s", writer=Scripted("  "))  # type: ignore
        self.assertEqual(runner.run()["status"], "invalid_replies")
        self.assertEqual(form.sent(), set())


class Harness(unittest.TestCase):
    def test_the_decide_slot_returns_the_agents_call(self) -> None:
        form = FakeForm()
        decider = agent.HarnessDecider(Scripted('{"action":"click","id":3}'), [])
        policy = decider.policy(form, dict(TARGET, session="s"), "none")  # type: ignore
        choice = decider.decide(policy.observe(form))  # type: ignore
        assert choice is not None
        self.assertEqual(choice.tool, "click")
        self.assertEqual(
            choice.arguments,
            {"session": "s", "post_action_wait": "none", "element_token": "s1:3"},
        )

    def test_wait_and_done_send_nothing(self) -> None:
        form = FakeForm()
        decider = agent.HarnessDecider(Scripted('{"action":"wait"}', '{"action":"done"}'), [])
        policy = decider.policy(form, dict(TARGET, session="s"), "default")  # type: ignore
        self.assertIsNone(decider.decide(policy.observe(form)))  # type: ignore
        self.assertIsNone(decider.decide(policy.observe(form)))  # type: ignore
        self.assertEqual(decider.stopped, 1)


if __name__ == "__main__":
    unittest.main()
