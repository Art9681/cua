# SPDX-License-Identifier: MIT

"""Offline checks for the agent: no driver, no fixture, no model.

A fake driver plays a two-field form; the model is the bundled stub over
loopback HTTP, or a scripted object where a reply has to be wrong.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent  # noqa: E402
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

    def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append((tool, dict(arguments)))
        if tool == "get_window_state":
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
        self.assertEqual({tool for tool, _ in form.calls}, {"get_window_state"})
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
            ({"confirm": lambda _words: False}, "stopped"),
        ):
            form = FakeForm()
            outcome = self.agent(form, Scripted('{"action":"click","id":3}'), **options).run()
            self.assertEqual(outcome["status"], status)
            self.assertEqual({tool for tool, _ in form.calls}, {"get_window_state"})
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
        outcome = agent.Agent(form, client, TARGET, agent.FORM_TASK, "s").run()  # type: ignore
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
        runner = agent.Agent(form, self.client(stub), TARGET, agent.FORM_TASK, "s")  # type: ignore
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
        self.assertEqual({tool for tool, _ in form.calls}, {"get_window_state"})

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
        self.assertEqual({tool for tool, _ in form.calls}, {"get_window_state"})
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
                             TARGET, agent.FORM_TASK, "s")  # type: ignore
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
