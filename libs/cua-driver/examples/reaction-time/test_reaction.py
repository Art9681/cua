# SPDX-License-Identifier: MIT

"""Offline checks for the reaction-time harness. No desktop, driver or network."""
from __future__ import annotations

import http.server
import json
import os
import threading
import unittest
from unittest import mock

import reaction

MS = 1_000_000


def shown(trial, cell, at_ms):
    return {"event": "shown", "trial": trial, "cell": cell, "t_ns": at_ms * MS}


def click(trial, cell, at_ms, hit=True):
    return {"event": "click", "trial": trial, "cell": cell, "hit": hit, "t_ns": at_ms * MS}


def attempt(obs_start, obs_end, act_start, act_end, route="accessibility"):
    return {
        "obs_start": obs_start * MS, "obs_end": None if obs_end is None else obs_end * MS,
        "act_start": act_start * MS, "act_end": act_end * MS, "ok": True, "route": route,
    }


NO_STATS = {"polls_ns": [], "decisions_ns": [], "observe_errors": 0}


class Scoring(unittest.TestCase):
    def test_reaction_time_is_the_fixtures_and_the_attempt_only_splits_it(self):
        events = [shown(0, 3, 1000), click(0, 3, 1400)]
        # Saw it 30 ms after it appeared, decided for 200 ms, the click landed
        # 100 ms into the call and the call returned 50 ms after that.
        rows = reaction.pair_trials(events, [attempt(1010, 1030, 1230, 1450)])
        self.assertEqual(rows[0]["reaction_ms"], 400.0)
        self.assertEqual(rows[0]["perceive_ms"], 30.0)
        self.assertEqual(rows[0]["decide_ms"], 200.0)
        self.assertEqual(rows[0]["act_to_hit_ms"], 170.0)
        self.assertEqual(rows[0]["return_tail_ms"], 50.0)
        self.assertEqual(
            rows[0]["perceive_ms"] + rows[0]["decide_ms"] + rows[0]["act_to_hit_ms"],
            rows[0]["reaction_ms"],
        )

    def test_a_hit_with_no_attempt_still_has_its_reaction_time(self):
        rows = reaction.pair_trials([shown(0, 1, 100), click(0, 1, 350)], [])
        self.assertEqual(rows[0]["reaction_ms"], 250.0)
        self.assertIsNone(rows[0]["perceive_ms"])

    def test_the_owner_is_the_attempt_in_flight_not_an_earlier_one(self):
        events = [shown(0, 1, 100), click(0, 1, 200), shown(1, 2, 1000), click(1, 2, 1300)]
        attempts = [attempt(110, 120, 120, 250), attempt(1010, 1020, 1020, 1350)]
        rows = reaction.pair_trials(events, attempts)
        self.assertEqual(rows[1]["perceive_ms"], 20.0)
        self.assertEqual(rows[1]["act_to_hit_ms"], 280.0)

    def test_a_driver_side_wait_reports_no_caller_stages(self):
        # The run_steps call began before the target appeared.
        rows = reaction.pair_trials(
            [shown(0, 1, 1000), click(0, 1, 1120)], [attempt(400, None, 400, 1180, "run_steps")]
        )
        self.assertEqual(rows[0]["reaction_ms"], 120.0)
        self.assertEqual(rows[0]["return_tail_ms"], 60.0)
        self.assertIsNone(rows[0]["perceive_ms"])
        self.assertIsNone(rows[0]["act_to_hit_ms"])

    def test_summary_drops_warmup_and_counts_timeouts_and_false_clicks(self):
        events = [
            shown(0, 0, 0), click(0, 0, 900),            # warm-up, slow: left out
            click(-1, 5, 950, hit=False),                # between trials: counted
            shown(1, 1, 1000), click(1, 1, 1200),
            shown(2, 2, 2000), click(2, 7, 2100, hit=False), click(2, 2, 2400),
            shown(3, 3, 3000), {"event": "timeout", "trial": 3, "cell": 3, "t_ns": 6000 * MS},
            shown(4, 4, 7000),                           # still open at the end: left out
        ]
        trials = reaction.pair_trials(events, [])
        summary = reaction.summarize(trials, events, NO_STATS, warmup=1)
        self.assertEqual((summary["trials"], summary["hits"], summary["timeouts"]), (3, 2, 1))
        self.assertEqual(summary["false_clicks"], 2)
        self.assertEqual(summary["reaction_ms"]["min"], 200.0)
        self.assertEqual(summary["reaction_ms"]["max"], 400.0)
        self.assertEqual(summary["reaction_ms"]["p50"], 300.0)
        # Two hits between the first measured target (1.0 s) and the last hit (2.4 s).
        self.assertEqual(summary["hits_per_second"], round(2 / 1.4, 2))

    def test_summary_of_no_hits_is_empty_not_an_error(self):
        events = [shown(0, 0, 0), {"event": "timeout", "trial": 0, "cell": 0, "t_ns": 3000 * MS}]
        summary = reaction.summarize(reaction.pair_trials(events, []), events, NO_STATS, warmup=0)
        self.assertEqual((summary["hits"], summary["timeouts"]), (0, 1))
        self.assertIsNone(summary["reaction_ms"]["p50"])
        self.assertIsNone(summary["hits_per_second"])

    def test_percentile_interpolates(self):
        self.assertEqual(reaction.percentile([10, 20, 30, 40], 0.5), 25.0)
        self.assertEqual(reaction.percentile([10, 20, 30, 40], 0.9), 37.0)
        self.assertEqual(reaction.percentile([7], 0.9), 7.0)
        self.assertIsNone(reaction.percentile([], 0.5))


class Observing(unittest.TestCase):
    ELEMENTS = [
        {"role": "AXWindow", "label": "Reaction fixture", "element_token": "s00000001:0"},
        {"role": "AXButton", "label": "A1", "automation_id": "cell-0",
         "element_index": 1, "element_token": "s00000001:1"},
        {"role": "AXButton", "label": "GO", "automation_id": "cell-1",
         "element_index": 2, "element_token": "s00000001:2"},
        {"role": "AXStaticText", "label": "GO", "element_token": "s00000001:3"},
    ]

    def test_only_buttons_become_candidates_and_carry_their_token(self):
        found = reaction.button_candidates(self.ELEMENTS, {"post_action_wait": "none"})
        self.assertEqual([(c.id, c.label) for c in found], [("cell-0", "A1"), ("cell-1", "GO")])
        self.assertEqual(
            found[1].arguments, {"post_action_wait": "none", "element_token": "s00000001:2"}
        )

    def test_reflex_takes_the_target_and_nothing_else(self):
        found = reaction.button_candidates(self.ELEMENTS, {})
        decider = reaction.ReflexDecider()
        self.assertEqual(decider.decide(reaction.Observation(1, found)).id, "cell-1")
        self.assertIsNone(decider.decide(reaction.Observation(2, found[:1])))

    def test_magenta_target_is_found_at_its_centre(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        image = Image.new("RGB", (200, 100), (40, 43, 48))
        self.assertIsNone(reaction.find_target_center(image))
        image.paste((255, 0, 255), (120, 20, 160, 60))
        self.assertEqual(reaction.find_target_center(image), (140.0, 40.0))
        # A couple of stray pixels are not a target.
        speck = Image.new("RGB", (200, 100), (40, 43, 48))
        speck.paste((255, 0, 255), (5, 5, 7, 7))
        self.assertIsNone(reaction.find_target_center(speck))


class Loop(unittest.TestCase):
    def test_decides_once_per_view_change_and_survives_one_failed_read(self):
        candidates = reaction.button_candidates(Observing.ELEMENTS, {})
        idle = reaction.Observation("idle", candidates[:1])
        target = reaction.Observation("target", candidates)
        script = [idle, idle, reaction.DriverError("capture failed"), target, target, idle]

        class Fixture:
            done = threading.Event()
            proc = mock.Mock(poll=mock.Mock(return_value=None))

        class Policy:
            def observe(self, _driver):
                step = script.pop(0)
                if not script:
                    Fixture.done.set()
                if isinstance(step, Exception):
                    raise step
                return step

        decisions = []

        class Decider(reaction.ReflexDecider):
            def decide(self, observation):
                decisions.append(observation.signature)
                return super().decide(observation)

        driver = mock.Mock()
        driver.call.return_value = {"structuredContent": {"route": "accessibility"}}
        attempts, stats = reaction.run_polling(Policy(), Decider(), driver, Fixture())

        self.assertEqual(decisions, ["idle", "target", "idle"])
        driver.call.assert_called_once_with("click", {"element_token": "s00000001:2"})
        self.assertEqual(len(attempts), 1)
        self.assertEqual(stats["observe_errors"], 1)
        self.assertEqual(len(stats["polls_ns"]), 5)


class Choosing(unittest.TestCase):
    def test_reply_parsing_accepts_one_option_number_only(self):
        self.assertEqual(reaction.parse_choice("3", 5), 2)
        self.assertEqual(reaction.parse_choice(" 12.\n", 12), 11)
        self.assertEqual(reaction.parse_choice("Option 2", 5), 1)
        for refused in ("0", "6", "-1", "none", "", None):
            self.assertIsNone(reaction.parse_choice(refused, 5), refused)

    def test_prompt_lists_labels_and_nothing_executable(self):
        found = reaction.button_candidates(Observing.ELEMENTS, {})
        prompt = reaction.choice_prompt(found)
        self.assertIn('1. button "A1"\n2. button "GO"', prompt)
        self.assertNotIn("s00000001", prompt)
        self.assertNotIn("cell-", prompt)

    def test_a_key_is_not_sent_in_the_clear_to_another_host(self):
        with mock.patch.dict(os.environ, {"REACTION_TEST_KEY": "secret"}):
            with self.assertRaises(SystemExit):
                reaction.ModelDecider("http://example.test/v1", "m", "REACTION_TEST_KEY", {}, 8)
        with self.assertRaises(SystemExit):
            reaction.ModelDecider("http://127.0.0.1:1/v1", "m", "REACTION_TEST_KEY_UNSET", {}, 8)

    def test_round_trip_against_a_local_endpoint(self):
        replies = ["2", "0", "banana"]
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, self.headers.get("Authorization"), body))
                payload = json.dumps(
                    {"choices": [{"message": {"content": replies[len(seen) - 1]}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        found = reaction.button_candidates(Observing.ELEMENTS, {})
        observation = reaction.Observation("target", found)
        with mock.patch.dict(os.environ, {"REACTION_TEST_KEY": "secret"}):
            decider = reaction.ModelDecider(
                f"http://127.0.0.1:{server.server_port}/v1", "qwen", "REACTION_TEST_KEY",
                {"chat_template_kwargs": {"enable_thinking": False}}, 8,
            )
        self.addCleanup(decider.close)
        self.assertEqual(decider.decide(observation).id, "cell-1")
        self.assertIsNone(decider.decide(observation))   # "0": nothing fits
        self.assertEqual(decider.invalid, 0)
        self.assertIsNone(decider.decide(observation))   # not a number
        self.assertEqual(decider.invalid, 1)
        # No candidates: no request at all.
        self.assertIsNone(decider.decide(reaction.Observation(None, [])))
        self.assertEqual(len(seen), 3)

        path, authorization, body = seen[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(authorization, "Bearer secret")
        self.assertEqual(body["model"], "qwen")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIn('2. button "GO"', body["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
