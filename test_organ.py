#!/usr/bin/env python3
"""Tests for organ-claude-service.

Runnable two ways:
  * ``python test_organ.py``      — stdlib unittest, zero deps (CI conformance).
  * ``pytest test_organ.py``      — same tests under pytest.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest

from organ import (
    decide,
    detect_skip_phrase,
    _normalise,
    validate_question,
    select_fallback,
    build_user_message,
    _VALID_QTYPES,
    SUMMARY_FAILURE_SENTINEL,
)


# ---------------------------------------------------------------------------
# Contract-level shape
# ---------------------------------------------------------------------------
class TestContract(unittest.TestCase):
    def _assert_envelope(self, res):
        self.assertEqual(set(res.keys()), {"output", "rationale", "self_metric"})
        self.assertIsInstance(res["rationale"], str)
        self.assertTrue(res["rationale"])
        self.assertIn("confidence", res["self_metric"])
        self.assertTrue(0.0 <= res["self_metric"]["confidence"] <= 1.0)

    def test_all_ops_emit_valid_envelope(self):
        cases = [
            {"op": "detect_skip", "answer_text": "idk"},
            {"op": "validate_question", "data": {"question": "x"}, "history_len": 5},
            {"op": "select_fallback", "history_len": 0, "bank": [["q", "process", "locate"]]},
            {"op": "build_user_message", "job_role": "ops", "business_function": "logistics"},
        ]
        for st in cases:
            with self.subTest(op=st["op"]):
                self._assert_envelope(decide(st, {}))

    def test_signature(self):
        import inspect
        params = list(inspect.signature(decide).parameters.keys())
        self.assertEqual(params[:2], ["state", "context"])

    def test_context_absent_ok(self):
        # decide must work with context entirely absent.
        res = decide({"op": "detect_skip", "answer_text": "no idea"})
        self.assertTrue(res["output"]["is_skip"])

    def test_failsafe_on_garbage(self):
        for bad in [{}, None, "x", 123, [], {"op": "nope"}]:
            res = decide(bad, {})
            self.assertIsNone(res["output"])
            self.assertEqual(res["self_metric"]["confidence"], 0.0)


# ---------------------------------------------------------------------------
# op="detect_skip"
# ---------------------------------------------------------------------------
class TestDetectSkip(unittest.TestCase):
    def test_exact_phrases(self):
        for t in ["I don't know", "idk", "n/a", "dunno", "SKIP", "Pass", "no idea"]:
            with self.subTest(t=t):
                is_skip, _ = detect_skip_phrase(t)
                self.assertTrue(is_skip, t)

    def test_punctuation_tolerant(self):
        self.assertTrue(detect_skip_phrase("I don't know...")[0])
        self.assertTrue(detect_skip_phrase("dunno!")[0])
        self.assertTrue(detect_skip_phrase("IDK??")[0])

    def test_unlisted_variant_not_matched(self):
        # "i dunno" is NOT in _SKIP_PHRASES (only bare "dunno" is), and no
        # phrase is a prefix of it — faithful to the source phrase list.
        self.assertFalse(detect_skip_phrase("i dunno!")[0])

    def test_short_prefix_match(self):
        is_skip, phrase = detect_skip_phrase("I don't know, sorry")
        self.assertTrue(is_skip)
        self.assertEqual(phrase, "i don't know")

    def test_long_answer_is_real(self):
        # A long answer that begins with a skip phrase but continues with real
        # content is NOT a skip (> 40 chars).
        long = "I don't know exactly but the rota is owned by Tracy in dispatch"
        self.assertFalse(detect_skip_phrase(long)[0])

    def test_contains_phrase_midsentence_is_real(self):
        self.assertFalse(detect_skip_phrase("The thing is I don't know who owns it but it matters")[0])

    def test_empty_is_not_skip(self):
        for t in ["", "   ", None, "!!!"]:
            self.assertFalse(detect_skip_phrase(t)[0], repr(t))

    def test_word_boundary_no_false_positive(self):
        # "dontknowledge" must not match "dont know".
        self.assertFalse(detect_skip_phrase("dontknowledge")[0])

    def test_normalise(self):
        self.assertEqual(_normalise("  I DON'T know!! "), "i don't know")
        self.assertEqual(_normalise("N/A"), "n a")

    def test_op_output_fields(self):
        res = decide({"op": "detect_skip", "answer_text": "not sure"}, {})
        self.assertTrue(res["output"]["is_skip"])
        self.assertEqual(res["output"]["matched_phrase"], "not sure")
        self.assertEqual(res["output"]["normalised"], "not sure")

    def test_op_decision_paths(self):
        self.assertEqual(decide({"op": "detect_skip", "answer_text": "idk"}, {})
                         ["self_metric"]["decision_path"], "exact_match")
        self.assertEqual(decide({"op": "detect_skip", "answer_text": "idk for sure thing"}, {})
                         ["self_metric"]["decision_path"], "short_prefix_match")
        self.assertEqual(decide({"op": "detect_skip", "answer_text": ""}, {})
                         ["self_metric"]["decision_path"], "empty")


# ---------------------------------------------------------------------------
# op="validate_question"
# ---------------------------------------------------------------------------
class TestValidateQuestion(unittest.TestCase):
    def test_defaults_filled(self):
        data, _ = validate_question({"question": "Q?"}, history_len=5, min_q=8, max_q=20)
        self.assertEqual(data["theme"], "process")
        self.assertEqual(data["probe_type"], "locate")
        self.assertEqual(data["last_answer_depth"], 0)
        self.assertFalse(data["used_fallback"])

    def test_unknown_qtype_to_open_text(self):
        data, paths = validate_question(
            {"question": "Q?", "qtype": "weird"}, history_len=5, min_q=8, max_q=20
        )
        self.assertEqual(data["qtype"], "open_text")
        self.assertIn("qtype_unknown_to_open_text", paths)

    def test_early_force_open_text(self):
        data, paths = validate_question(
            {"question": "Q?", "qtype": "scale_1_5"}, history_len=1, min_q=8, max_q=20
        )
        self.assertEqual(data["qtype"], "open_text")
        self.assertIsNone(data["options"])
        self.assertFalse(data["allow_other"])
        self.assertIn("early_force_open_text", paths)

    def test_scale_valid_kept(self):
        opts = [{"value": str(i), "label": f"L{i}"} for i in range(1, 6)]
        data, paths = validate_question(
            {"question": "Q?", "qtype": "scale_1_5", "options": opts},
            history_len=5, min_q=8, max_q=20,
        )
        self.assertEqual(data["qtype"], "scale_1_5")
        self.assertNotIn("scale_1_5_malformed_downgrade", paths)

    def test_scale_malformed_downgraded(self):
        data, paths = validate_question(
            {"question": "Q?", "qtype": "scale_1_5", "options": [{"value": "1"}]},
            history_len=5, min_q=8, max_q=20,
        )
        self.assertEqual(data["qtype"], "open_text")
        self.assertIn("scale_1_5_malformed_downgrade", paths)

    def test_name_capture_options_cleared(self):
        data, _ = validate_question(
            {"question": "Who?", "qtype": "name_capture", "options": [1, 2]},
            history_len=5, min_q=8, max_q=20,
        )
        self.assertEqual(data["qtype"], "name_capture")
        self.assertIsNone(data["options"])

    def test_should_end_clamped_below_min(self):
        data, paths = validate_question(
            {"question": "Q?", "should_end": True}, history_len=3, min_q=8, max_q=20
        )
        self.assertFalse(data["should_end"])
        self.assertIn("should_end_clamped_below_min", paths)

    def test_should_end_forced_at_max(self):
        data, paths = validate_question(
            {"question": "Q?", "should_end": False}, history_len=20, min_q=8, max_q=20
        )
        self.assertTrue(data["should_end"])
        self.assertIn("should_end_forced_at_max", paths)

    def test_input_not_mutated(self):
        original = {"question": "Q?", "qtype": "weird"}
        validate_question(original, history_len=5, min_q=8, max_q=20)
        self.assertEqual(original, {"question": "Q?", "qtype": "weird"})

    def test_op_uses_context_caps(self):
        # min/max come from context; default to 8/20 when absent.
        res = decide(
            {"op": "validate_question", "data": {"question": "Q?", "should_end": True}, "history_len": 5},
            {},
        )
        self.assertFalse(res["output"]["should_end"])  # 5 < default min 8
        res2 = decide(
            {"op": "validate_question", "data": {"question": "Q?", "should_end": True}, "history_len": 5},
            {"min_questions": 4, "max_questions": 10},
        )
        self.assertTrue(res2["output"]["should_end"])  # 5 >= min 4, not clamped

    def test_op_no_data(self):
        res = decide({"op": "validate_question", "history_len": 5}, {})
        self.assertIsNone(res["output"])
        self.assertEqual(res["self_metric"]["confidence"], 0.0)

    def test_all_valid_qtypes_pass(self):
        for qt in _VALID_QTYPES:
            data, paths = validate_question(
                {"question": "Q?", "qtype": qt}, history_len=6, min_q=8, max_q=20
            )
            # scale_1_5 with no valid options downgrades; others keep their type.
            if qt == "scale_1_5":
                self.assertEqual(data["qtype"], "open_text")
            else:
                self.assertEqual(data["qtype"], qt)


# ---------------------------------------------------------------------------
# op="select_fallback"
# ---------------------------------------------------------------------------
class TestSelectFallback(unittest.TestCase):
    BANK = [
        ["What process?", "process", "locate"],
        ["Where is the data?", "data_location", "locate"],
        ["What hurts?", "pain_point", "impact"],
    ]

    def test_index_by_history(self):
        fb = select_fallback(0, self.BANK)
        self.assertEqual(fb["question"], "What process?")
        self.assertEqual(fb["theme"], "process")
        self.assertTrue(fb["used_fallback"])

    def test_index_clamped_to_last(self):
        fb = select_fallback(99, self.BANK)
        self.assertEqual(fb["question"], "What hurts?")

    def test_should_end_when_bank_exhausted(self):
        self.assertFalse(select_fallback(0, self.BANK)["should_end"])
        self.assertTrue(select_fallback(3, self.BANK)["should_end"])

    def test_empty_bank_none(self):
        self.assertIsNone(select_fallback(0, []))

    def test_op_empty_bank_failsafe(self):
        res = decide({"op": "select_fallback", "history_len": 0, "bank": []}, {})
        self.assertIsNone(res["output"])
        self.assertEqual(res["self_metric"]["confidence"], 0.0)

    def test_op_selected_index(self):
        res = decide({"op": "select_fallback", "history_len": 1, "bank": self.BANK}, {})
        self.assertEqual(res["self_metric"]["selected_index"], 1)
        self.assertEqual(res["output"]["theme"], "data_location")


# ---------------------------------------------------------------------------
# op="build_user_message"
# ---------------------------------------------------------------------------
class TestBuildUserMessage(unittest.TestCase):
    def test_bare_message(self):
        msg = build_user_message({"job_role": "Ops Manager", "business_function": "Dispatch"})
        self.assertIn("Interviewee job role: Ops Manager", msg)
        self.assertIn("Business function: Dispatch", msg)
        self.assertIn("(no prior questions", msg)
        self.assertIn("Return the next question as strict JSON", msg)

    def test_opening_block(self):
        msg = build_user_message({
            "job_role": "X", "business_function": "Y",
            "opening_idea": "Automate the rota",
        })
        self.assertIn("magic", msg)
        self.assertIn("Automate the rota", msg)

    def test_memory_block(self):
        msg = build_user_message({
            "job_role": "X", "business_function": "Y",
            "org_memory": [{"fact": "Rota owned by Tracy", "theme": "process",
                            "source_user": "Bob", "source_role": "Dispatcher",
                            "numbers": "3 shifts"}],
        })
        self.assertIn("ORGANISATIONAL MEMORY", msg)
        self.assertIn("Rota owned by Tracy", msg)
        self.assertIn("[3 shifts]", msg)
        self.assertIn("from Bob (Dispatcher)", msg)

    def test_skipped_block(self):
        msg = build_user_message({
            "job_role": "X", "business_function": "Y",
            "skipped_themes": ["risk_safety"],
        })
        self.assertIn("DO NOT ASK ABOUT THESE", msg)
        self.assertIn("risk_safety", msg)

    def test_validation_block(self):
        msg = build_user_message({
            "job_role": "X", "business_function": "Y",
            "data_validations": [{"severity": "high", "claim": "10/day",
                                  "data_shows": "40/day", "source": "WMS"}],
        })
        self.assertIn("DATA VALIDATION FLAGS", msg)
        self.assertIn("[HIGH]", msg)
        self.assertIn("(source: WMS)", msg)

    def test_pattern_block(self):
        msg = build_user_message({
            "job_role": "X", "business_function": "Y",
            "pattern_sentences": ["Most ports under-staff nights"],
        })
        self.assertIn("CROSS-INDUSTRY PATTERNS", msg)
        self.assertIn("Most ports under-staff nights", msg)

    def test_history_formatting(self):
        msg = build_user_message({
            "job_role": "X", "business_function": "Y",
            "history": [["First Q?", "First A"], ["Second Q?", None]],
        })
        self.assertIn("Q1: First Q?", msg)
        self.assertIn("A1: First A", msg)
        self.assertIn("A2: (no answer yet)", msg)

    def test_op_blocks_present(self):
        res = decide({
            "op": "build_user_message", "job_role": "X", "business_function": "Y",
            "opening_idea": "an idea", "org_memory": [{"fact": "f"}],
        }, {})
        self.assertTrue(res["output"]["blocks_present"]["opening"])
        self.assertTrue(res["output"]["blocks_present"]["memory"])
        self.assertFalse(res["output"]["blocks_present"]["pattern"])


class TestMisc(unittest.TestCase):
    def test_summary_sentinel_constant(self):
        self.assertEqual(
            SUMMARY_FAILURE_SENTINEL, "Summary could not be generated automatically"
        )


# ---------------------------------------------------------------------------
# Connection-standard ports (ports.json) conformance
# ---------------------------------------------------------------------------

class TestPorts(unittest.TestCase):
    """Pin the connection-standard ports contract.

    Mirrors check_ports.py at the unit level and also runs the standalone
    checker as a subprocess so the conformance gate is exercised under both
    ``python test_organ.py`` and ``pytest``.
    """

    HERE = os.path.dirname(os.path.abspath(__file__))

    def _load(self, name):
        with open(os.path.join(self.HERE, name)) as fh:
            return json.load(fh)

    def test_ports_and_types_parse(self):
        ports = self._load("ports.json")
        types = self._load("types.json")
        self.assertIsInstance(ports.get("inputs"), list)
        self.assertIsInstance(ports.get("outputs"), list)
        self.assertIsInstance(types.get("types"), dict)
        self.assertTrue(types["types"])

    def test_every_port_type_in_vocabulary(self):
        ports = self._load("ports.json")
        vocab = set(self._load("types.json")["types"].keys())
        for spec in ports["inputs"] + ports["outputs"]:
            self.assertIn(spec["type"], vocab, spec)

    def test_inputs_have_required_flag(self):
        ports = self._load("ports.json")
        for spec in ports["inputs"]:
            self.assertIn("required", spec, spec)
            self.assertIsInstance(spec["required"], bool, spec)
        # 'op' is the sole always-required discriminator.
        required = {s["name"] for s in ports["inputs"] if s["required"]}
        self.assertEqual(required, {"op"})

    def test_declared_inputs_are_read_by_decide(self):
        with open(os.path.join(self.HERE, "organ.py")) as fh:
            source = fh.read()
        for spec in self._load("ports.json")["inputs"]:
            pat = re.compile(
                r"""state\.get\(\s*['"]""" + re.escape(spec["name"]) + r"""['"]"""
            )
            self.assertRegex(source, pat, f"input {spec['name']!r} never read")

    def test_declared_outputs_match_union_of_ops(self):
        declared = {s["name"] for s in self._load("ports.json")["outputs"]}
        observed = set()
        sdir = os.path.join(self.HERE, "samples")
        for fname in sorted(os.listdir(sdir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(sdir, fname)) as fh:
                payload = json.load(fh)
            out = decide(payload.get("state"), payload.get("context")).get("output")
            self.assertIsInstance(out, dict, fname)
            self.assertTrue(set(out.keys()) <= declared, f"{fname}: {set(out) - declared}")
            observed |= set(out.keys())
        self.assertEqual(observed, declared)

    def test_check_ports_script_passes(self):
        result = subprocess.run(
            [sys.executable, os.path.join(self.HERE, "check_ports.py")],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
