#!/usr/bin/env python3
"""
Claude-Service Organ — extracted decision logic from discovery-engine.

A pure decider for the dynamic-interview engine in discovery-engine's
``app/services/claude_service.py``. That module is the heart of the discovery
interview: it asks Claude for the next contextual question, assembles the
prompt from organisational memory / skipped-themes / data-validation flags,
guards the model's reply against a stable schema, detects "I don't know"
non-answers at the application layer, and falls back to a theme-pack question
bank when Claude is unreachable.

The IMPURE parts stay in the spine (Flask / OpenRouter / theme packs):
  * the actual ``run_chat`` / ``get_client`` AI call;
  * resolving the system prompt from theme packs / ``flask.g`` / env vars;
  * reading ``current_app.config`` (``INTERVIEW_MIN_QUESTIONS`` /
    ``INTERVIEW_MAX_QUESTIONS``) — the relevant values are *handed* to the
    organ in ``context``;
  * the cost-tracking ``record_api_call`` write.

The organ extracts the genuinely-pure decisions, dispatched on ``state.op``:

  * ``op="detect_skip"``       — the Day-12 "I don't know" escape-hatch detector
                                 (``detect_skip_phrase`` / ``_normalise``).
  * ``op="validate_question"`` — the post-call schema guard: default-fill,
                                 qtype coercion, ``scale_1_5`` validation,
                                 force-open_text for the opening turns, and the
                                 min/max ``should_end`` clamp (lines 733-810 of
                                 the source).
  * ``op="select_fallback"``   — pick the fallback-bank question by history
                                 length (``_fallback_question``).
  * ``op="build_user_message"``— assemble the Claude user message from the
                                 handed-in prompt blocks (memory / data /
                                 validation / pattern / opening / skipped /
                                 history) exactly as ``next_question`` does.

Contract (see CONTRACT.md):

  INPUT: { "state": { "op": "...", ... }, "context": { ... } }
  OUTPUT: { "output": {...}, "rationale": "<str>", "self_metric": {"confidence": float, ...} }

The organ is pure: all inputs via JSON, no Flask/DB/env/clock/network access in
``decide()``, deterministic, and fail-safe (an unknown / malformed op yields a
conservative no-op result, never a confident wrong answer). Stdlib-only.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Optional


# ---------------------------------------------------------------------------
# Constants — mirrored verbatim from app/services/claude_service.py.
# ---------------------------------------------------------------------------

# Prefix of the sentinel summarise() returns when the AI call fails.
SUMMARY_FAILURE_SENTINEL = "Summary could not be generated automatically"

# Day-12 (B.2) "I don't know" escape-hatch phrases. Matching is
# whitespace-normalised and case-insensitive (see _normalise).
_SKIP_PHRASES = frozenset(
    {
        "i dont know",
        "i don't know",
        "dont know",
        "don't know",
        "no idea",
        "not sure",
        "not a clue",
        "no clue",
        "dunno",
        "idk",
        "skip",
        "skip this",
        "skip this question",
        "pass",
        "next question",
        "cant answer",
        "can't answer",
        "couldnt say",
        "couldn't say",
        "beats me",
        "search me",
        "n/a",
        "n a",
        "na",
    }
)

# The five question types the interview UI knows how to render.
_VALID_QTYPES = {
    "open_text",
    "single_choice",
    "multi_choice",
    "scale_1_5",
    "name_capture",
}

# Config defaults — mirror current_app.config.get(...) fallbacks.
_DEFAULT_MIN_QUESTIONS = 8
_DEFAULT_MAX_QUESTIONS = 20

_VALID_OPS = {
    "detect_skip",
    "validate_question",
    "select_fallback",
    "build_user_message",
}


# ---------------------------------------------------------------------------
# op="detect_skip" — the Day-12 "I don't know" detector.
# ---------------------------------------------------------------------------

def _normalise(raw: Optional[str]) -> str:
    """Lowercase + strip punctuation + collapse whitespace.

    Keeps the detector tolerant of casual typing ("I dunno!",
    "i don't know...", "idk") without needing a regex per phrase. Mirrors
    ``claude_service._normalise`` exactly — apostrophes are preserved so the
    "don't know" variants still match.
    """
    s = (raw or "").strip().lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def detect_skip_phrase(answer_text: Optional[str]) -> tuple[bool, Optional[str]]:
    """Return ``(is_skip, matched_phrase)`` for *answer_text*.

    Mirrors ``claude_service.detect_skip_phrase``:
      * empty / whitespace-only → ``(False, None)``;
      * exact normalised match against ``_SKIP_PHRASES`` → ``(True, phrase)``;
      * normalised answer ``<= 40`` chars AND *starts with* a skip phrase
        (word boundary required) → ``(True, phrase)``;
      * otherwise → ``(False, None)``. A paragraph that merely *contains*
        "I don't know" somewhere inside is a real answer.
    """
    norm = _normalise(answer_text)
    if not norm:
        return (False, None)
    if norm in _SKIP_PHRASES:
        return (True, norm)
    if len(norm) <= 40:
        for phrase in _SKIP_PHRASES:
            if norm == phrase or norm.startswith(phrase + " "):
                return (True, phrase)
    return (False, None)


def _op_detect_skip(state: dict) -> dict:
    answer = state.get("answer_text")
    is_skip, phrase = detect_skip_phrase(answer)
    norm = _normalise(answer)
    if is_skip:
        rationale = (
            f"Answer normalises to {norm!r} which matches skip phrase {phrase!r} "
            "— treat as an 'I don't know' non-answer (store skipped, advance theme)."
        )
        path = "exact_match" if norm == phrase else "short_prefix_match"
    else:
        if not norm:
            rationale = "Answer is empty after normalisation — not a skip (UI rejects empties on open_text)."
            path = "empty"
        elif len(norm) > 40:
            rationale = (
                f"Answer is {len(norm)} chars (> 40) — too long to be a non-answer; "
                "treated as a real answer even if it contains a skip phrase."
            )
            path = "too_long"
        else:
            rationale = f"Answer {norm!r} matches no skip phrase — real answer."
            path = "no_match"
    return {
        "output": {"is_skip": is_skip, "matched_phrase": phrase, "normalised": norm},
        "rationale": rationale,
        "self_metric": {"confidence": 1.0, "decision_path": path},
    }


# ---------------------------------------------------------------------------
# op="validate_question" — post-call schema guard (claude_service lines 733-810).
# ---------------------------------------------------------------------------

def _coerce_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def validate_question(data: dict, history_len: int, min_q: int, max_q: int) -> tuple[dict, list]:
    """Apply the post-response schema guard to a Claude question dict.

    Returns ``(validated_data, decision_paths)``. Faithful to the source's
    setdefault chain, qtype coercion, ``scale_1_5`` validation, the
    "force open_text for the first three turns" rule, and the min/max
    ``should_end`` clamp. ``data`` is copied — the input is never mutated.
    """
    data = dict(data or {})
    paths: list = []

    # Schema guards / defaults.
    data.setdefault("theme", "process")
    data.setdefault("probe_type", "locate")
    data.setdefault("rationale", "")
    data.setdefault("last_answer_depth", 0)
    data.setdefault("should_end", False)
    data["used_fallback"] = False

    # qtype coercion — unknown types fall back to open_text.
    qtype = data.get("qtype") or "open_text"
    if qtype not in _VALID_QTYPES:
        paths.append("qtype_unknown_to_open_text")
        qtype = "open_text"
    data["qtype"] = qtype

    # Force open_text for the first three questions.
    if history_len < 3:
        paths.append("early_force_open_text")
        data["qtype"] = "open_text"
        data["options"] = None
        data["allow_other"] = False
    else:
        if data["qtype"] == "open_text":
            data["options"] = None
            data["allow_other"] = False
        elif data["qtype"] == "name_capture":
            data["options"] = None
            data["allow_other"] = False
        else:
            data.setdefault("options", [])
            data.setdefault("allow_other", False)
            # scale_1_5 MUST have 5 options with values "1".."5".
            if data["qtype"] == "scale_1_5":
                opts = data.get("options") or []
                if len(opts) != 5 or any(
                    str((o or {}).get("value")) != str(i)
                    for i, o in enumerate(opts, start=1)
                ):
                    paths.append("scale_1_5_malformed_downgrade")
                    data["qtype"] = "open_text"
                    data["options"] = None
                    data["allow_other"] = False

    # Never end before the minimum question cap.
    if history_len < min_q:
        if data.get("should_end"):
            paths.append("should_end_clamped_below_min")
        data["should_end"] = False

    # Force-end at the hard cap.
    if history_len >= max_q:
        if not data.get("should_end"):
            paths.append("should_end_forced_at_max")
        data["should_end"] = True

    return data, paths


def _op_validate_question(state: dict, context: Optional[dict]) -> dict:
    context = context or {}
    data = state.get("data")
    if not isinstance(data, dict):
        return {
            "output": None,
            "rationale": "state.data must be the Claude question dict; got "
            f"{type(data).__name__}. Nothing to validate.",
            "self_metric": {"confidence": 0.0, "decision_path": "no_data"},
        }
    history_len = _coerce_int(state.get("history_len"), 0)
    min_q = _coerce_int(context.get("min_questions"), _DEFAULT_MIN_QUESTIONS)
    max_q = _coerce_int(context.get("max_questions"), _DEFAULT_MAX_QUESTIONS)

    validated, paths = validate_question(data, history_len, min_q, max_q)

    bits = [f"history_len={history_len}", f"qtype={validated['qtype']}",
            f"should_end={validated['should_end']}"]
    if paths:
        bits.append("guards=" + ",".join(paths))
    rationale = "Question validated: " + "; ".join(bits) + "."
    return {
        "output": {
            "question": validated,
            "qtype": validated["qtype"],
            "should_end": bool(validated["should_end"]),
            "guards_applied": paths,
        },
        "rationale": rationale,
        "self_metric": {
            "confidence": 1.0,
            "decision_path": "+".join(paths) if paths else "clean",
            "guard_count": len(paths),
        },
    }


# ---------------------------------------------------------------------------
# op="select_fallback" — pick a fallback-bank question (claude_service
# _fallback_question / _get_fallback_bank).
# ---------------------------------------------------------------------------

def select_fallback(history_len: int, bank: list) -> Optional[dict]:
    """Mirror ``_fallback_question``: index the bank by history length,
    clamped to the last entry, and build the fallback question dict.

    ``bank`` is a list of ``[question, theme, probe_type]`` triples (the theme
    pack's ``fallback_questions``). Returns ``None`` if the bank is empty.
    """
    if not bank:
        return None
    idx = min(history_len, len(bank) - 1)
    entry = bank[idx]
    q = entry[0] if len(entry) > 0 else ""
    theme = entry[1] if len(entry) > 1 else "process"
    probe = entry[2] if len(entry) > 2 else "locate"
    return {
        "question": q,
        "theme": theme,
        "probe_type": probe,
        "rationale": "Fallback question — Claude API was unreachable.",
        "last_answer_depth": 0,
        "should_end": history_len >= len(bank),
        # next_question stamps these on the fallback path; included so the
        # organ models the complete fallback decision.
        "used_fallback": True,
    }


def _op_select_fallback(state: dict) -> dict:
    history_len = _coerce_int(state.get("history_len"), 0)
    bank = state.get("bank")
    if not isinstance(bank, list) or not bank:
        return {
            "output": None,
            "rationale": "Fallback bank is empty or not a list — caller must "
            "fall back to ThemePack.fallback_questions.",
            "self_metric": {"confidence": 0.0, "decision_path": "empty_bank"},
        }
    fb = select_fallback(history_len, bank)
    idx = min(history_len, len(bank) - 1)
    rationale = (
        f"Fallback bank has {len(bank)} questions; history_len={history_len} → "
        f"index {idx}; should_end={fb['should_end']}."
    )
    return {
        "output": fb,
        "rationale": rationale,
        "self_metric": {
            "confidence": 1.0,
            "decision_path": "exhausted_bank" if fb["should_end"] else "in_bank",
            "selected_index": idx,
        },
    }


# ---------------------------------------------------------------------------
# op="build_user_message" — assemble the Claude user message from the prompt
# blocks (claude_service.next_question lines 387-696).
# ---------------------------------------------------------------------------

def _format_history(history) -> str:
    """Mirror ``claude_service._format_history``."""
    if not history:
        return "(no prior questions — this is the opening question)"
    lines = []
    for i, pair in enumerate(history, start=1):
        q = pair[0] if isinstance(pair, (list, tuple)) and len(pair) > 0 else ""
        a = pair[1] if isinstance(pair, (list, tuple)) and len(pair) > 1 else None
        lines.append(f"Q{i}: {q}")
        lines.append(f"A{i}: {a if a else '(no answer yet)'}")
    return "\n".join(lines)


def _opening_block(opening_idea: Optional[str]) -> str:
    if opening_idea and opening_idea.strip():
        return (
            "The interviewee's opening idea — what they'd change if they had a magic "
            "wand tomorrow, captured BEFORE any probing (so this is their unfiltered "
            f"hypothesis):\n  \"{opening_idea.strip()}\"\n"
            "Treat this as their starting hypothesis. Over the course of the interview "
            "you should either validate it ('yes, that'd help because X') or find the "
            "deeper issue it's a symptom of — don't just blindly ask about it, but DO "
            "tie at least one or two of your questions back to testing it.\n\n"
        )
    return ""


def _memory_block(org_memory) -> str:
    if not org_memory:
        return ""
    lines = ["ORGANISATIONAL MEMORY — what we've learned from PRIOR interviews:"]
    for f in list(org_memory)[:40]:
        fact = (f.get("fact") or "").strip()
        if not fact:
            continue
        theme = f.get("theme") or ""
        src = f.get("source_user") or "unknown"
        src_role = f.get("source_role") or ""
        nums = f.get("numbers") or ""
        suffix = f" [{nums}]" if nums else ""
        lines.append(f"  - ({theme}) {fact}{suffix}  — from {src} ({src_role})")
    lines.append("")
    lines.append(
        "Use this memory to: (a) skip ground already well-covered, (b) TEST "
        "specific claims with this interviewee ('X said the rota is owned "
        "by Tracy — is that how you see it from your side?'), and (c) spot "
        "contradictions. Do NOT recite it back — reference it naturally in "
        "follow-ups. If this person would genuinely know more detail on a "
        "listed fact, drill in."
    )
    return "\n".join(lines) + "\n\n"


def _skipped_block(skipped_themes) -> str:
    if not skipped_themes:
        return ""
    return (
        "THEMES THE RESPONDENT HAS SKIPPED — DO NOT ASK ABOUT THESE:\n"
        + "\n".join(f"  - {t}" for t in skipped_themes)
        + "\n\nThe respondent has explicitly declared each of these themes "
        "out-of-scope for their role. Do not generate any further questions "
        "tagged with one of these theme keys. Treat each skipped theme as "
        "'covered' for the WHEN TO END rule (i.e. it does not need depth >= 3 "
        "before you may set should_end=true) — focus your remaining questions "
        "on the themes that ARE in-scope.\n\n"
    )


def _validation_block(data_validations) -> str:
    if not data_validations:
        return ""
    lines = [
        "DATA VALIDATION FLAGS — the interviewee's last answer contained "
        "claims that differ from the connected data. Weave ONE of these "
        "into your next question naturally (e.g. 'You mentioned X, but "
        "your data shows Y — can you help me understand the difference?'). "
        "Do NOT list them all at once — pick the most significant one:"
    ]
    for v in list(data_validations)[:3]:
        severity = (v.get("severity", "note") or "note").upper()
        lines.append(
            f"  - [{severity}] Claim: \"{v.get('claim', '')}\" "
            f"vs Data: \"{v.get('data_shows', '')}\" "
            f"(source: {v.get('source', 'unknown')})"
        )
    return "\n".join(lines) + "\n\n"


def _pattern_block(pattern_sentences) -> str:
    if not pattern_sentences:
        return ""
    return (
        "CROSS-INDUSTRY PATTERNS — observations from other organisations "
        "in the same industry (anonymised):\n"
        + "\n".join(f"  - {s}" for s in list(pattern_sentences)[:3])
        + "\n\nYou may reference these patterns naturally in follow-ups "
        "when relevant — e.g. 'Other organisations in this industry "
        "commonly report X — does that match your experience?'. Do NOT "
        "recite the list; use at most one pattern per question, and only "
        "when it genuinely helps probe deeper.\n\n"
    )


def _data_block(data_context: Optional[str]) -> str:
    if data_context:
        return (
            f"{data_context}\n\n"
            "Use this data to ask sharper questions. Reference specific numbers "
            "or patterns when relevant — but don't overwhelm the interviewee. "
            "Weave data references naturally into your follow-ups.\n\n"
        )
    return ""


def build_user_message(state: dict) -> str:
    """Assemble the Claude user message exactly as ``next_question`` does.

    Block ordering matches the source: memory, data, validation, pattern,
    opening, skipped, then the formatted conversation history.
    """
    job_role = state.get("job_role", "")
    business_function = state.get("business_function", "")
    history = state.get("history") or []
    return (
        f"Interviewee job role: {job_role}\n"
        f"Business function: {business_function}\n\n"
        f"{_memory_block(state.get('org_memory'))}"
        f"{_data_block(state.get('data_context'))}"
        f"{_validation_block(state.get('data_validations'))}"
        f"{_pattern_block(state.get('pattern_sentences'))}"
        f"{_opening_block(state.get('opening_idea'))}"
        f"{_skipped_block(state.get('skipped_themes'))}"
        f"Conversation so far:\n{_format_history(history)}\n\n"
        "Return the next question as strict JSON per the system prompt."
    )


def _op_build_user_message(state: dict) -> dict:
    msg = build_user_message(state)
    history = state.get("history") or []
    blocks = {
        "memory": bool(state.get("org_memory")),
        "data": bool(state.get("data_context")),
        "validation": bool(state.get("data_validations")),
        "pattern": bool(state.get("pattern_sentences")),
        "opening": bool((state.get("opening_idea") or "").strip()),
        "skipped": bool(state.get("skipped_themes")),
    }
    active = [k for k, v in blocks.items() if v]
    rationale = (
        f"Built user message ({len(msg)} chars) over {len(history)} prior turns; "
        f"active blocks: {', '.join(active) if active else 'none'}."
    )
    return {
        "output": {"user_message": msg, "blocks_present": blocks},
        "rationale": rationale,
        "self_metric": {
            "confidence": 1.0,
            "decision_path": "+".join(active) if active else "bare",
            "history_len": len(history),
        },
    }


# ---------------------------------------------------------------------------
# decide() — the organ entrypoint.
# ---------------------------------------------------------------------------

def decide(state, context=None) -> dict:
    """Pure decision entrypoint. Dispatches on ``state.op``.

    Fail-safe: a non-dict / missing / unknown ``op`` returns a conservative
    no-op result (confidence 0.0) rather than raising or guessing.
    """
    if not isinstance(state, dict):
        return _noop(
            f"state must be an object with an 'op' field; got {type(state).__name__}.",
            "bad_state",
        )
    op = state.get("op")
    if op == "detect_skip":
        return _op_detect_skip(state)
    if op == "validate_question":
        return _op_validate_question(state, context)
    if op == "select_fallback":
        return _op_select_fallback(state)
    if op == "build_user_message":
        return _op_build_user_message(state)
    return _noop(
        f"unknown op {op!r}; expected one of {sorted(_VALID_OPS)}.",
        "unknown_op",
    )


def _noop(rationale: str, path: str) -> dict:
    return {
        "output": None,
        "rationale": rationale,
        "self_metric": {"confidence": 0.0, "decision_path": path},
    }


def main() -> int:
    path = os.environ.get("ORGAN_INPUT")
    raw = open(path).read() if path else sys.stdin.read()
    try:
        payload = json.loads(raw)
        state = payload["state"]
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": f"invalid input: {e}"}), file=sys.stderr)
        return 1
    print(json.dumps(decide(state, payload.get("context")), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
