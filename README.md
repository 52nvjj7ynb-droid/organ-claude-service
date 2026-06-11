# organ-claude-service

A **pure decider** extracted from discovery-engine's
`app/services/claude_service.py` — the Claude-driven dynamic interview engine.

That module asks Claude for the next contextual interview question, assembles the
prompt from organisational memory / skipped-themes / data-validation flags,
guards the model's reply against a stable question schema, detects "I don't know"
non-answers at the application layer, and falls back to a theme-pack question bank
when Claude is unreachable. The **decisions** in that flow are pure; the **AI
call, theme-pack resolution, config reads, and cost-tracking writes** are not.

This organ extracts the pure decisions and leaves the I/O in the spine.

## What's an organ?

A program that reads one JSON object (facts) and emits one JSON object (advice).
It **never acts** — the Flask spine executes any effect. See [CONTRACT.md](CONTRACT.md).

```
{ "state": { "op": "...", ... }, "context": { ... } }    →  organ  →
{ "output": { ... }, "rationale": "...", "self_metric": { "confidence": 0.97, ... } }
```

## Operations (`state.op`)

| op | decision | source |
|----|----------|--------|
| `detect_skip` | Is this answer a recognisable "I don't know"? | `detect_skip_phrase` / `_normalise` (Day-12 B.2) |
| `validate_question` | Default-fill + qtype-coerce + scale-validate + `should_end` clamp the Claude reply | `next_question` lines 733-810 |
| `select_fallback` | Pick a fallback-bank question by history length | `_fallback_question` / `_get_fallback_bank` |
| `build_user_message` | Assemble the Claude user message from prompt blocks | `next_question` lines 387-696 |

## Run it

```bash
# from a file
ORGAN_INPUT=samples/detect_skip_idk.json python organ.py

# from stdin
echo '{"state":{"op":"detect_skip","answer_text":"idk"}}' | python organ.py
```

Example output:

```json
{
  "output": { "is_skip": true, "matched_phrase": "idk", "normalised": "idk" },
  "rationale": "Answer normalises to 'idk' which matches skip phrase 'idk' — treat as an 'I don't know' non-answer ...",
  "self_metric": { "confidence": 1.0, "decision_path": "exact_match" }
}
```

## Test

```bash
python test_organ.py      # stdlib unittest, zero deps
pytest test_organ.py      # same tests under pytest
```

CI (`.github/workflows/conformance.yml`) runs the tests on Python 3.11/3.12/3.13,
verifies the `decide(state, context)` signature and contract envelope, asserts the
fail-safe path on garbage input, and shadow-runs every committed sample.

## Faithfulness notes

- `_SKIP_PHRASES`, the five valid `qtype`s, the `scale_1_5` option-validation rule,
  the "force open_text for the first three turns" rule, and the min/max
  `should_end` clamp are copied verbatim from the source.
- The source's `min_questions` / `max_questions` come from
  `current_app.config` (`INTERVIEW_MIN_QUESTIONS` / `INTERVIEW_MAX_QUESTIONS`,
  defaults 8 / 20); here they arrive in `context`, defaulting to the same values.
- `select_fallback` stamps `used_fallback=True` — in the source that flag is set by
  `next_question` *after* calling `_fallback_question`; the organ models the
  complete fallback decision.
- `"i dunno"` (with a leading "i") is **not** a skip — the source phrase list has
  bare `"dunno"` only, and no phrase is a prefix of `"i dunno"`. The organ
  reproduces this exactly.
