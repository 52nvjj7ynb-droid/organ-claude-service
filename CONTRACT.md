# The organ contract

An **organ** is a **pure decider**. It reads facts, returns advice. It never acts —
the spine (the Flask app) executes effects. This purity is load-bearing: it's what
lets the judgment layer run two organs on the *same* input and compare, with neither
having *done* anything irreversible.

## Interface (language-agnostic)

An organ is a program with a standard entrypoint.

- **Input** — one JSON object, read from **stdin**, or from the file named by the
  **`ORGAN_INPUT`** env var if set:
  ```json
  { "state": { "op": "...", ... }, "context": { ... } }
  ```
  - `state` (**required**) — the facts to judge. Must carry an `op` selecting the
    decision (below). The organ **must** work with `context` absent.
  - `context` (optional) — run metadata / thresholds.

- **Output** — one JSON object to **stdout**:
  ```json
  { "output": { ... }, "rationale": "<str>", "self_metric": { "confidence": 0.0, ... } }
  ```
  - `output` — the decision (**advice only**, never an action). `null` for a
    no-op / fail-safe result.
  - `rationale` — human-readable *why*, derivable from `state` alone.
  - `self_metric` — `confidence` (0.0–1.0) is **required**; organ-specific counters
    encouraged.

- **Exit code** — `0` = ran and emitted a valid result (a no-op verdict is still
  exit 0). Non-zero = the organ *itself* failed (unparseable input).

## This organ — `organ-claude-service`

Extracted from discovery-engine `app/services/claude_service.py` — the dynamic
interview engine. The IMPURE parts (the `run_chat` AI call, theme-pack / `flask.g`
system-prompt resolution, `current_app.config` reads, cost-tracking writes) stay in
the spine. The organ extracts the genuinely-pure decisions, dispatched on `state.op`.

### `op = "detect_skip"` — Day-12 "I don't know" escape hatch

| field | type | meaning |
|-------|------|---------|
| `answer_text` | str \| null | the interviewee's raw answer |

`output`: `{ "is_skip": bool, "matched_phrase": str|null, "normalised": str }`.
Empty answers and answers > 40 normalised chars are never a skip; an exact
phrase match or a short word-boundary prefix match is.

### `op = "validate_question"` — post-call schema guard

| field | type | meaning |
|-------|------|---------|
| `data` | object | the Claude-returned question dict (parsed JSON) |
| `history_len` | int | number of prior Q/A turns |

`context`: `min_questions` (default 8), `max_questions` (default 20).

`output`: `{ "question": <validated dict>, "qtype": str, "should_end": bool,
"guards_applied": [str] }`. Fills defaults, coerces unknown `qtype` → `open_text`,
forces `open_text` for the first three turns, downgrades malformed `scale_1_5`,
and clamps `should_end` below `min_questions` / forces it at `max_questions`.
The input `data` is never mutated.

### `op = "select_fallback"` — fallback-bank question

| field | type | meaning |
|-------|------|---------|
| `history_len` | int | number of prior turns |
| `bank` | list[[q, theme, probe]] | theme pack's `fallback_questions` |

`output`: the fallback question dict (`used_fallback=True`), indexed by
`history_len` clamped to the last entry. `should_end` once the bank is exhausted.
`null` when the bank is empty (caller falls back to `ThemePack.fallback_questions`).

### `op = "build_user_message"` — assemble the Claude user message

| field | type | meaning |
|-------|------|---------|
| `job_role`, `business_function` | str | interviewee header |
| `opening_idea` | str \| null | the "magic wand" hypothesis |
| `org_memory` | list[dict] | prior-interview facts |
| `skipped_themes` | list[str] | declared out-of-scope themes |
| `data_validations` | list[dict] | contradiction flags |
| `pattern_sentences` | list[str] | cross-industry patterns |
| `data_context` | str \| null | connected-data summary |
| `history` | list[[q, a]] | conversation so far |

`output`: `{ "user_message": str, "blocks_present": {block: bool} }`. Block
ordering matches the source: memory, data, validation, pattern, opening, skipped,
then history.

## Hard rules

1. **No side effects.** No network, no DB, no env, no clock, no AI call. The organ
   is *handed* its facts in `state`/`context`; it never fetches them.
2. **Deterministic** given the same input.
3. **Fail-safe.** A non-dict / missing / unknown `op` returns `output: null`,
   confidence 0.0 — never a confident-wrong answer.
4. **Self-contained.** Stdlib-only, so any runner can execute it.
