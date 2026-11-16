# state/entry: what kind of transcript entry this is

Sense reads one entry of a harness's transcript and says what kind it is, so Weft can show the conversation
without the harness's bookkeeping.

## What the model reads

The harness and the entry's type in plain words, then the entry's text, joined by ` ↵ `
(`decision_entry_text` in `sense/core/normalize.py`):

```
codex, function call output ↵ Chunk ID: 42bf8b ↵ Wall time: 0.0000 seconds ↵ Process exited with code 1 ↵ ...
```

- The text is cut to 512 bytes, without control characters, then to its first 96 tokens
  (`sense/state/jobs.py`): the start of an entry says what kind it is.
- The entry type is the harness's own (`user`, `message:user`, `USER_INPUT`, `function_call_output`,
  `tool_call_update`, `PLANNER_RESPONSE`, ...).

## What it answers

One of five kinds:

- `person_message`: a message the person typed.
- `agent_reply`: a reply the agent wrote for the person.
- `tool_step_ok`: a tool step that succeeded.
- `tool_step_failed`: a tool step that failed or returned an error.
- `internal_skip`: internal: reasoning, system text, hook feedback or bookkeeping.

## Hard cases

| Entry | Kind | Why |
|---|---|---|
| A `user` entry the harness injected (a goal's Stop hook text, Codex's `<environment_context>`) | `internal_skip` | The person did not type it. The entry type alone does not decide. |
| What the person typed, wrapped by the harness (Antigravity's `<USER_REQUEST>`) | `person_message` | The wrapper is the harness's; the words are the person's. |
| The model's thinking, under the assistant's entry type | `internal_skip` | It is reasoning, not a reply. |
| Bookkeeping JSON (hook executions, Codex's `item_completed`, Claude Code's mode and snapshots) | `internal_skip` | Records about the session, even when they repeat the reply's text. |
| Antigravity's planner response that is a tool call | `tool_step_ok` | Same entry type as its replies; the content decides. |
| Output that printed `ok` but exited with code 1 | `tool_step_failed` | The exit code decides, not the words. |
| Output that mentions a failure (`exit of false: 1`) from a command that succeeded | `tool_step_ok` | The step itself succeeded. |
| A reply that mentions a failed command, or a model error shown as the reply | `agent_reply` | It is what the agent says to the person. |

## The gold set

`gold.jsonl` holds real entries from HostLab's observation runs on the e2e tier, at least two per kind across
Claude Code, Codex, Grok and Antigravity, each with its expected kind, one sentence saying why and the hard case
it tests (or null). It is used:

- as tests of the normalizer and the row builder;
- as the bar a new reader or teacher must reach before its answers count;
- as the examples behind the hard cases above. It grows when review finds a new one.

## Where training rows come from

- **Transcripts:** HostLab's observation lab runs every harness on the e2e tier (`qwen3.8:27b` on the Mac's
  Ollama). The quick tier (granite) never makes Sense's data.
- **The rule labels each entry:** `sense/state/teacher.mjs`, from the entry's type and content.
- **Readers and review:** readers check the rule's labels, and the harness reviews where they disagree, with
  each decision recorded.
