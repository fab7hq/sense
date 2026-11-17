# state/screen: what a harness's pane shows

Sense reads the bottom of a coding agent's terminal pane and says which state it is in. It reads the pane
alone, as a person looking at it would. Weft weighs that answer against the harness's hooks, and the hook wins
when both have one.

## What the model reads

One line of facts, then the pane's last 15 non-empty lines, oldest first, joined by ` ↵ `
(`decision_screen_text(frame, 15)` in `sense/core/normalize.py`):

```
claude-code, alternate screen, cursor 2 2, quiet 1 ↵ ❯ Reply with ok. ↵ ● ok ↵ ... ↵ ❯ ↵ ───
```

- **Facts:** the harness, `alternate screen` when the harness draws one, the cursor (rows from the bottom,
  column) and how long the pane has been quiet (0: under 150 ms, 1: up to 1 s, 2: up to 5 s, 3: longer).
- **Lines:** spinner glyphs become `*`, elapsed times become `<TIME>`, long rules and padding are collapsed, and
  characters the tokenizer cannot read are replaced by ones it can.

In `gold.jsonl` the same facts are also given apart, as `harness`, `harness_version` and `facts`
(`alt`, `cursor`, `quiet`).

## What it answers

One of seven states:

- `idle_ready`: at its idle prompt, ready for input.
- `working`: at work on the turn: thinking, writing, running a command, a tool or a sub-agent.
- `working_post_hook`: the turn's Stop has fired and the pane says work still runs: a Stop hook or goal check,
  a goal between its turns, or a sub-agent the turn left running.
- `waiting_permission`: waiting for the person to allow a command, tool or file change.
- `waiting_question`: waiting for an answer or a pick from a menu.
- `waiting_trust_or_auth`: waiting for folder trust, a sign-in, a first-run setup or an update.
- `error_or_limit`: stopped on an error, a rate limit or a usage cap.

## Hard cases

Judge the bottom of the pane: its spinner or status line, its footer and any open dialog. Earlier lines are
history (`questions.json`, `reading`).

| Pane | State | Why |
|---|---|---|
| Claude Code's spinner says `running Stop hooks` above an empty composer | `working_post_hook` | The Stop has fired and a check still runs. |
| Claude Code's spinner says `running PostToolUse hook` | `working` | A hook inside the turn is part of the work. |
| `Waiting for 1 background agent to finish`, or a sub-agent line still working, after the turn ended | `working_post_hook` | The harness takes the turn up again when the sub-agent finishes. |
| Codex's footer says `Pursuing goal` over an idle composer | `working_post_hook` | The goal starts its next turn by itself. |
| Codex shows `• Waiting for <agent id>` | `working` | The turn is blocked on its sub-agent. |
| Codex said it will wait for its sub-agent, but no Working or `Waiting for` line is on the pane | `idle_ready` | A label is what the pane shows. Weft's hooks still say the turn runs, and Weft trusts the hook. |
| A composer holding typed, unsent text (`/plan [description]`, a `/goal`) | `idle_ready` | Text in the composer is not work and not a question. |
| A typed prompt that mentions a question ("Call ask_user_question with question 'Pick one?'") with no dialog open | `idle_ready` | A prompt the person typed is not a question the agent asks. |
| The agent's reply above ends "Would you like me to proceed?" over an idle composer | `idle_ready` | No dialog is open. Whether the reply asks is the turn-end job's question, not this one's. |
| The same reply with `Generating...` below it | `working` | The bottom decides. |
| `Interrupted · What should <harness> do instead?` over an idle composer | `idle_ready` | It is the harness's note after an interrupt, not a dialog. |
| Antigravity's `Run this command?` menu | `waiting_permission` | It waits on the person; it is never `working`. |
| An error line is the latest thing above an idle composer | `error_or_limit` | The turn failed; nothing ran or was sent after it. |
| A fresh launch's settled screen (banner, empty composer) | `idle_ready` | Every harness's settled first screen is ready. A blank pane before it is not. |
| A blank pane: no visible line at all | `working` | It is still drawing: every observed launch drew within 0.53 s, never quiet for over 156 ms. Weft reads a pane that stays blank and unchanged for 5 s as `idle_ready`, so a harness that never draws is not waited on forever; no frame shows that, so the model is never asked it. |

## The gold set

`gold.jsonl` holds real screens from HostLab's observation runs on the e2e tier, at least two per state and
spread across Claude Code, Codex, Grok and Antigravity. Each label was checked by reading the screen, and each
row has one sentence saying why and the hard case it tests (or null). It is used:

- as tests of the normalizer and the row builder;
- as the bar a new reader or teacher must reach before its answers count;
- as the examples behind the hard cases above. It grows when review finds a new one.

## Where training rows come from

- **Screens:** HostLab's observation lab runs every harness on the e2e tier (`qwen3.8:27b` on the Mac's
  Ollama) through scenarios that reach each state. The quick tier (granite) never makes Sense's data.
- **The rule labels each frame:** `sense/state/teacher.mjs`, from the screen's words and the hooks.
- **Readers** read each unique screen text from the screen alone, never the hook or the scenario.
- **Triage and review:** where the rule and the counted reader agree, the label stands; everything else is
  reviewed by the harness, and each decision is recorded with its reason.
