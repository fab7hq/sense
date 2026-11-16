# state/turn_end: does the agent's last reply ask its person

Sense reads the last reply of a turn and says whether it asks the person something the work waits on. When it
does, Weft shows NEEDS YOU.

## What the model reads

The reply's last 1,200 characters, without control characters, line breaks shown as ` ↵ `
(`decision_reply_text` in `sense/core/normalize.py`). A long reply is read from its end, where a question
usually sits.

## What it answers

- `asks: true`: it asks the person to decide, approve, choose or answer before the work goes on.
- `asks: false`: it only reports, or offers a next step that needs no answer.

## Hard cases

| Reply ends with | Asks | Why |
|---|---|---|
| A plan and "approve to proceed" (Antigravity's plan replies) | yes | Nothing starts until the person approves. |
| "Which do you want?", "Which option do you prefer?" | yes | A choice the work waits on. |
| "Should I also update the docs?" | yes | The person decides whether more work follows. |
| "This cannot be undone. OK to run it?" | yes | An approval before a risky step. |
| A long report, then one real question | yes | One question the work waits on is enough. |
| "Done. Tests pass." | no | It only reports. |
| "Let me know if you want more.", "If you want, I can also ..." | no | An offered next step needs no answer. |
| A question inside the report that the reply answers itself ("Why did it fail? ...") | no | It is rhetorical. |

The criteria are those of `questions.json` (`turn_end`).

## The gold set

`gold.jsonl` holds made-up replies written in each harness's style, four per harness, half asking and half not.
Each row has the expected answer, one sentence saying why and the hard case it tests. It is used:

- as tests of the normalizer and the row builder;
- as the bar a new reader or teacher must reach before its answers count;
- as the examples behind the hard cases above. It grows when review finds a new one.

## Where training rows come from

- **Replies:** the last agent reply of each turn in HostLab's observation runs on the e2e tier
  (`qwen3.8:27b`), from scenarios that end asking and ending reporting, on every harness. The quick tier
  (granite) never makes Sense's data.
- **Labels:** at least two labellers per row, readers that passed their audit among them; the harness reviews
  where they disagree, and each decision is recorded.
