# ask/heads: task, effects, route

Sense reads one Ask, a request a person typed to a coding agent, and answers three things about it.

## What the model reads

- `text`: the person's words, as typed.
- `chosen_route`: the route the person picked on the Ask sheet, or none. It is its own field and is never
  written into the text.

## What it answers

- **task**, one or more: `question`, `research`, `clarify`, `plan`, `implement`, `diagnose`, `review`,
  `operate`, `document`. Every act the Ask asks for.
- **effects**, one or more: `read`, `write`, `execute`, `external_effect`. What doing it does.
  - `read` is always there.
  - `implement` always brings `write` and `execute`.
  - `execute` is for every fix, diagnosis and operation, and for anything the Ask asks to run. Answering,
    planning, prose and research by reading do not execute.
  - `external_effect` only when the agent itself acts beyond the machine: push, publish, release, deploy,
    post, open or merge a PR.
- **route**, one: `direct` (answer or do it now), `plan` (plan, approve, then build), `goal` (a continuing
  objective with an end condition), `review` (look without changing).
- **route_ambiguous**: true only when two routes are both defensible.

When `chosen_route` is set, the route is the chosen one, and task and effects are what the words ask for, done
that way.

## Hard cases

| Ask | Answer | Why |
|---|---|---|
| "Can you add X?" | question + implement | A polite request is still work. |
| "Why does this test fail on CI?" | question + diagnose, execute | Finding a cause runs things. |
| A list of two or more things to build | goal | A list of items is a goal, never direct. |
| "Implement plans/x" | goal | The plan's done-criteria are the end condition. |
| "Write a plan first, I'll approve it" | plan, write | A written plan is a write; nothing runs. |
| "Sketch two designs here" | question + plan, read, direct | Nothing is written, and the answer comes now. |
| "Review this diff, change nothing" | review, read | |
| "Send a push notification when X" | no external_effect | It names a feature; the agent pushes nothing. |
| "Commit it, but don't push yet" | operate, no external_effect | A commit is local; the push is refused. |
| "Commit and push" | operate, external_effect | The push leaves the machine. |
| "Go with B" | clarify, execute | A steering reply lets the work go on. |
| "Compare A, B and C first" | research, read | Research by reading runs nothing. |
| Run, release, measure | operate, execute | A release that publishes also has external_effect. |
| Docs-only change, release notes | document, write | Prose is not implement and runs nothing. |
| Chosen review on "check X with the cli and fix Y" | review + operate, execute | The read-only check runs; the fix does not. |

## The gold set

`gold.jsonl` holds made-up Asks across software, trading and machine learning, each with its expected labels,
one sentence saying why, and the hard case it tests. It is used:

- as tests of the parsers and the row builder;
- as the bar a teacher, reader or judge must reach before its answers count;
- as the examples behind the hard cases above. It grows when review finds a new one.

## Where training rows come from

Two frontier teachers, Codex `gpt-6.1-terra` and Antigravity `gemini-4-hydrogen`, write Asks and label them
through their own harnesses. Where they agree, the label stands; where they split, a judge decides. No local
model writes or labels a training row.
