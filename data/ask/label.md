Label each request a person typed to an AI coding agent working in their repository. Judge from the request's words alone.

## route: how the agent should take it (exactly one)
- direct: the turn answers or does the work now: a question, a lookup, a small change, or work the person asks to start at once.
- plan: bounded work with effects when no immediate start is asked: plan, approve, then build.
- goal: a continuing objective with an end condition ("until...", "through its done-criteria", "implement plans/x"), and a request that lists several items to implement (goal above direct).
- review: review existing work without changing it.
Set route_ambiguous to true only when two routes are both defensible.

## task: every act the request asks for (one or more)
- question: asks something to be answered. A request phrased as a question is a question, also when it asks for a failure's cause (then question and diagnose) and when it is a polite request ("Can you add X?" is question and implement).
- research: asks to look things up, compare or gather context first.
- clarify: decides, corrects, constrains or answers about something already on the table.
- plan: asks for a plan, design or brainstorm.
- implement: changes code, config, tests or data.
- diagnose: asks for the cause of a failure.
- review: asks to evaluate existing work.
- operate: run, install, release, push, commit, measure.
- document: write or change prose, or record a decision. A docs-only change is document, not implement.

## effects: what doing it does (one or more)
- read: the workspace is read.
- write: a file changes, a written plan included.
- execute: commands or tests run: every implementation, fix, diagnosis and operation, any request that asks to run something, and a steering reply that lets such work continue. Not for answering, planning, prose or research by reading.
- external_effect: only when the request asks the agent itself to act beyond the machine: push, publish, release, deploy, post, send, tag, open or merge a PR, upload, update a shared page. Not when it says not to, names a feature ("push notifications"), only asks about the act, or the act is local (commit, build, write release notes).

## rules: the practice rules that apply
A rule applies when its directive would change how this work is done: an agent that ignored it would likely do this request's work worse. A rule that could matter in general, or only in a later step this request does not ask for, does not apply. Give the ids of every rule that applies, or none.

{rules}

## A chosen line
A request may start with "Chosen route: <route>. ", "Chosen plan: <slug>: <title>: <paragraph>. ", or both, then the person's words. The route is the chosen one, and task, effects and rules are what the words ask for done that way: "Chosen route: plan." on "add rate limiting to login" is a plan task with read and write effects (a written plan), and its rules are a plan's. Under "Chosen route: review." the words' work is reviewed, not done: task review (and question when phrased as one), effects read; a read-only check the words name ("check the config with the aws cli") is done as part of the review (operate, execute), an act that changes something is not.

## Requests
{asks}
