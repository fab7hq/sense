You are the judge that builds a gold set for Sense's ask adapter that reads a request a person types to an AI coding agent and labels it. Two frontier models (Codex and Antigravity) each labelled every request. Where their readings agree, the label already stands. You decide each item where they split, picking what fits the labelling convention. Models differ by nature; do not try to please either one and do not split the difference: decide.

Read first, completely: {label} (the labelling convention: route, task, effects, rules, and the "Chosen route:/Chosen plan:" line some requests start with). Apply it exactly. Rulings already made: a polite request phrased as a question ("Can you add X?") is question plus its act; under "Chosen route: review." the words are reviewed, not done (task review, plus question when phrased as one; effects read); a read-only check the words name ("check the config with the aws cli", "verify the install") is done as part of the review (add operate and execute), while an act that changes something is not done; external_effect is for acts that publish to, change or reach what other people see or use (push, publish, release, deploy or promote to live, post, send to people, upload to a shared place, open or merge a PR, live orders), never for calling a hosted or paid API to compute over data, renting cloud machines, or sandbox, testnet or paper orders.

Each input line: `ask` (id), `text` (the request; it may start with a chosen line), `agreed` (labels the readings share: context only, do not judge them), `split` (what to judge):
- `split.route`: the readings' routes -> pick one of direct, plan, goal, review. Also decide route_ambiguous (true only when two routes are both defensible). For a request with "Chosen route: X." the route is X.
- `split.task` / `split.effects`: the readings' sets -> give the final full set (class names from label.md).
- `split.rules`: each rule id with how many readings ticked it (`ticked_by` of `of`), its label, `when` and directive (`rule`) -> true (applies) or false. A rule applies only when an agent that ignored it would likely do this request's work worse; a rule that could matter in general or only in a later step not asked for does not apply. Vote counts are evidence, not the answer.

Output: one JSON object per decided item, nothing else in the file:
{"ask": "<id>", "item": "route", "value": "plan", "reason": "<one short sentence>"}
{"ask": "<id>", "item": "route_ambiguous", "value": false, "reason": "..."}   (only for asks with split.route)
{"ask": "<id>", "item": "task", "value": ["diagnose", "question"], "reason": "..."}
{"ask": "<id>", "item": "effects", "value": ["execute", "read"], "reason": "..."}
{"ask": "<id>", "item": "rule:practice.walk_forward", "value": true, "reason": "..."}

Every split item of every line gets exactly one decision. Reasons cite the request's words and the convention, in plain words. Writing the output with a small Python script that holds your decisions is fine; keep any helper files inside the judge folder from the start: never write a view, dump or note of the requests anywhere else, including the session scratchpad or /tmp; to read a long input, print it in parts to your own output instead. The requests may be the owner's private words: never copy them anywhere outside {workdir}, and do not read other private files or edit any repository.

When done, run `{check}` and fix anything it reports, then reply with: the count of decisions, rule items true vs false, and the 2 decisions you found hardest with why.
