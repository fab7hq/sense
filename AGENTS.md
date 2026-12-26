# Sense agent instructions

How a Sense release is made. Every release follows
[`plans/sense-d/spec/pipeline.md`](../plans/sense-d/spec/pipeline.md) as written. Change that file
before the run, never during it. What each label means is in
[`labels.md`](../plans/sense-d/spec/labels.md); what a bundle is, in
[`sense-xs.md`](../plans/sense-harden/spec/sense-xs.md).

## The state gold set

1. **Raw data comes from HostLab's e2e tier.**
   - HostLab's observation lab (`../hostlab`, `bin/hostlab models e2e`, then `bin/hostlab observe all`)
     runs every harness on the tier Weft's lanes use. Data is made on **e2e**, Meta's models on
     OpenRouter, so each run needs the owner's yes and a cap. The **local** tier only checks the lab; it never makes Sense's data, and `teacher.mjs` and `turn_ends.mjs`
     skip what it made (the owner, 2026-11-12). A screen such as a
     question dialog or a goal past its first turn appears only when the model acts as asked.
   - It covers every scenario, including each harness's own interrupt key.
  - The words each launch types are Sense's input, in `data/state/prompts.json`; HostLab reads them
    there, so a retrain sends the same words. New prompts are added, never edited in place.
2. **The rule labels each frame:** `sense/state/teacher.mjs`.
   - It labels from the hook and the screen's words.
   - **A label is what the pane shows.** Sense reads the pane, never the hooks: where the hooks say
     more than the pane (a Codex turn waiting on its sub-agent behind an idle composer), the pane's
     state is the label. Weft weighs the two, and the hook wins when both have an answer (the owner,
     2026-11-13).
   - `scenario_exact` covers what no hook says, such as a screen after an interrupt.
3. **Readers read each unique screen text, from the screen alone,** never the hook or the scenario
   (`python -m sense.state.screen_gold texts`).
   - **gpt-6-luna** through Codex is the reader that labels (`sense/state/codex_reader.mjs`, in a
     HostLab sample container, on Codex's ChatGPT sign-in).
   - **Jev** (`review.mjs --reader jev`, paid, with a cost plan and a cap per run) and **the local Qwen**
     (`--reader llm`, free) are read too, and their answers are kept beside the label.
   - A reader counts only after it passes the **blind audit**: 30 texts per harness, labelled by the
     harness, at ≥ 0.90 exact. If none passes, the best one picks the rows to review.
     - On 2026-10-31: gpt-6-luna 0.88, Jev 0.68, Qwen 0.46.
4. **Triage** (`python -m sense.state.screen_gold triage`):
   - the rule and the counted reader agree: gold, with 5 % audited;
   - anything else goes to review.
5. **The harness reviews** by group, then text by text.
   - Each decision is appended to `.trained-data/state/labels/checked_screen.jsonl` with its reason
     (`sense.core.decisions.record`); a later decision supersedes, nothing is rewritten.
   - A pattern that repeats is fixed in `teacher.mjs`, and everything is labelled again.
   - Texts not yet checked (`screen_pending.jsonl`) stay out of training.

## Training

- **Training reads a snapshot, never a live folder**
  ([layout-and-data.md](../plans/sense-harden/spec/layout-and-data.md)).
  `python -m sense.core.store snapshot state --labels <labels> --dataset <dataset>` copies the inputs
  into `.trained-data/snapshots/<adapter>/<digest>/`. Coverage, training, export and the
  report take its `labels/` folder, and each run is recorded under `.trained-data/runs/<adapter>/`.
  `python -m sense.core.store verify <snapshot>` checks that nothing changed it.
- **One command makes the state data:** `python -m sense.state.cycle` labels, reads, triages, splits,
  snapshots and checks coverage. It stops for review, on a failure, and at the checked snapshot, which
  training reads. The Ask's data comes from the teachers (`python -m sense.ask.teach`). Neither
  publishes or spends.
- **Retention:** `python -m sense.core.store clean` lists what is old and unnamed by a release;
  `--apply` deletes it.
- **0. Coverage before training** (the owner, 2026-11-11). `python -m sense.state.coverage
  <snapshot>/labels` counts the held-out rows for each of the state's named behaviours (S1–S3) in
  `plans/sense-harden/spec/cases.md`, and for each job on each harness, per class.
  It also needs training frames of every state each harness was observed showing: a floor, since a
  state close to another (a busy screen with one more line) can need many more than a dialog does.
  - It needs no model, and it runs on the splits as they will be trained.
  - It must pass before the local run, and again before any paid run. A shortfall is fixed with
    data (HostLab observation, the owner's sessions, generation), never with a lower minimum.
  - Each minimum is set in `coverage.py`. A new named behaviour or harness gets its minimum
    in the same change.
  - On 2026-11-11, 0.2.0 was trained without this check. Its splits, which keep whole sessions,
    transcripts and workspaces together, left these gaps in the test split:
    - no 20+ plan workspace;
    - turn ends from Claude Code only;
    - 13 Antigravity permission frames;
    - no Grok idle frames.

    So five named behaviours could not be shown after the paid run.
- **a. A partial local run first.** Train each adapter on the Mac with `--max-steps 300`
  (`python -m sense.model.train state|ask`), then export and verify, through the same code path as
  the real run.
  - It must end with zero runtime errors, every failure counted with its cause.
  - It proves the mechanism, not the model.
  - Then the pod's package (`python -m sense.model.pod`) is unpacked outside the workspace and run
    there for 5 steps. Nothing may come from outside it: it carries its practices (`SENSE_PRACTICES`). On 2026-10-31 the pod's
    first check failed on a practices path that only the workspace had.
- **b. Then the owner's approval.** Ask with:
  - the local run's outcome;
  - an estimate (0.0.1: about 2h20m on one A40 Secure Cloud, $0.59/h, all three runs together);
  - a cap per run and in total.

  Nothing paid runs before the owner's yes.
- **c. Then the cloud run.** One Runpod Secure Cloud pod:
  - random names, never Fab7, Sense or Ask;
  - a 5-step smoke on the pod first, where the CUDA path runs;
  - the full run, the download, then the pod terminated.
- **Then:**
  - export, calibrate and verify (`python -m sense.model.export`, `python -m sense.model.verify`);
  - the report (`python -m sense.model.report`), on texts training never saw, beside the previous
    release;
  - publishing `fab7hq/sense-xs` on the owner's word.

## Rules

- **All code is in this repository; all data is in `.trained-data/`** (git-ignored, 0700, files 0600;
  [data.md](../plans/sense-harden/spec/data.md)). The owner's own rows live there and are never committed;
  `uv run pytest` fails if one is in a tracked file. Nothing about Sense lives in `~/.fab7/`.
- Never print or copy a key. Keys are in the workspace's `.env`.
- Commits capture the change only: no signature, no co-author.
