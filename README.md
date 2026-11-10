# Sense (`fab7hq/sense`)

Fab7's Sense models, one folder each.

- **`decision/`: sense-d**, the decision model.
  - One `microsoft/deberta-v3-xsmall` answers every judgment Weft needs as
    a question with a probability: a screen's state, a transcript entry's
    kind, an Ask's task, effects and route (also under the route and plan
    the person chose), which practice rules apply, which plan an Ask
    belongs to, whether a turn's last reply asks the person, and whether an
    Eval window does its requirement.
  - It ships as one int8 ONNX graph on Hugging Face `fab7hq/sense-d`.
  - Spec: `plans/sense-d/spec/bundle.md` and `labels.md`; how every release
    is made: `pipeline.md`, summed up for agents in [`AGENTS.md`](AGENTS.md).
- **`thinking/`: sense-t**, a thinking model, may come later.

## Boundaries

- **Model artifacts only:** no Rust and no `weft` dependency.
- **No label from a model alone:**
  - Screens and transcript entries come from HostLab runs on the local
    tier. A rule labels them; readers (gpt-6-luna, Jev, a local LLM) and the
    harness check them (`AGENTS.md`).
  - Asks, rules, windows, turn ends and plan picks are labelled by the
    harness under `labels.md`; their texts come from the owner's use,
    templates, the paper, and HostLab's e2e tier
    (`bin/hostlab generate plan-asks`, `generate chosen-routes`).
  - The owner's own rows stay in `~/.fab7/sense-private/` (0700), and
    `uv run pytest` fails if one is found in this repository.
- **Each model keeps its data local:** `dataset/`, `checkpoints/` and
  `dist/` under its folder are git-ignored.

## sense-d

~~~text
decision/
├── label/      schema, the HostLab teacher, the labelling page and its tools
├── train/      normalize, jobs (questions), asks, rules, base, multitask, calibrate, export
├── eval/       bundle (the runtime reader), verify, report
└── fixtures/   sample frames and transcripts
~~~

```sh
npm test                                                          # labelling tools
uv run pytest                                                     # everything else
node decision/label/teacher.mjs <observe-runs> decision/dataset   # label HostLab screens and entries
node decision/label/page.mjs --private ~/.fab7/sense-private      # the labelling page on http://127.0.0.1:4610
uv run python -m decision.label.chosen_rows queue|rows ...      # Asks under a chosen route, around HostLab's generator
node decision/label/plan_rows.mjs <gen-plan-asks-dir> ~/.fab7/sense-private   # plan pairs from HostLab's generated Asks
uv run python -m decision.train.base <train.parquet> <out-dir>    # the decision base, once
uv run python -m decision.train.multitask ~/.fab7/sense-private/labels --family all --save model.pt --out scores.json
uv run python -m decision.train.export model.pt ~/.fab7/sense-private/labels --out decision/dist/sense-d
uv run python -m decision.eval.verify decision/dist/sense-d
uv run python -m decision.eval.report decision/dist/sense-d ~/.fab7/sense-private/labels
```
