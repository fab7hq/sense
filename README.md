# Sense (`fab7hq/sense`)

Sense is Weft's small decision model. It runs on your machine, on the CPU,
and nothing it reads leaves it. It works beside the frontier models and
coding harnesses, which do the real work: Sense only decides small things,
quickly, so Weft can fill in its defaults and notice what hooks miss.

The model is **sense-xs**, published on Hugging Face as
[`fab7hq/sense-xs`](https://huggingface.co/fab7hq/sense-xs).

## What it decides

Each answer is a probability, and every one is a default you can change.

| Weft asks | Sense answers |
| --- | --- |
| What does this agent's screen show? | ready, working, waiting for you, an error… (where the harness sends no hook) |
| What kind of transcript entry is this? | your prompt, the agent's reply, a tool call… |
| Does the agent's last reply ask me something? | yes: Weft shows NEEDS YOU |
| What does this Ask want? | its task, its effects, the route that fits (now, plan first, a goal or a review) |
| Which practice rules fit it? | the rules whose situation matches your words, your own rules too |
| Which plan does it belong to? | one of the project's plans, or none |

## How it works

- **One model, many questions.** Every judgment is a plain-language
  question asked of a text, read as a pair: `[CLS] text [SEP] question
  [SEP]` → one score. A choice (a screen's state, an Ask's route) compares
  its questions' scores; a yes/no (a task, a rule, a plan, a reply that
  asks) reads each on its own.
- **One base, an adapter per job.** A frozen `microsoft/deberta-v3-xsmall`
  (about 70M parameters, one int8 ONNX file of 75 MB) reads every row. A
  small LoRA adapter (about 6 MB) turns it to its job: `state` for a
  harness's pane, `ask` for an Ask. Weft loads the base once and names the
  adapter on each run.
- **The text it reads is only what Weft has at that moment:** the screen's
  words, a reply's last 1,200 characters, your Ask, a rule, a plan's title
  and first paragraph.

## How it is trained

1. **A base that judges statements.** deberta-v3-xsmall is first taught
   entailment (does this statement hold for this text?) on human-labelled,
   commercially usable pairs, after Laurer et al.'s universal classifier,
   then frozen.
2. **State: texts from real use.** Screens and transcripts come from
   HostLab, a Linux lab that runs every supported harness (Claude Code,
   Codex, Grok Build, Antigravity) at its latest release through scripted
   scenarios on a local model. A rule proposes each label, independent
   readers read the same text, and everything they disagree on is reviewed.
3. **Ask: written and labelled by frontier models.** For every rule of
   every practice pack, two frontier models write Asks that are its use
   cases and near misses, through their own coding harnesses, and label
   them; a reviewer judges where they disagree.
4. **Each adapter fine-tuned on its own data.** One GPU run, 3 epochs.
5. **Calibration, then quantization.** On held-out rows, through the int8
   graph itself: a temperature per head, then each head's cut, so a
   probability means what it says.
6. **Checked before release.** A report on texts training never saw, and
   golden vectors that Weft's own Rust reader must reproduce to 1e-4.

## Working on it

~~~text
sense/
├── core/       shared: label schema, normalize, the model's rows, calibrate, the private store
├── state/      harness state: HostLab's screen teacher, readers, gold, splits, coverage
├── ask/        the Ask: its questions, rule packs, the teachers, gold, plan pairs
├── model/      sense-xs: base, adapters, training, export, the runtime reader, verify, report, the pod and Runpod
└── fixtures/   sample frames and transcripts
~~~

All data (the base, labelled rows, the teachers' readings, snapshots, runs
and bundles) lives in `.trained-data/`, git-ignored and owner-only, and
`uv run pytest` fails if a private row is found in a tracked file.

```sh
npm test                                                         # labelling tools
uv run pytest                                                    # everything else
uv run python -m sense.state.cycle                               # the state data, to a checked snapshot
uv run python -m sense.model.train state|ask <labels> --save <adapter.pt> --out <scores.json>
uv run python -m sense.model.pod <state snapshot> <ask snapshot> --out <zip>   # the whole training, for one GPU pod
uv run python -m sense.model.export <state.pt> <ask.pt> --state-labels <labels> --ask-labels <labels>   # to .trained-data/bundles/
uv run python -m sense.model.verify <dir>
uv run python -m sense.model.report <dir> --state-labels <labels> --ask-labels <labels> --out <report.json>
```

How a release is made, step by step, is in [`AGENTS.md`](AGENTS.md).
