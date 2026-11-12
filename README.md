# Sense (`fab7hq/sense`)

Sense is Weft's small decision model. It runs on your machine, on the CPU,
and nothing it reads leaves it. It works beside the frontier models and
coding harnesses, which do the real work: Sense only decides small things,
quickly, so Weft can fill in its defaults and notice what hooks miss.

This repository holds one model so far, **sense-d** (`sense/`),
published on Hugging Face as [`fab7hq/sense-d`](https://huggingface.co/fab7hq/sense-d).

## What sense-d decides

Each answer is a probability, and every one is a default you can change.

| Weft asks | Sense-d answers |
| --- | --- |
| What does this agent's screen show? | ready, working, waiting for you, an error… (where the harness sends no hook) |
| What kind of transcript entry is this? | your prompt, the agent's reply, a tool call… |
| What does this Ask want? | its task, its effects, the route that fits (now, plan first, or a goal) |
| …and if I pick the route or plan myself? | the same, read again within your choice |
| Which practice rules fit it? | the rules whose situation matches your words |
| Which plan does it belong to? | one of the project's plans, or none |
| Does the agent's last reply ask me something? | yes: Weft shows NEEDS YOU |
| Does this change do its requirement? | per Eval window |

## How it works

- **One model, many questions.** Every judgment is a plain-language
  question asked of a text, read as a pair: `[CLS] text [SEP] question
  [SEP]` → one score. A choice (a screen's state, an Ask's route) compares
  its questions' scores; a yes/no (a task, a rule, a plan, a reply that
  asks) reads each on its own. One graph serves them all.
- **Small on purpose.** `microsoft/deberta-v3-xsmall`, about 70M
  parameters, shipped as one int8 ONNX file (about 70 MB). An Ask is read
  in well under a second on a laptop CPU.
- **The text it reads is only what Weft has at that moment:** the screen's
  words, a reply's last 1,200 characters, your Ask, a plan's title and
  first paragraph. Never a fact a label was made from.

## How it is trained

1. **A base that judges statements.** deberta-v3-xsmall is first taught
   entailment (does this statement hold for this text?) on human-labelled,
   commercially usable pairs, after Laurer et al.'s universal classifier.
2. **Texts from real use.** Screens and transcripts come from HostLab, a
   Linux lab that runs every supported harness (Claude Code, Codex, Grok
   Build, Antigravity) at its latest release through scripted scenarios on
   a local model. Asks come from real use and from harnesses writing
   requests on a larger local model; plan lists and replies likewise.
3. **Labels by rules, readers and review.** A rule proposes each label
   (the hook, the scenario). Independent LLM readers read the same text;
   where they agree it is gold, with a sample audited; everything else is
   reviewed one by one under written labelling rules. No model labels
   alone, and the owner's own rows never leave their machine.
4. **Supervised fine-tuning of every job at once.** Each batch is one
   job's; smaller jobs repeat up to a share of the rows so the larger ones
   do not drown them; label smoothing 0.1; missing a risky effect (writes,
   commands, pushes) costs six times more; rules also learn to rank among
   an Ask's candidates. AdamW, 3 epochs, one GPU run of about half an hour.
5. **Calibration, then quantization.** On held-out rows, through the int8
   graph itself: a temperature per head, then each head's cut (when it
   says "unsure", when a plan or a question is sure enough), so a
   probability means what it says.
6. **Checked before release.** A report on texts training never saw, per
   job and per harness; screens re-read with each hint removed, so the
   model is known to read the screen and not a shortcut; and golden
   vectors that Weft's own Rust reader must reproduce to 1e-4.

There is no reinforcement learning or preference tuning: sense-d is a
classifier, and its "reward" is a checked label.

## Working on it

~~~text
sense/
├── core/       shared: label schema, normalize, the model's rows, calibrate, privacy
├── d/          sense-d: HostLab's screen teacher, readers, base, multitask, export, the runtime reader, verify, report
├── e/          sense-e: the Ask's questions, rules, chosen routes, plan pairs, the labelling page
└── fixtures/   sample frames and transcripts
~~~

`dataset/`, `checkpoints/` and `dist/` are git-ignored, and `uv run pytest`
fails if a private row is found in the repository.

```sh
npm test                                                          # labelling tools
uv run pytest                                                     # everything else
node sense/d/teacher.mjs <observe-runs> sense/dataset             # label HostLab screens and entries
node sense/e/page.mjs --private ~/.fab7/sense-private             # the labelling page on http://127.0.0.1:4610
node sense/e/plan_rows.mjs <gen-plan-asks-dir> ~/.fab7/sense-private   # plan pairs from HostLab's Asks
uv run python -m sense.e.chosen_rows queue|rows ...               # Asks under a chosen route
uv run python -m sense.d.base <train.parquet> <out-dir>           # the decision base, once
uv run python -m sense.d.multitask ~/.fab7/sense-private/labels --family all --save model.pt --out scores.json
uv run python -m sense.d.export model.pt ~/.fab7/sense-private/labels --out sense/dist/sense-d
uv run python -m sense.d.verify sense/dist/sense-d
uv run python -m sense.d.report sense/dist/sense-d ~/.fab7/sense-private/labels
```

How a release is made, step by step, is in [`AGENTS.md`](AGENTS.md).
