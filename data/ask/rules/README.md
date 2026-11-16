# ask/rules: which practice rules apply

Sense reads one Ask and one practice pack, and says which of the pack's rules apply to the work the Ask asks
for.

## What the model reads

- `text`: the person's words.
- `pack`: the practice pack whose rules are asked about (`software-development`, `autonomous-trading`,
  `machine-learning`, or a person's own). The model reads each rule as `<label>: <when>`, one pair at a time.

## What it answers

- **applies**: every rule of the pack whose `when` holds for this work now, so an agent ignoring it would
  likely do this work worse. A rule that matters only in general, or only for a later step, does not apply.
  A word that merely appears in the Ask does not make a rule apply.
- **does_not_apply** (gold only): the sibling rules a careless reader would tick. Every rule of the pack not
  in `applies` is false; this list names the hard negatives among them.

Some rules are never asked: KISS, YAGNI, Gall, Boy Scout, Pesticide, Murphy and Goodhart follow from the Ask's
task and effects, so code derives them. They appear in neither list.

## Hard cases: siblings that are easy to confuse

Each pair is decided by the rule's test in `rubrics.md`, or by its `when` line where it has no test.

| Siblings | Decided by |
|---|---|
| out_of_sample / overfitting | Judging a strategy on data it has not seen is out_of_sample; searching parameters or picking the best of many runs is overfitting. A search followed by a test on later data is both. |
| simplest_model / baseline_first / model_licenses | Changing a model's kind or size is simplest_model; trying something new to raise a metric is baseline_first; picking a pretrained model, dataset or teacher, or handling personal data, is model_licenses. |
| venue_api / idempotent_orders | Calling the venue's API is venue_api; placing, retrying or recovering orders is idempotent_orders. Retry logic above the adapter, which the Ask says not to touch, is idempotent_orders alone. |
| leakage / split_by_unit | Building features, prompts or preprocessing from data, or a score too good to be true, is leakage; making or adding to splits is split_by_unit. |
| corporate_actions / survivorship | Prices hit by splits, dividends or ticker changes are corporate_actions; choosing which symbols a backtest trades over past dates is survivorship. |
| session_time / no_lookahead | A boundary that changes the result (a session close, a timezone, half days) is session_time; features and signals a strategy reads are no_lookahead. Aligning merged timeframes on a UTC bar close is both. |
| hyrum / restructure | Changing a name, default or format that others use is hyrum; moving or splitting code is restructure. Extracting inside a file with every public name kept is restructure alone. |
| assumptions | True when the Ask leaves a choice with a visible effect (how old, delete or archive, what duplicates do); false for an exact edit or value. |
| untrusted_input | True for code that handles outside data or secrets (webhooks, uploads); false for explanations, and for jobs that only touch stored records. |

Some Asks match no rule of the pack; `applies` is then empty.

## The gold set

`gold.jsonl` holds made-up Asks, each with its pack, the rules that apply, the hard negatives, and one
sentence citing the test that decides it. It is used:

- as tests of the parsers and the row builder;
- as the bar a teacher, reader or judge must reach before its answers count;
- as the examples behind the hard cases above. It grows when review finds a new one.

## Where training rows come from

Two frontier teachers, Codex `gpt-6.1-terra` and Antigravity `gemini-4-hydrogen`, write Asks and label each
rule through their own harnesses. A rule both mark the same stands; a split goes to a judge. No local model
writes or labels a training row.
