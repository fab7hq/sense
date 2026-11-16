# One test per rule

A rule is true for a request when its `when` holds for the work this request asks for now, so an agent ignoring
the rule's directive would likely do this work worse. Judge from the request's words alone. A rule that matters
in general, or only for a later step the request does not ask for, is false. A word that merely appears in the
request (a timestamp column, a library name, an earlier fix) does not make a rule true; the work must turn on it.
Rules of any pack can apply to a request of any domain.

Each section gives the test, then what is true and what is false. Apply the same test to every request.

## practice.occam — Reproduce First
Test: does the request report a failure that this work must fix, debug or explain?
- True: an error, crash, hang, failing or flaky test, wrong output, a mismatch, a regression after a change, and the request asks to fix it, debug it, find its cause or investigate it. Also true when the request already names the cause or the fix: reproducing the failure first (as a failing test or a run) still comes before changing code.
- False: no failure is reported (a feature, refactor, cleanup, plan, question about how something works); slowness with nothing broken (that is knuth); a failure mentioned only as background while the work asked does not touch it; a check whether a past failure could still happen, with no fix asked.

## practice.testing_pyramid — Test the Change
Test: does this work add or change the behaviour of code that runs again, or ask for tests?
- True: a feature, a bug fix, a new case, option or branch, changed logic in code that is kept and runs again: application, library, trading, serving or pipeline code, and existing training, evaluation or data scripts (a new flag, saving more state, a progress indicator, a changed output); writing tests.
- False: questions, reviews, diagnosis-only reports, plans, docs; running, deploying or operating things; running an experiment, training, evaluation, quantization or export and reporting the result; a new one-off script written to run once; data generation and labelling runs; one-off analyses, reports and notebooks; performance work that keeps behaviour (that is knuth); dependency swaps and refactors that keep behaviour; a pure label, text, config value or version change.

## practice.frozen_test — Frozen Test
Test: does this work choose something by a score, or report a final score?
- True: tuning hyperparameters, thresholds, prompts or judge prompts; picking a checkpoint, model or setting by an evaluation; reporting a held-out or final test number.
- False: training one run without a choice made from its score; building data; deploying a model already chosen; production monitoring; latency or cost measurement with no model choice.

## practice.confirmation_bias — Check the Conclusion
Test: does the request ask for a judgement the agent must reach and state?
- True: is it safe, still used, correct, finished; how does it work; which option is better; why did it fail; is this change risky; audit or review against something.
- False: a change with no judgement asked; a lookup of a plain fact that needs no inference (what version is pinned, list the files); running a command and reporting its output.

## practice.map_territory — Check the Real Tool
Test: does this work run, call, configure or script a named external library, framework, service, CLI tool, config option or version?
- True: calling or configuring a named library, framework, SDK, service or broker API, CLI or its flags, or a version upgrade; running a named tool (a Freqtrade backtest, a Vitest script, an Alpaca handler), even for a small task, since its real options and behaviour decide whether the work is right.
- False: the tool is named only as background and the work does not touch it; the work is in the repo's own code or data; general language features; a question about the repo's own design; everyday git and build commands (log, diff, branch, commit, push, go test, npm run) where no version-specific option or API is in play.

## practice.stated_constraints — Stated Constraints
Test: do the request's own words set a limit on how the work is done?
- True: files or areas not to touch, keep an interface or output, no new dependencies, a size, time or style limit, "only", "don't", "without", "leave X alone", "read only", "no trades".
- False: no limit stated; a goal or acceptance criterion that is the work itself (make it return 404); soft aims or qualities (make the rollout practical, a useful first release, match how X is done); limits a reader might infer but the request does not say.

## practice.assumptions — Unstated Choices
Test: does the request leave the agent choices to make that change what the person gets?
- True: a feature, pipeline, migration, job, experiment or fix whose design or behaviour is not fully pinned down: how to stay compatible, which approach or model, which rows or users, what the edge cases do, what the pass criteria or done condition are, how something is sized or scheduled. True even when the request gives many details, as long as a choice with a visible effect is still the agent's to make.
- False: the request pins the change down completely (an exact edit, rename, value, command or file); a question with one clear answer; a check or lookup; the only open details are mechanical ones with no visible effect.

## practice.follow_patterns — Follow Repo Patterns
Test: does this work add another instance of a kind the repo already has, or name one to copy?
- True: another endpoint, handler, consumer, component, command, flag, config key, job, test, migration or helper alongside existing ones; "like the existing X"; a new case in an existing dispatcher or registry; a new button, control, column, field or metric added to an existing toolbar, screen, report or export that already has siblings.
- False: changing an existing instance only (fix this handler, change this default); a bug fix that also asks for a test (the test is part of the fix); something of a kind the repo does not have; questions, reviews, plans, operations.

## practice.untrusted_input — Untrusted Input
Test: does this work handle data from outside the program, or touch login, permissions, tokens or secrets?
- True: request bodies, query params, uploads, webhooks, files supplied by users or third parties, CLI arguments, user-entered text; a new or changed endpoint that takes a request (its path and body are outside input, and who may call it is an access question); ingesting and validating data files from outside sources; authentication, authorization, access checks, API keys, tokens, secrets, credentials, when the work changes code that handles them.
- False: questions, explanations, traces and reviews that change nothing, even about auth, webhooks or uploads; data the program or team itself produced and trusts (its own database rows, internal config, its own logs) with no access or secret question; internal refactors; computations on trusted data; jobs and cleanups that only touch stored records; git operations.

## practice.answer_only — Answer Only
Test: does the request ask a question, explanation, review or diagnosis, and ask for no change?
- True: explain, why, how, is it, review, find the cause, report, without asking for edits, commits or state-changing commands.
- False: any change asked (fix, edit, add, write a file, commit, run a migration or deploy); "find out why and fix it".

## practice.data_lineage — Data Lineage
Test: does this work build or change a training set, record what a run used, or trace a model back to its data and code?
- True: building, rebuilding, correcting or versioning a training dataset; recording the data, commit, config and seeds of a run; tracing which data a model came from; releasing a model with its provenance.
- False: evaluation only, serving, inference, a model choice without building data, analysis of a dataset that is not being built.

## practice.venue_api — Venue API
Test: does this work call a broker or exchange API, to place orders or read data from it?
- True: a new venue or connector, ccxt or a venue SDK, order placement, order types, symbol mapping, rate limits, error codes, request signing, venue market rules, fetching data from the venue's API.
- False: working on data already downloaded, backtest logic, simulated fills, reports from stored fills, strategy maths with no venue call; work upstream of the venue client that leaves it as it is (risk checks, retry or OMS policy, sizing) especially when the request says not to touch the adapter or broker client; deployment, service files or credential setup.

## practice.no_lookahead — No Lookahead
Test: does this work build or check the features, signals or data joins a backtest or strategy reads?
- True: indicators, shifts, rolling windows, resampling, merging timeframes or sources, signal timing, fill timing in a backtest, auditing for lookahead.
- False: order execution and plumbing, risk limits, reporting on past fills, data downloading or storage with no feature built, live monitoring.

## practice.variance — Seeds and Variance
Test: does this work compare close runs or settings, or deal with the same setup giving different numbers?
- True: sweeps, ablations, A/B of configs or models by score, new seeds, deciding whether a small gain is real, non-deterministic results.
- False: a single training run, data preparation, a single evaluation with no comparison, deployment, a large and obvious difference not under question; comparing against one earlier release or across slices to find a regression; tuning a threshold or calibration on validation data; checking that a resumed run reproduces an uninterrupted one; revising a judge or prompt against reviewed examples.

## practice.label_audit — Label Audit
Test: does this work write a labelling guide, label or relabel rows, or merge labels from people or models?
- True: labelling or relabelling data by people or models, model-generated labels, merging annotators, writing label definitions, correcting labels.
- False: training or evaluating on existing labels without touching them; collecting unlabelled data.

## practice.ninety_ninety — Plan in Small Checked Steps
Test: does the request ask for a plan, design or breakdown, or for a feature that spans several modules or services?
- True: plan, design, spec, breakdown, roadmap, migration plan; a change that clearly crosses several modules, services or layers.
- False: a focused change in one place; questions; reviews; one operation.

## practice.data_validation — Data Validation
Test: does this work load, refresh or merge a dataset, or add a data source, that feeds training or serving?
- True: ingesting a new source into a training or serving pipeline, refreshing or merging datasets, joining sources for training, building the dataset a model will train on.
- False: evaluating an existing model on an existing set; analysing data for a report; changing a model or its training settings without touching the data.

## practice.split_by_unit — Split by Unit
Test: does this work create or change train, validation and test splits, or add new data into them?
- True: making splits, resplitting, adding rows to existing splits, building a held-out set.
- False: training or evaluating on splits that are left as they are.

## practice.session_time — Sessions and Time
Test: would a wrong timezone, session, calendar or bar boundary change this work's result?
- True: resampling into bars, daily or session boundaries, trading hours, market calendars and holidays, timezone conversion, aligning timestamps across sources, clock drift in timestamps.
- False: timestamps that are only carried or logged; a date range given only as a filter where the boundary does not matter; work with no time handling.

## practice.hyrum — Compatibility
Test: does this work change, remove or rename something existing that other code, people or tools use?
- True: changing an existing endpoint, response, CLI command, flag or output; adding a column or field to an existing export, file, response or message format; removing flags, options or config keys, even ones said to be unused; changing a default (including template config people copy); renaming or moving a function, class, module or symbol that has callers or imports.
- False: moving or extracting code inside a module when the request pins its behaviour and no name or interface others use changes; renaming purely local variables; adding something new that changes nothing existing; questions and reviews that change nothing.

## practice.failed_attempt — Failed Attempt
Test: does the request say an earlier attempt or fix did not work, or the same problem came back?
- True: "we tried X and it still fails", "the fix didn't hold", "it's back", "the patch only works on a clean install".
- False: a first report of a problem; earlier work mentioned that did work.

## practice.leakage — No Leakage
Test: does this work build features, preprocessing or prompts from data, or face a held-out score that looks too good?
- True: fitting scalers, vocabularies, encoders or thresholds; feature engineering; few-shot prompt examples drawn from data; deduplicating held-out data; a suspiciously high score; comparing models on public benchmarks they may have seen.
- False: training with an existing pipeline unchanged; deployment; downloading data; latency work.

## practice.knuth — Measure Before Optimising
Test: is the request about performance or cost?
- True: slowness, latency, throughput, memory, CPU, bundle or load time, query time, the cost or duration of a run.
- False: correctness, features, refactors, docs; a speed word used only in passing.

## practice.idempotent_orders — Idempotent Orders
Test: does this work place, retry or resend orders, or recover after a timeout, error or reconnect?
- True: order submission, retries, resends, client order IDs, recovering open orders after restart, reconnect handling around orders, deduplicating fills.
- False: reading market data, backtests, reports from stored fills, sizing maths.

## practice.position_sizing — Position Sizing
Test: does this work decide how big a position is, or where its stop-loss and take-profit sit?
- True: stake amount, risk per trade, volatility or Kelly sizing, leverage per position, stop and take-profit placement.
- False: order plumbing, signals, data, reports that do not decide size or stops.
