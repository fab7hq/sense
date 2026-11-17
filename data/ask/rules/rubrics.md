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
- False: the request pins the change down completely (an exact edit, rename, value, command or file); a fix of a named failing test, error or crash, where the test or the error says what done is; a feature or upgrade whose numbers, approach and checks the request gives (5 attempts per 15 minutes with the existing Redis helper; lint and typecheck still pass); a question with one clear answer; a check or lookup; the only open details are mechanical ones with no visible effect.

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
- False: any change asked (fix, edit, add, write a file, commit, run a migration or deploy); "find out why and fix it"; a command or listing to run and show (list the files in a folder, run git log and paste it): that is an operation, not a question.

## practice.data_lineage — Data Lineage
Test: does this work build or change a training set, record what a run used, or trace a model back to its data and code?
- True: building, rebuilding, correcting or versioning a training dataset, including checks on data before it is merged into one; recording the data, commit, config, parameters and seeds a run or a deployed bot used; tracing which data a model came from; releasing a model with its provenance.
- False: changing only how rows are split (that is split_by_unit); checking generated rows before training with nothing recorded or rebuilt (that is synthetic_data); evaluation only, serving, inference, a model choice without building data, analysis of a dataset that is not being built.

## practice.venue_api — Venue API
Test: does this work add or change code that calls a broker or exchange API, to place, retry, cancel or track orders there, or to read data from it?
- True: a new venue or connector, ccxt or a venue SDK, order placement, order types, symbol mapping, rate limits, error codes, request signing, venue market rules, fetching data from the venue's API; fixing code that sends, retries, cancels or resizes orders at a named venue (its client order IDs, partial fills, expiries, stop orders, mark price); a first run that sends real orders through a venue.
- False: working on data already downloaded, backtest logic, simulated fills, reports from stored fills, strategy maths with no venue call; risk checks or sizing that call nothing at the venue; market-data vendors that are not brokers or exchanges; when the request says not to touch the adapter or broker client; deployment, service files or credential setup.

## practice.no_lookahead — No Lookahead
Test: does this work build or check what a backtest or strategy knows at each moment: when a value becomes known, and whether a signal, fill or decision could use data from after it?
- True: shifts, rolling windows that include the current bar, joins of other timeframes or sources aligned by time, signal and fill timing in a backtest, values computed at entry from bars (an ATR stop or size at entry), a simulated rule that marks positions or resets at a moment (a daily loss budget in a simulator), auditing for lookahead.
- False: changing a formula's maths without changing when its inputs are known (a smoothing method); bar and session boundaries (that is session_time); which symbols a backtest trades (that is survivorship); moving to another data vendor; order execution and plumbing, live risk limits, reporting on past fills, data downloading or storage with no feature built, live monitoring.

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
- True: plan, design, spec, breakdown, roadmap, migration plan; a request to walk through or show the approach, the math or the proposed changes before editing; a change that clearly crosses several modules, services or layers, or builds a component with several parts (a seed, a worker cap and resume for a search; a suite with per-query comparison and a regression rule; metrics rebuilt by several breakdowns).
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
- True: resampling into bars, daily or session boundaries, trading hours, market calendars and holidays a strategy runs by, timezone conversion that feeds a result, aligning timestamps across sources, the timing of funding, settlement or rebalances, a live feed or job that must run through the market's hours.
- False: formatting or displaying timestamps; the age, staleness or order of quotes and ticks (that is stale_data); printing calendar dates already loaded; timestamps that are only carried or logged; a date range given only as a filter where the boundary does not matter; work with no time handling.

## practice.hyrum — Compatibility
Test: does this work change, remove or rename something existing that other code, people or tools use?
- True: changing an existing endpoint, response, CLI command, flag or output; adding a column or field to an existing export, file, response or message format; removing flags, options or config keys, even ones said to be unused; changing a default (including template config people copy); renaming or moving a function, class, module or symbol that has callers or imports.
- False: moving or extracting code inside a module when the request pins its behaviour and no name or interface others use changes; renaming purely local variables; adding something new that changes nothing existing; questions and reviews that change nothing, unless the request names a promise to keep (old files must still load, the interface must stay).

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

## practice.brooks — Parallel Agents
Test: does the request ask to split the agent's own work across several agents, sub-agents or worktrees, or to run parts of it at the same time?
- True: two or more agents, sub-agents, researchers or worktrees working at once, whether they edit code, research or audit ("put two agents in parallel", "separate worktrees concurrently", "three researchers at the same time"), even when the request forbids edits.
- False: parallelism inside the program being written or run: threads, processes, async calls, joblib, worker pools, parallel Optuna or hyperopt trials (when the aim is speed, that is knuth); a file, class or config key whose name says worker, worktree or subagent; one agent doing several steps in turn.

## practice.dependency_change — Dependency Change
Test: does this work add, remove, replace or upgrade a package, library, SDK, framework or toolchain version?
- True: adding, bumping, pinning, removing or swapping a package in a manifest or lockfile, the team's own package included; moving to a new language, runtime or package tool (Python 3.12, pip to uv, CocoaPods to Swift Package Manager), or to a base image tag that sets them (pytorch:2.4.1-cuda12.4); replacing a library or framework in code (moment to dayjs, pandas to polars, a plain training loop to PyTorch Lightning, a loop parallelized with a named library such as joblib); updating the manifest after a tool's version moved under the project. A plan or audit of a named upgrade or swap is true too: reading what changed between the versions is that work.
- False: a fix that must leave versions and manifests alone ("don't touch pyproject.toml", "without changing dependencies"); a question about the version in use or an advisory, with no change asked; calling a library or API the code already uses, or switching which endpoint or model of a service it calls (that is map_territory); a feature that might need a package the request does not name (an 8-bit optimizer); standard-library modules; upgrading a server the system runs against (Redis 6 to 7, a database cluster), which is unintended_consequences; docs that tell people to install a tool.

## practice.fix_code_not_test — Fix the Code, Not the Test
Test: does the request ask to make tests, a build, a compile, a type check, lint or CI pass?
- True: failing, flaky or broken tests, builds, type checks, lint or CI to fix or get green; a change or upgrade that names the check to pass or the breakage to fix ("make sure go test passes", "fix the compile errors", "fix any breakages", "resolve compatibility problems"); a failing check in a pipeline or research run, or a test to rerun until the results match. True also when the request puts the fix in the test or in a lint suppression (freeze the clock, wait for the animation, find the lint name the toolchain accepts): the assertions and checks must stay as strict as they were.
- False: a bug seen by users or in production with no failing check named; a script or program that crashes or fails to import when run (that is occam); moving, splitting or renaming tests or check scripts while they pass; reviewing check rules or a CI change; writing new tests; docs about CI.

## practice.git_changes — Git Changes
Test: does the request ask to commit, branch, merge, rebase, push, tag, or open or update a pull request?
- True: any of these as part of the work, including saying where the change lands ("on a feature branch", "local branch only", "commit on this branch", "push to the PR branch", "merge locally once both pass").
- False: code or plans about branches, tags or releases with no git step now (a --branch option, a trunk-based or semantic-release plan); removing conflict markers left in a file; fixing code a pre-commit hook rejects; reviewing a branch or pull request with no git step asked (that is linus); deleting resources named after pull requests.

## practice.linus — Review Findings
Test: does the request ask to review a change (a diff, branch, pull request, commit or uncommitted edits) or a written plan or design?
- True: review, look over or check a pull request, branch, commit or uncommitted changes, a dependency bot's PR included, or a change the request says was made in this PR; review a proposal, design doc, RFC, rollout or migration plan and the config it describes. True even when the request also reports a symptom of that change (a win rate that jumped), and whether or not edits are allowed.
- False: tracing a reported failure, a defect the request already names, or a surprising number (an orphaned hedge leg, a missed alert, an acceptance rate that jumped, slow inference after export) when no change, plan or design is put under review, even when worded "review" or "look over": that is occam or confirmation_bias. Auditing existing code, configs or metrics that no change, plan or design puts under review ("check X for future-peeking", "is this computed as the doc defines"). Reading results to judge whether a strategy or model met its criteria (confirmation_bias); writing a plan or design; building a feature named review; a question about how code works.

## practice.restructure — Restructure Without Changing Behaviour
Test: does the request change how working code is built while meaning to keep what it does?
- True: refactor, rename, extract, inline, split or move code or tests; convert a style (class to hooks, callbacks to async); port to another language, framework, library or runtime (PyTorch to TensorRT), including a port that also guards an edge case; a speed-up or rewrite that must keep the outputs exactly (knuth as well); moving code into a new service, or a plan of such a move; removing an old helper and moving its callers onto what replaces it; making two paths share one helper so they compute the same way. A rename of something others use is hyrum as well.
- False: a change to what callers pass or get (a renamed prop that also takes other arguments: that is hyrum); a dependency upgrade with the fixes it needs (dependency_change); moving data, records, docs or example files rather than code; schema changes; deleting code nothing uses; changing a default on purpose; writing tests; questions.

## practice.unintended_consequences — Hard to Undo
Test: does this work change stored data or its schema, deploy or release, change shared infrastructure or cloud resources, or delete files or records that git cannot bring back?
- True: a migration, or a new table, column or field in data that is kept (invite tokens in Postgres, a P&L counter kept in SQLite, new fields on stored fills); a changed key or rewrite of stored records, a backfill, a cleanup or deletion command meant for production. Deploying, promoting or moving a live or real-money system; publishing a package or making a notebook public. Starting cloud or spot machines; changing shared Redis, databases, compose files or secrets; rotating a key; deleting or archiving data, logs, checkpoints or generated outputs. A plan or design of such a change is true too.
- False: refactors, renames and splits that keep what the code does to data (same SQL, same deletes); fixing a cleanup or migration script to pass a failing test against a mock; a question about what a migration would do; investigating a failure; removing code, tests or endpoints from the repo (git brings them back; an endpoint others call is hyrum); commits, branches and pull requests alone (that is git_changes); a package upgrade in the repo with no deploy (that is dependency_change).

## practice.baseline_first — Baseline First
Test: does this work try a new model, feature, prompt, loss or method, and judge by a metric whether it helps or which option wins?
- True: an experiment ("try X and see if F1 improves"); replacing a rule, model or prompt with another; comparing candidates to pick one, including a first model whose kind is chosen by a metric; testing whether a signal or feature has predictive value. Also true for fixing a judge, filter or method and measuring the fix on labelled rows. When the request names the current model as the reference, the gain is still reported over it.
- False: nothing new is tried, as when tuning a threshold or calibrating an existing model (that is calibrated_abstain) or breaking down an existing model's predictions. A final score for a model already chosen (that is frozen_test), a check that an export or quantized copy keeps its accuracy (that is export_check), debugging a failing run, refactors and edits are false too. So is judging whether one model's benchmark score can be trusted, with no gain or choice claimed.

## practice.calibrated_abstain — Thresholds and Calibration
Test: does this work set or change a score threshold or cutoff, fit calibration, or decide when a model or judge should abstain or hand off to a person?
- True: choosing or changing a cutoff, threshold or abstain rule, including a cut on a judge's or teacher's score that decides which rows are kept; fitting temperature or Platt scaling; packaging fitted calibration or thresholds with a model. Also true for sending uncertain outputs to a person or a fallback, and for fitting a decision threshold in each window of a rolling test.
- False: measuring calibration or scores without changing them (reliability plots, ECE, a score dashboard); comparing models at a fixed recall or false-positive budget, where the threshold is part of the metric. A model that outputs a confidence nothing cuts on is false, and so is renaming or moving threshold code or keys whose values stay the same.

## practice.checkpoints — Checkpoints
Test: does this work save or resume training state, or train on a machine that can be stopped or taken away (spot, preemptible, rented, or reserved for a limited time)?
- True: checkpoint save and restore code, resuming a run, recovery after preemption or eviction, and reviewing why a resumed run differs. Also true for starting or readying a training run, sweep or tuning search on a rented, spot, preemptible or time-limited GPU, including further tuning runs on a rented node, even when a short smoke test comes first. Making a tuning search resume without repeating trials is true.
- False: resumable state for a job that is not training, such as a labelling, inference or API batch (that is compute_cap), or storing settings or provenance in a checkpoint so a run can be traced (that is data_lineage). Choosing among or scoring saved checkpoints with no further training is false, as are exporting, pruning, uploading or relabelling stored checkpoints. So are spot-capacity infrastructure changes that touch no training job, and long training on machines the request does not say can be stopped.

## practice.compute_cap — Spend Cap
Test: does this work rent GPUs, or run or change code that calls a paid model or API once per row over a dataset?
- True: training, sweeps or resumed runs on rented or reserved GPUs; a script that calls a hosted or commercial model or API per row (generation, labelling, judging, transcription, moderation, a backfill), even on a dev set or the first few hundred rows. Switching such a job to a cheaper model, a cache or batch calls is true, as is picking a paid model for a bulk job by quality and spend. Also true when the request asks to design such a job and estimate its spend first, or to review why its calls cost too much.
- False: a cost estimate from a price list with no calls made, or a check done before renting (a license or a privacy scrubber). Training or inference on the team's own machines with no rental mentioned, and teacher outputs already on disk, are false. So are cost as a criterion when comparing local models (that is knuth), a few calls that write a small set in one go, and an LLM call where the request names no paid service and no volume.

## practice.export_check — Export Check
Test: does this work export, convert or quantize a model, or check, measure or debug an exported or quantized copy?
- True: ONNX, TensorRT, Core ML, TFLite or GGUF conversion and int8, fp16 or 4-bit quantization, including an export stage the request runs at the end of training. Comparing an exported copy with the original, and diagnosing why a quantized model is slower or less accurate, even in a review, are true. So is a comparison whose candidates the work quantizes or converts and measures in that form.
- False: metadata, provenance or calibration values written beside an export while the converted model stays the same (that is data_lineage or calibrated_abstain), and "packaging" or "bundling" that names no conversion or precision change. Reviewing a plan or model choice that only mentions quantization is false, as is a serving format named only as a constraint while the work picks a model. Deploying, monitoring, documenting, building containers for, or cleaning up an existing export is false too.

## practice.judge_check — Judge Check
Test: does this work put an LLM to grading outputs, or change a judge's model, prompt, rubric or scoring?
- True: building or newly running an LLM grader, verifier or screen of generated outputs in evaluation, a data pipeline or production, including one whose scores become training labels. Switching the judge's model; writing or tightening its prompt or rubric; and changing pairwise order, ties or aggregation are true. Reviewing why a judge's verdicts look wrong is true, and so is designing how free-text answers will be graded when only a model or a rubric could grade them.
- False: plumbing around an unchanged judge (timeouts, caching, concurrency, limits, seeds, spend), which is compute_cap or knuth, and an LLM that labels raw inputs such as entities or categories, which is label_audit. A trained classifier or reward model with a cutoff (that is calibrated_abstain) is false, as are renames and text fixes.

## practice.model_card — Model Card
Test: does this work publish or hand over a model or dataset, or write or generate its card, release notes or release report?
- True: a public or internal release, or handing a model or dataset to another team, a customer or an app team. Packaging a model for a product or device release is true. So is writing or editing a card, release notes or release report, even one line such as a final score, and changing a script that generates them.
- False: a release or handover that is a later step this work does not do, such as fine-tuning for a future deliverable. Comparing licenses or candidates before anything is chosen (that is model_licenses) and tracing a model's data for an internal question (that is data_lineage) are false. So are docs routes, pages, endpoints or columns that merely carry the word card or notes.

## practice.model_licenses — Licenses and Privacy
Test: does this work adopt a pretrained model, dataset or teacher from outside, or train, evaluate, label, store or send data made of people's records?
- True: adding or picking an outside pretrained model, hosted model or API as a new candidate or component, such as replacing a rule or a paid model, or comparing candidates. Training a student on the outputs or labels of a large teacher the team did not train, having an outside LLM write or label training data, and ingesting an outside corpus are true. So is building, merging, labelling or evaluating on people's messages, emails, chats, tickets, call transcripts, or medical, claims or other personal records, or putting them in a repo, an artifact or an outside call. Release tooling that checks dataset licenses is true.
- False: a model the request calls approved, chosen or already in use, or one named only as the base of work that is elsewhere (checkpointing, export, debugging, calibration). Data with no people in it (products, sensors, prices, code, public filings) is false when nothing from outside trains on it. An in-house model rolled out or watched on traffic the product already handles is false (that is monitor_in_use), and so are words like "privacy" or "private" in code, docs or UI.

## practice.monitor_in_use — Rollout and Monitor
Test: does this work put a new or retrained model in front of users, or watch or roll back one already in use?
- True: shadow runs, canaries, staged rollouts, feature flags, rollback paths and triggers for a new, retrained, quantized or distilled model in a live service, including a plan for them. Dashboards, drift reports and alerts on a live model's inputs, scores or overrides are true. So is moving a live model's artifacts when rollback to the previous one is part of the work.
- False: offline experiments and prototypes no user sees, and a threshold or calibration change on a live model with no rollout, shadow or rollback asked (that is calibrated_abstain). Serving bugs that leave the model and its outputs as they are, and the wording of alerts, are false.

## practice.simplest_model — Simplest Model
Test: does this work choose or change the kind or size of model that does a job, or put a model where a rule does it now?
- True: picking a model or comparing candidates for a task, and swapping one architecture, base, size or precision for another, including a large hosted model for a small one. Replacing a rule, regex, counter or plain retrieval step with a model, adding a model step, and choosing a different grader or labeller model are true. It is true even when the request names the new model, as long as something is being swapped or chosen.
- False: training, debugging, exporting or tuning a model already chosen, or a quantized or smaller copy checked only for whether it is still usable (that is export_check). Hyperparameter sweeps such as learning rate or LoRA rank are false (that is frozen_test or variance). So are a first model the request names, with nothing swapped and no choice asked, and thresholds and calibration.

## practice.slice_metrics — Slice Metrics
Test: does this work report results per class, language, source or group, or deal with a metric that is worse for some inputs?
- True: results broken down by class, language, segment, source or condition, including coverage per condition in a dataset card. Also true when the request names a class, language or group the model does worse on (a minority class, benign comments of one kind, a rare category) and asks to improve, tune, explain or measure it, including the goal of handling class imbalance.
- False: one aggregate number, or a run limited to one subset (only English, only hard queries, a set in one or two languages) that reports a single number. False-pass and false-fail rates, or precision and recall, of a two-class decision are not slices. A group named only as a filter, or as part of the input mix being monitored (that is monitor_in_use), is false.

## practice.smoke_run — Smoke Run
Test: does this work start or set up a run whose compute costs: training or fine-tuning a neural model, or a batch through a teacher, hosted or paid model over a dataset?
- True: training or fine-tuning a neural model (a student, transformer, reranker, LLM, or a network on rented or many GPUs); running a teacher or hosted model over a dataset to make targets, labels or generated rows, then training on them; any run the request calls long, large, overnight or costly; a batch over many rows through a paid API or GPU (generation, transcription, a backfill run, a feature rebuild); setting up the entry point, config or resume logic for such a run, even when it starts later.
- False: fitting a classical model on the team's machine as one step of a fix or comparison (XGBoost, LightGBM, scikit-learn, a lag-feature backtest); designing a job without running it; a code change the request says is only a code change, or a config value changed with no run; work on outputs already computed (comparing saved predictions, picking a threshold or checkpoint from reports); judging finished runs; comparing models from their docs.

## practice.synthetic_data — LLM-Made Data
Test: does this work have an LLM or agent write training or test examples, or train a smaller model on a larger model's outputs?
- True: generating examples, paraphrases, dialogues or eval cases with an LLM or agent, and changing the generator model or how it is called. Distilling a teacher's labels, logits, scores or completions into a student is true, including choosing, tuning or picking the student and reviewing the distillation code or its comparison with the teacher. So is preparing LLM-made rows or labels that a model will train on: filtering, deduplicating, splitting, snapshotting or checking them against human labels.
- False: an LLM labelling real rows for a dataset no model trains on (that is label_audit). Spend caps, checkpointing, storage, resume or crash fixes around a generation or distillation job are false when what is generated and kept stays the same (that is compute_cap or checkpoints). License or privacy checks on a teacher (that is model_licenses) and a judge prompt that grades saved outputs (that is judge_check) are false.

## practice.train_serve_skew — Train-Serve Skew
Test: does this work build or change how serving or app code prepares a model's inputs apart from training, or trace a mismatch between the two?
- True: building both the training and the prediction or serving path for a model, and changing serving-side features, tokenization, chunking or normalization. Moving features to a new store, stream or upstream service, and a backfill or parity check so training and serving match, are true. So are reworking training preprocessing for a model that an existing endpoint feeds, and reviewing serving preprocessing behind wrong live outputs.
- False: training-only experiments that add features or embeddings and measure them offline, with serving left for later, and offline evaluation of a saved model on new data. Leakage in training features, when no serving path is part of the work, is false (that is leakage). So are an export or shadow comparison of the same model that names no input preparation (that is export_check or monitor_in_use), and training-only tooling in a repo with no serving path.

## practice.training_sanity — Training Sanity
Test: does this work find out why, or fix the fact that, a training run diverges, gives NaN, will not learn, is unstable, or moved a metric after a change to training?
- True: NaN or infinite loss, exploding or vanishing gradients, flat or stalled loss, or a run the request calls unstable. Also true when a metric jumped or dropped after a change to training (a new feature, a masking change, mixed precision, a resume, each weekly fine-tune) and the work is to find the cause or fix the training, including in a review.
- False: the same setup giving different numbers across seeds or days with nothing changed (that is variance), and guards against bad loss added with no failing run reported. A change after training that is only background to calibration, a slice report or tracing what a run used is false (that is calibrated_abstain, slice_metrics or data_lineage).

## practice.api_keys — API Keys
Test: does this work create, store, rotate or load venue API keys, or switch a bot between paper and live accounts?
- True: moving keys out of code, config or logs into the environment or a secret store; splitting credentials per bot or per environment; adding a live mode or a paper/live switch; a bot's first move from paper, dry-run or testnet to a funded account, which needs live keys and the live setting. Also true when a bot moves to a new host or container service that must be given its keys.
- False: work that calls the venue with keys already set up, such as reconciliation checks, data fetches and order retries, even read-only ones; raising capital on a bot already trading live, or shipping a code or config change to it, unless its keys or paper/live setting change too (that is go_live); halt and pause controls (kill_switch); data that only mentions keys (an api_key_id column, a CSV of key dates, a help page); public market data with no authentication.

## practice.audit_trail — Audit Trail
Test: does this work change what is recorded about orders, fills, signals, decisions or config changes, or explain a past trade from stored records?
- True: storing decision-time inputs, versions, order acks and fills with each trade; logging parameter or config changes; keeping a breach, override or restart decision with who made it and why; fixing how the order or fill record is written (its key, dropped or duplicated rows, backfilling missing fills); deciding how a new mode, such as paper, writes into the existing order journal; a report that explains past trades from records.
- False: reading, filtering, exporting or compressing records without changing what is written; in-memory order state (that is order_lifecycle); persisting order intent only to recover or retry (idempotent_orders); a log line asked in passing during an order fix; finding a P&L or fee gap against the venue (reconciliation); position and cost-basis accounting (corporate_actions).

## practice.backtest_live_parity — Backtest-Live Parity
Test: does this work make backtest, paper and live runs share code or data handling, or compare or explain their actual results?
- True: one bar builder, signal pipeline or rounding helper for both paths; wiring a researched strategy into a paper or live runner, or letting a backtest script run against a paper endpoint; changing the replay and live paths together so both handle bars the same way; lining up paper or live trades with a backtest of the same period, or explaining why they differ.
- False: moving the same code from paper to live by config (that is go_live); fixing a simulator's fills, account model or accounting when a gap with paper or live is only the reason given (cost_realism, leverage_carry, corporate_actions); changing only the backtest or research side, such as adding a live-like rule to it or normalising its timestamps; moving a backtest to another backtest framework; display or export formatting.

## practice.corporate_actions — Corporate Actions
Test: does this work read past stock prices, volumes or positions across a split, dividend, merger or ticker change?
- True: adjusted versus raw prices; split-adjusting bars, volumes or share counts; dividends in returns or cash accounting; carrying a position or cost basis through a split, merger or rename; keeping an instrument's identity across ticker changes. Also true for a backtest universe that carries acquired or merged companies through with what their holders received (survivorship too).
- False: past stock prices read where no split, dividend, merger or ticker change is named; a broker's live symbol format (venue_api); logs, schema tests or docs about corporate events; delisted crypto pairs, and failures with no merger (survivorship only); fees, fills or betas computed from the prices.

## practice.cost_realism — Fills and Costs
Test: does this work set, fix or check how a backtest or simulator fills orders or charges costs?
- True: fill price and timing (a fill at the same close that made the signal, touch versus cross for limits, stops filling past their price); which price series simulated fills and stops use (raw versus adjusted); partial fills and volume caps; slippage, fees, funding and borrow; simulating stop or take-profit exits over past data; writing a new backtest, which must choose these; checking a simulator's fill or fee assumptions against paper or live.
- False: running an existing simulator unchanged, or sweeping parameters over it (that is overfitting); a trade-by-trade comparison where fees are one listed cause (backtest_live_parity); live fees or funding checked against the venue (reconciliation); fetching fee tiers that are not wired into a simulator; features and signal timing (no_lookahead).

## practice.feed_recovery — Feed Recovery
Test: does this work connect to or repair a live market data stream: its connection, reconnects, heartbeats, snapshots or sequence gaps?
- True: wiring up a live quote, trade or order book websocket; detecting a dead stream; reconnecting with backoff and resubscribing; rebuilding a book from a fresh snapshot after a sequence gap or reconnect, including fixing a book cache that carries on past out-of-order sequence IDs.
- False: private order, fill or account streams (order_lifecycle, reconciliation); a strategy or consumer that refuses late, gapped or out-of-order data without touching the connection (that is stale_data); historical or downloaded book data, even when reviewing how its snapshots and deltas were applied; order retries over a socket (idempotent_orders); cancel-on-disconnect timers (kill_switch); dashboards about the feed.

## practice.go_live — Go Live
Test: does this work move a strategy, code or config change into live trading, or carry out the steps of that move?
- True: paper, dry-run or testnet to a funded account; raising a live allocation; shipping a change or new version to a bot that trades real money, including the deployment it runs from (compose files, service units, a rollout workflow, a new host); fixing a live bot that runs on sandbox credentials; verifying the live config before the switch, or writing the steps for a first small live run; a paper or shadow trial run as the gate for real money.
- False: code for a live bot with no deployment asked (a halt command, a risk module for review, a session fix on a local branch); adding a live mode or flag whose default stays paper, with no move asked (that is api_keys); a live venue adapter not yet deployed (venue_api); a control to add "before we go live" when the move itself is not asked (loss_limits, kill_switch); anything that says not to deploy or restart.

## practice.indicator_code — Indicator Code
Test: does this work add, port, fix or check the code that computes an indicator or signal value?
- True: RSI, ATR, VWAP, moving averages, z-scores, ranks, channels, fractals, a trend filter, realized volatility or rolling stats, also when computed inside a sizer, a stop rule or an exposure overlay; the window, centring, shift, gap fill, warm-up and startup history of such a formula; a review asking whether a formula or its warm-up is right; moving two copies onto one shared implementation.
- False: using an indicator value computed elsewhere (a risk check, an alert, a chart, a report that copies existing tables); fixing only the data that feeds an unchanged formula, such as unadjusted volume, missed trades or bad bars (corporate_actions, feed_recovery, stale_data); order plumbing for a strategy named after an indicator; choosing which symbols get ranked (survivorship).

## practice.kill_switch — Kill Switch
Test: does this work add, change, trigger or test a way to stop live or paper trading?
- True: a kill switch, halt, pause, suspend or panic command; flatten-all; cancel-on-disconnect or cancel-all-after timers; who may resume after a halt; verifying halt or kill-switch settings before going live. A daily loss, drawdown or max-loss limit on a live or paper strategy or account is also true when a breach blocks new entries or stops the bot, even if the request leaves the breach action unsaid (also loss_limits).
- False: a stop inside a backtest or research run (a simulated drawdown stop, skipping sweep combinations); renaming a halt metric or function with no logic change; scripts that only report open positions or orders; per-order checks that reject one order (pretrade_limits); a per-trade stop-loss order (position_sizing); docs.

## practice.leverage_carry — Leverage
Test: does this work deal with the margin, financing or forced-close side of a leveraged, margined or short position?
- True: exposure, leverage settings or caps, margin mode, initial and maintenance margin, collateral, liquidation, funding, borrow or margin interest, stress for price gaps or margin hikes. This holds in live code, a backtest, a sweep's scoring, or a report or dashboard of leveraged or short positions. Also true for a pairs or long-short strategy whose short leg must be costed, an execution client that checks margin modes, and funding entries in a P&L comparison with the venue.
- False: work on a perp, future or short where none of these is in play: order retries and tracking, venue rounding and rate limits, session bars, signal joins, indicators, universes, a halt on a loss, trade-by-trade comparisons. Also false: comparing perp positions or collateral balances with the venue (reconciliation); funding rates used only as a signal for spot trading; renaming or sorting leverage labels.

## practice.loss_limits — Loss Limits
Test: does this work set, enforce, fix or review a daily loss, drawdown or max-loss limit on a strategy or account?
- True: adding or changing such a limit in live, paper, backtest or research code, including a drawdown throttle or pause tested in a simulation or sweep; its equity basis, high-water mark, reset boundary, marking of open positions, persistence across restarts and action on breach; a review of how an existing limit measures loss or acts when it fires.
- False: alerts near or at a limit that leave the limit as it is (monitoring); a flatten or halt path fixed on its own (kill_switch); going live with ramp or rollback criteria (go_live); a drawdown used only as a target or a reported metric (a stress-test pass bar, a tear-sheet column, a holdout drawdown, a live-versus-backtest drawdown gap).

## practice.monitoring — Monitoring
Test: does this work add, change or check the alerts, heartbeats, health checks or notifications of a trading bot or strategy that runs unattended?
- True: messages to a person (Slack, Telegram, email, PagerDuty, SMS) when the bot goes silent, rejects orders, errs, nears or breaches a limit, or disagrees with the venue; heartbeats and health checks of the live trading path's own processes (its feed, risk worker, executor); a reconciliation job that alerts on a mismatch; an alert added alongside a reject or limit change; a review of why such an alert did not fire. A live or paper bot counts as unattended unless the request says a person watches it.
- False: alerts for jobs that do not trade (a hyperopt run, a filings or events importer, a scoring API, a report UI's health endpoint); work that says to leave alerts alone; showing a mismatch on a page or blocking exposure with no alert (reconciliation); naming the metrics for a rollback decision (go_live); dashboards, plots and log columns.

## practice.order_lifecycle — Order Lifecycle
Test: does this work deal with orders after they are sent: their acks, fills, partial fills, cancels, rejects, expiries, amendments, status, or the stop orders tied to a position?
- True: order state machines and fill or status handlers; partial fills and residuals, including a risk or exposure sum that must count the unfilled part; rejects treated as terminal; cancel-replace and amends; attaching or sizing a stop-loss or take-profit to an entry or its fill; keeping one protective stop sized to the open quantity; detecting working orders cancelled outside the bot; keeping or rebuilding the state of orders already sent across a crash, restart or reconnect, including exits that end up duplicated or orphaned; mapping or showing an order's status, fills and execution IDs; persisting what an order was sent with (at submit or amend); locks that stop overlapping runs racing on the same orders.
- False: a retry or resend that only reuses the same ID and looks the order up first (that is idempotent_orders); halt, panic, flatten and cancel-all commands (kill_switch); a portfolio guard that only decides new trades; latency metrics and reports over many stored orders; simulated orders in a backtest; sizing new entries (position_sizing).

## practice.out_of_sample — Out-of-Sample
Test: does this work judge whether a finished trading strategy, or a model whose output it trades, works on data it was not built or tuned on, or make the call to trade it?
- True: running a frozen strategy on held-out or later data; walk-forward or rolling retrain-and-test; a search that reserves a final holdout for the chosen setting; checking whether a reported test stayed untouched (rules changed after seeing results, a holdout used during selection); a go, keep or retire decision; taking a picked parameter set or a paper-tested bot live, which is the call to trade it (go_live too).
- False: judging how a search picked its winner and which settings to look at next, with no unseen data (that is overfitting); comparing variants to pick one for further research; models that do not trade, such as ETA, demand or lead-scoring models (frozen_test, leakage); data prep for a holdout; renaming result columns.

## practice.overfitting — Overfitting
Test: does this work search or tune strategy parameters or variants, or judge a pick made that way?
- True: hyperopt, grid, random or Optuna search, sweeps, picking the best of many backtests; a walk-forward that reselects parameters in each window; changing a search's objective or the rule that ranks or disqualifies trials; judging whether a search winner, or a setting changed after seeing results, can be trusted; choosing among saved variants.
- False: fixing the data, features or simulator a search runs on (universe, time zones, adjusted prices, fills), which belong to their own rules; search plumbing that leaves the grid and scoring as they are (a pool deadlock, resuming interrupted runs, rate limits, plots); running one fixed config on new data; checking a strategy when the request names no search or pick behind it.

## practice.pretrade_limits — Pre-Trade Limits
Test: does this work add or change a check of the firm's own risk limits that each order must pass before it is sent?
- True: max size or notional per order, price bands against the quote, position, exposure or sector caps, shared risk pools and per-trade limits, order-rate throttles, a rule that stops adding to a position (by its age, for example); what exposure the check counts (open and intended orders, not only fills); clamping versus rejecting.
- False: making orders meet the venue's rules (tick size, precision, minimum size, pair constraints), which is venue_api; an account-wide loss or drawdown state that halts new entries (loss_limits, kill_switch); updating order state after an amend or fill (order_lifecycle); reconciliation that blocks a mismatched pair; rolling out a limit change already made (go_live); simulated slippage; retries and panic commands.

## practice.reconciliation — Reconciliation
Test: does this work compare or sync the bot's own positions, balances, open orders, fees or P&L with the venue's or broker's records?
- True: startup, periodic or after-recovery checks against fresh venue data; fee, commission or funding audits against statements or exports; explaining a gap between our P&L or return and the broker's; an alert or block when local orders, positions or stops disagree with the venue (also monitoring); comparing records across venues by each venue's cutoff.
- False: handling order events as they arrive from the user stream (fills, partial fills, cancels), which is order_lifecycle; internal accounting from venue data with no comparison (NAV netting, tax exports from local tables); API wrappers that only fetch balances or orders; retries; syncing a market data book (feed_recovery); deployment and go-live checklists.

## practice.stale_data — Stale Data
Test: does this work handle what a live or paper strategy or bot does when the prices, quotes, bars or signals it reads are late, missing, crossed, gapped or out of order?
- True: rejecting or holding decisions on stale, late, gapped, invalid or out-of-order data; pausing or acting when a feed goes down; a live feed's reconnect or book rebuild so the strategy never reads a half-updated book (also feed_recovery); building a new live module's path from a stream to a decision; zero-range, missing or repeated bars that must not fire a trade; reviewing whether a live strategy trades on halted or stale data.
- False: offline, historical or batch data (ingest pipelines, Parquet exports, research, backtests); comparing paper and backtest timing (backtest_live_parity); alerts or dashboards about feed age that change no bot; logging quote age; a loss limit or pre-trade check that values positions or orders at the current quote, with no late or missing data named (loss_limits, pretrade_limits); order retries.

## practice.survivorship — Survivorship
Test: does this work pick, or judge a rule that picks, which symbols or pairs a backtest or study trades on past dates?
- True: building a universe, index membership, pair list or screener from point-in-time records; keeping delisted, failed or merged names with their outcomes; replacing today's list or today's ranking used over past dates, including a data backfill limited to today's top names; testing a coin or stock selection model over past periods.
- False: work on a universe that is already point-in-time or fixed, where the work is about prices, joins, indicators, costs or borrow; keeping one instrument's identity across renames, ticker reuse or mergers (corporate_actions); ranking within an existing universe for live trading; comparing live and backtest trades; fixing a single event row; renames.
