# ask/plan: which plan the Ask belongs to

Sense reads one Ask and the plans in its workspace, and says which plan the Ask's work belongs to, or none.

## What the model reads

- `text`: the person's words.
- `candidates`: every plan in the workspace, each with its `slug`, `project`, `path` and `text`.
  - In a workspace of several projects, plans sit at `plans/<project>/<plan>/plan.md` and a candidate's text
    is `<project> / <slug>: <title>: <first paragraph>`.
  - In a single-project workspace, plans sit at `plans/<plan>/plan.md`, `project` is null, and the text is
    `<slug>: <title>: <first paragraph>`.
  - The paragraph is cut to 300 characters.

The model scores the Ask against each candidate on its own. A plan named in the Ask is scored like any other,
never matched by name.

## What it answers

- **plan**: the slug of the plan the work continues, implements or amends, or null.
- **case**: why.
  - `names_plan`: names a plan by path, slug or part of its name, and asks for work on it.
  - `continues`: continues or amends a plan's work without naming it.
  - `new_plan`: new work no plan covers. Plan is null.
  - `shares_words`: shares words with a plan, but asks for work that plan does not cover. Plan is null.
  - `unrelated`: a question or change unrelated to every plan. Plan is null.

## Hard cases

- **A partial name** ("the harden plan") names the plan when only one plan matches it.
- **Shared words** are the hard negative. "Harden the CI pipeline" is not the web app's harden plan, and
  "add a kill switch to the docs build" is not the trading kill switch. Judge the work, not the words.
- **A plan named only as a model** ("like we did in auth-tokens, rotate the webhook secret") is not that
  plan's work: null.
- **Two plans with the same title** in different projects (two called Search): only the project tells them
  apart. "The search endpoint" is the api one; "the web app's search" is the web one.
- **A finished plan** can still be amended: one more category in a finished relabelling belongs to it.

## The gold set

`gold.jsonl` holds made-up Asks over two made-up workspaces: a monorepo with api, web and ml projects and ten
plans, some finished and some active, and a single-project trading bot with three. Each row has the full
candidate list, the expected plan and case, and one sentence saying why. It is used:

- as tests of the parsers and the row builder;
- as the bar a teacher, reader or judge must reach before its answers count;
- as the examples behind the hard cases above. It grows when review finds a new one.

## Where training rows come from

Two frontier teachers, Codex `gpt-6.1-terra` and Antigravity `gemini-4-hydrogen`, write workspaces and Asks
and label them through their own harnesses. Where they agree, the label stands; where they split, a judge
decides. No local model writes or labels a training row.
