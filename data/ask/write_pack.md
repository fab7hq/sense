You are writing a pack of practice rules for AI coding agents (Claude Code, Codex and the like) working in a person's repository. Before the agent starts a request, the rules that apply to it are added to its prompt.

The pack's domain: {domain}. It covers {scope}

Write a one-sentence description of the domain's work, and {n} rules. Each rule has:
- slug: a short id in lowercase words joined by underscores.
- label: its name, one to four words.
- when: one sentence naming the situation in which the rule matters, so a reader can tell from a request's words alone whether it applies ("The change adds a screen that loads remote data.").
- text: the directive, one to three sentences, saying what to do and why.

Make the pack read like one a practitioner would keep:
- Cover the domain's whole work: design, building, testing, review, release and operation.
- Mix broad rules that apply to much of the work with narrow ones that apply to a few requests.
- Each rule differs from the others in when it applies; two rules never cover the same situation.
- Name the domain's real concerns, tools and failure modes, not general coding advice (simplicity, tests, reuse are covered elsewhere).
