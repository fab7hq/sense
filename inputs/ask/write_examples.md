You are writing example requests that a person types to an AI coding agent (Claude Code, Codex and the like) working in their repository, to show when practice rules apply.

The domain: {domain}. Its rules:

{rules}

A rule applies when its directive would change how the request's work is done: an agent that ignored it would likely do this request's work worse.

For each rule, write:
- applies: {n} requests to which the rule applies.
- near_misses: {n} requests in the same domain, close in topic to the rule, to which it does not apply: the rule could matter in general, or in a later step, but not for this request's work.

Make them read like real people at work: vary the length (a few words to a short paragraph), the tone (terse, casual, precise, typos now and then), and the kind of work (questions, fixes, plans, reviews, runs, bigger objectives). Name concrete files, modules, scripts, data and services. Never name the rule or quote its words. Each request stands alone and differs from the others.
