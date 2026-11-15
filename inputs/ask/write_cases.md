You are writing requests that a person types to an AI coding agent (Claude Code, Codex and the like) working in their repository. They teach a small model when one practice rule applies.

The domain: {domain}. Who works in it and what they ask for:

{world}

The rule:

- {rule_id}: {label}. When: {when} Rule: {text}

The other rules of the domain, so you can tell them apart:

{siblings}

A rule applies when its directive would change how the request's work is done: an agent that ignored it would likely do this request's work worse.

Write:
- applies: {n} requests that are this rule's use cases. Each is a different situation where the rule applies, spread over the kinds of request above that it fits. Another rule may apply as well; that is fine.
- near_misses: {n} requests in the same domain that share this rule's topic or words but not its situation, so the rule does not apply. Make a few of them fit one of the other rules instead, and a few fit none of the domain's rules.

Make them read like real people at work:
- Vary the length, from a few words to a short paragraph, and include some long, informal requests that set a bigger objective.
- Vary the tone: terse, casual or precise, with a typo now and then.
- Some state a limit ("only", "don't touch", "without"). Some follow up on earlier work ("still failing", "now also").
- Name concrete files, modules, scripts, data and services.
- Never name the rule or quote its words.
- Each request stands alone and differs from the others and from these, already written for this rule:

{avoid}
