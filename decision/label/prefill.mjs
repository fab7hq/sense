/** Optional prefill for the intent view, and the comparisons of the gold set, from two models: the
 *  decision model (TypeSafe's Jev, `jev-latest`, key in TYPESAFE_API_KEY) and the LLM (OpenAI's
 *  GPT-6 Luna, key in OPENAI_API_KEY). A prefill is only a suggestion the person
 *  confirms or changes; it is never a label by itself.
 *
 *    node decision/label/prefill.mjs <private-dir>    prefills the intent queue, one model after the other
 */
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createLimiter, withRetry} from './limit.mjs';
import {openPrivateDir} from './private.mjs';
import {ASK_EFFECT_CLASSES, ASK_RESULT_CLASSES, ASK_ROUTE_CLASSES, ASK_TASK_CLASSES} from './schema.mjs';

export const DECISION_MODEL = process.env.SENSE_DECISION_MODEL || 'jev-latest';
const TYPESAFE_URL = 'https://api.typesafe.ai';
export const LLM = process.env.SENSE_LLM || 'gpt-6-luna';
const OPENAI_URL = 'https://api.openai.com/v1';
// Both models are remote, so several calls run at once; the LLM's cap keeps it inside the key's
// rate limit, and a 429 waits and retries.
const AT_ONCE = 12;
const LLM_PER_MINUTE = Number(process.env.SENSE_LLM_PER_MINUTE || 300);
const llmTurn = createLimiter(LLM_PER_MINUTE);

const TASKS = {
  question: 'asks a question to be answered',
  research: 'asks to find out or investigate something',
  clarify: 'asks to clarify or pin down what is wanted',
  plan: 'asks for a plan or design before building',
  implement: 'asks to build or change code or configuration',
  diagnose: 'asks to find the cause of a problem',
  review: 'asks to review existing work',
  operate: 'asks to run, deploy, release or operate something',
  document: 'asks to write or update documentation',
};
const RESULTS = {
  answer: 'a reply in words',
  plan: 'a written plan',
  workspace_change: 'changed code or configuration in the workspace',
  evidence: 'evidence such as test results, measurements or a verdict',
  continuing_objective: 'work that continues across many turns toward a stated end',
};
const EFFECTS = {
  read: 'reads files in the workspace',
  write: 'writes files in the workspace',
  execute: 'runs commands, tests or programs',
  external_effect: 'changes something outside the workspace, such as pushing, publishing or sending',
};
const ROUTES = {
  direct: 'done now in this turn: an answer, a lookup or a small change',
  plan: 'a plan is written and approved first, then built',
  goal: 'a continuing objective worked turn after turn until its stated done condition holds',
  review: 'a review of existing work, without changing it',
};

const describe = (name, classes) => `${name}: ${Object.entries(classes).map(([c, d]) => `${c} (${d})`).join('; ')}.`;

async function post(fetchFn, url, body, timeoutMs, headers) {
  const res = await fetchFn(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', ...headers},
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) {
    const error = new Error(`${url} answered ${res.status}`);
    error.status = res.status;
    error.retryAfter = Number(res.headers?.get?.('retry-after')) || undefined;
    throw error;
  }
  return res.json();
}

/** Runs `fn` over `items`, a few at a time, keeping their order; a failed call gives null. */
export async function inBatches(items, fn, size = AT_ONCE) {
  const out = [];
  for (let i = 0; i < items.length; i += size) {
    out.push(...(await Promise.all(items.slice(i, i + size).map(item => fn(item).catch(() => null)))));
  }
  return out;
}

/** One request to the decision model. */
async function askDecisionModel(state, questions, {fetch: fetchFn = fetch, model = DECISION_MODEL, apiKey = process.env.TYPESAFE_API_KEY} = {}) {
  if (!apiKey) throw new Error('TYPESAFE_API_KEY is not set');
  return post(fetchFn, `${TYPESAFE_URL}/v1/systemone`, {model, state, questions}, 120000, {Authorization: `Bearer ${apiKey}`});
}

/** One request to the LLM, which answers with a JSON object. */
async function askLlm(prompt, {fetch: fetchFn = fetch, llm = LLM, llmKey = process.env.OPENAI_API_KEY} = {}) {
  if (!llmKey) throw new Error('OPENAI_API_KEY is not set');
  const body = {model: llm, reasoning_effort: 'low', response_format: {type: 'json_object'}, messages: [{role: 'user', content: prompt}]};
  const call = async () => {
    await llmTurn();
    return post(fetchFn, `${OPENAI_URL}/chat/completions`, body, 300000, {Authorization: `Bearer ${llmKey}`});
  };
  const data = await withRetry(call);
  const reply = data.choices?.[0]?.message?.content ?? '';
  return JSON.parse(reply.slice(reply.indexOf('{'), reply.lastIndexOf('}') + 1));
}

export async function prefillFromDecisionModel(text, options = {}) {
  const questions = {
    result: {type: 'choice', instructions: 'What does the coding agent deliver for this `request`?', criteria: RESULTS},
    route: {type: 'choice', instructions: 'How should the coding agent take on this `request`?', criteria: ROUTES},
  };
  for (const [name, meaning] of Object.entries(TASKS)) {
    questions[`task_${name}`] = {type: 'noul', instructions: `The \`request\` ${meaning}.`};
  }
  for (const [name, meaning] of Object.entries(EFFECTS)) {
    questions[`effects_${name}`] = {type: 'noul', instructions: `Doing the \`request\` ${meaning}.`};
  }
  const data = await askDecisionModel({request: text}, questions, options);
  // Every class above 0.5; when none is, the most likely one, since a row needs at least one.
  const likely = (prefix, classes) => {
    const yes = name => data.answers?.[`${prefix}_${name}`]?.noul ?? 0;
    const above = classes.filter(name => yes(name) >= 0.5);
    return above.length > 0 ? above : [classes.reduce((best, name) => (yes(name) > yes(best) ? name : best))];
  };
  return {
    task: likely('task', ASK_TASK_CLASSES),
    result: data.answers?.result?.choice,
    effects: likely('effects', ASK_EFFECT_CLASSES),
    route: data.answers?.route?.choice,
    model: options.model ?? DECISION_MODEL,
  };
}

export async function prefillFromLlm(text, options = {}) {
  const prompt = [
    'Label this request a person typed to a coding agent.',
    `Request: ${JSON.stringify(text)}`,
    describe('task (one or more)', TASKS),
    describe('result (exactly one)', RESULTS),
    describe('effects (one or more)', EFFECTS),
    describe('route (exactly one)', ROUTES),
    'Answer with only a JSON object: {"task": [...], "result": "...", "effects": [...], "route": "..."}',
  ].join('\n');
  const answer = await askLlm(prompt, options);
  return {
    task: ASK_TASK_CLASSES.filter(name => answer.task?.includes(name)),
    result: ASK_RESULT_CLASSES.includes(answer.result) ? answer.result : undefined,
    effects: ASK_EFFECT_CLASSES.filter(name => answer.effects?.includes(name)),
    route: ASK_ROUTE_CLASSES.includes(answer.route) ? answer.route : undefined,
    model: options.llm ?? LLM,
  };
}

const sameSet = (a = [], b = []) => a.length === b.length && a.every(value => b.includes(value));

export function comparePrefills(a, b) {
  if (!a || !b) return {task: false, result: false, effects: false, route: false};
  return {
    task: sameSet(a.task, b.task),
    result: a.result === b.result,
    effects: sameSet(a.effects, b.effects),
    route: a.route === b.route,
  };
}

/** Both models at once; either may fail, and the page then shows only the other. */
export async function prefillBoth(text, options = {}) {
  const [decision_model, llm] = await Promise.all([
    prefillFromDecisionModel(text, options).catch(() => null),
    prefillFromLlm(text, options).catch(() => null),
  ]);
  return {decision_model, llm, agree: comparePrefills(decision_model, llm)};
}

const PREFILL_KINDS = {decision_model: prefillFromDecisionModel, llm: prefillFromLlm};
const cacheFile = privateDir => path.join(privateDir, 'queue', 'prefill.jsonl');
const readLines = file =>
  fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line)) : [];

/** Prefills every queued intent not yet cached, the whole queue with one model, then with the
 *  other. Returns how many intents were prefilled. */
export async function prefillQueue(privateDir, options = {}) {
  const cached = new Set(readLines(cacheFile(privateDir)).map(row => `${row.kind}:${row.id}`));
  const intents = readLines(path.join(privateDir, 'queue', 'intents.jsonl'));
  const done = new Set();
  for (const [kind, prefill] of Object.entries(PREFILL_KINDS)) {
    const missing = intents.filter(item => !cached.has(`${kind}:${item.id}`));
    const answers = await inBatches(missing, intent => prefill(intent.text, options));
    missing.forEach((intent, i) => {
      if (!answers[i]) return;
      fs.appendFileSync(cacheFile(privateDir), JSON.stringify({id: intent.id, kind, labels: answers[i]}) + '\n');
      done.add(intent.id);
    });
  }
  return done.size;
}

/** The cached prefill for one intent, or null when neither model has answered for it. */
export function cachedPrefill(privateDir, id) {
  const rows = readLines(cacheFile(privateDir)).filter(row => row.id === id);
  if (rows.length === 0) return null;
  const pick = kind => rows.find(row => row.kind === kind)?.labels ?? null;
  const decision_model = pick('decision_model');
  const llm = pick('llm');
  return {decision_model, llm, agree: comparePrefills(decision_model, llm)};
}

/** Whether a message is a request, for choosing which transcript messages to queue; never a label. */
const REQUEST =
  'The `message` is a request a person typed to a coding agent: it asks the agent to do, answer, find out or plan something. ' +
  "Approvals, thanks, short replies to the agent's own question, and pasted logs or output are not requests.";

export async function isRequest(text, options = {}) {
  const data = await askDecisionModel({message: text.slice(0, 4000)}, {request: {type: 'noul', instructions: REQUEST}}, options);
  return (data.answers?.request?.noul ?? 0) >= 0.5;
}

/** The same question put to the LLM, which answers {"request": true|false}. */
export async function isRequestFromLlm(text, options = {}) {
  const prompt = [REQUEST.replaceAll('`', ''), 'Answer with JSON: {"request": true} or {"request": false}.', '', `message: ${text.slice(0, 4000)}`].join('\n');
  return (await askLlm(prompt, options)).request === true;
}

const EXPLAINED =
  'The change in `window` is part of doing `requirement`: it implements it, tests it, documents it as asked, ' +
  'or follows directly from a change the requirement makes, even partly or imperfectly. Judge what the change is for, ' +
  'not whether it is complete or correct. A change for anything else is not.';

/** Whether a window serves a requirement, for comparing with a gold label; never a label. */
export async function explainedFromDecisionModel(requirement, window, options = {}) {
  const state = {requirement, window: window.slice(0, 6000)};
  const data = await askDecisionModel(state, {explained: {type: 'noul', instructions: EXPLAINED}}, options);
  return (data.answers?.explained?.noul ?? 0) >= 0.5;
}

export async function explainedFromLlm(requirement, window, options = {}) {
  const prompt = [
    EXPLAINED.replaceAll('`', ''),
    `Requirement:\n${requirement}`,
    `Window:\n${window.slice(0, 6000)}`,
    'Answer with only a JSON object: {"explained": true} or {"explained": false}',
  ].join('\n\n');
  return (await askLlm(prompt, options)).explained === true;
}

const RELEVANT = 'This practice rule would change how a coding agent does the `request`: ';

/** Which of these candidate rules bear on a request, for comparing with gold ticks; never a label. */
export async function relevantRulesFromDecisionModel(text, rules, options = {}) {
  const questions = Object.fromEntries(rules.map((rule, i) => [`rule_${i}`, {type: 'noul', instructions: RELEVANT + rule.when}]));
  const data = await askDecisionModel({request: text.slice(0, 4000)}, questions, options);
  return new Set(rules.filter((rule, i) => (data.answers?.[`rule_${i}`]?.noul ?? 0) >= 0.5).map(rule => rule.id));
}

export async function relevantRulesFromLlm(text, rules, options = {}) {
  const prompt = [
    'A person typed this request to a coding agent. List the ids of the practice rules that would change how the agent does this work; leave out rules that are only loosely related.',
    `Request: ${JSON.stringify(text.slice(0, 4000))}`,
    'Rules:',
    ...rules.map(rule => `- ${rule.id}: ${rule.when}`),
    'Answer with only a JSON object: {"relevant": ["<rule id>", ...]}',
  ].join('\n');
  const ids = new Set(rules.map(rule => rule.id));
  return new Set(((await askLlm(prompt, options)).relevant ?? []).filter(id => ids.has(id)));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const privateDir = process.argv[2];
  if (!privateDir) {
    console.error('usage: node decision/label/prefill.mjs <private-dir>');
    process.exit(2);
  }
  console.log(`prefilled ${await prefillQueue(openPrivateDir(privateDir))} intents with ${DECISION_MODEL} and ${LLM}`);
}
