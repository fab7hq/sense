#!/usr/bin/env node
/** A harness's own LLM reads every unique screen text from the screen alone, as `review.mjs`'s readers do: Codex
 *  (`codex exec`, gpt-6-luna through its ChatGPT sign-in) in a HostLab sample container, a batch of texts per call,
 *  with structured output. The owner, 2026-10-31: "if the performance of Jev is too bad, use LLM for labeling (codex:
 *  gpt-6-luna …)". Its answers are added to `<readings-dir>/teacher_codex.jsonl`, one line per text; texts already
 *  answered are skipped, so a run that stops can go on.
 *
 *    bin/hostlab sample node <sense>/decision/label/codex_reader.mjs <texts.jsonl> <readings-dir> [--limit N]
 *         [--only <sha-list.json>] [--batch 20] [--model gpt-6-luna] [--question screen|turn_end|plan]
 *
 *  Every question is `review.mjs`'s; a screen is read with the screen reading below, any other text as it is.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {QUESTIONS} from './review.mjs';

const SOURCE = 'teacher_codex';

/** How to read a terminal screen: the same for every text, about screens in general, never about one harness. */
const READING = [
  'Each screen is the bottom of a coding agent\'s terminal: some facts (harness, cursor, how long it has been quiet), then its last lines, oldest first.',
  'Judge the state the screen is in now, from its bottom: the status or spinner line, the footer and any dialog that is open. Earlier lines are history.',
  'A prompt the person typed is not a question the agent asks; a question is an open choice or input dialog waiting for an answer.',
].join('\n');

export function batchPrompt(batch, question = 'screen') {
  const q = QUESTIONS[question];
  const options = Object.entries(q.criteria).map(([c, d]) => `- ${c}: ${d}`).join('\n');
  const items = batch.map((t, i) => `=== ${i} ===\n${question === 'screen' ? t.text.replaceAll(' ↵ ', '\n') : t.text}`).join('\n\n');
  const reading = question === 'screen' ? `${READING}\n\n` : '';
  return `${reading}${q.instructions}\nOptions:\n${options}\n\nAnswer every item by its number with one option and your confidence in it, from 0 to 1.\n\n${items}\n`;
}

export function schema(n, question = 'screen') {
  return {
    type: 'object', additionalProperties: false, required: ['answers'],
    properties: {answers: {type: 'array', minItems: n, maxItems: n, items: {
      type: 'object', additionalProperties: false, required: ['item', 'choice', 'confidence'],
      properties: {item: {type: 'integer'}, choice: {type: 'string', enum: QUESTIONS[question].classes}, confidence: {type: 'number'}},
    }}},
  };
}

/** One batch through `codex exec`: read-only, no repository, its last message the structured answer. */
function askCodex(batch, model, dir, question) {
  const schemaFile = path.join(dir, 'schema.json');
  const out = path.join(dir, 'answer.json');
  fs.writeFileSync(schemaFile, JSON.stringify(schema(batch.length, question)));
  fs.rmSync(out, {force: true});
  const run = spawnSync('codex', [
    'exec', '--ephemeral', '--skip-git-repo-check', '--sandbox', 'read-only', '-m', model,
    '-c', 'model_provider="openai"', '-c', 'model_reasoning_effort="low"',
    '--output-schema', schemaFile, '-o', out, '-',
  ], {cwd: dir, input: batchPrompt(batch, question), encoding: 'utf8', timeout: 600000});
  if (run.status !== 0 || !fs.existsSync(out)) throw new Error(`codex exec ${run.status}: ${(run.stderr || '').slice(-300)}`);
  return JSON.parse(fs.readFileSync(out, 'utf8')).answers;
}

function arg(name, fallback) {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 ? process.argv[at + 1] : fallback;
}

async function main() {
  const [textsFile, readingsDir] = process.argv.slice(2, 4);
  if (!textsFile || !readingsDir) {
    console.error('usage: codex_reader.mjs <texts.jsonl> <readings-dir> [--limit N] [--only shas.json] [--batch 20] [--model gpt-6-luna] [--question screen|turn_end|plan]');
    process.exit(2);
  }
  const model = arg('model', 'gpt-6-luna');
  const question = arg('question', 'screen');
  if (!QUESTIONS[question]) { console.error(`unknown question ${question}`); process.exit(2); }
  const size = Number(arg('batch', 20));
  const out = path.join(readingsDir, `${SOURCE}.jsonl`);
  fs.mkdirSync(readingsDir, {recursive: true});
  const done = new Set(fs.existsSync(out) ? fs.readFileSync(out, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l).text_sha256) : []);
  const only = arg('only') ? new Set(JSON.parse(fs.readFileSync(arg('only'), 'utf8'))) : null;
  let texts = fs.readFileSync(textsFile, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
    .filter(t => !done.has(t.text_sha256) && (!only || only.has(t.text_sha256)));
  if (arg('limit')) texts = texts.slice(0, Number(arg('limit')));
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'reader-'));
  const failures = {count: 0, byCause: {}, first: null};
  const started = Date.now();
  let answered = 0;
  for (let i = 0; i < texts.length; i += size) {
    const batch = texts.slice(i, i + size);
    let answers = null;
    for (let attempt = 0; attempt < 3 && !answers; attempt++) {
      try { answers = askCodex(batch, model, dir, question); } catch (err) {
        const cause = String(err.message).split(':')[0];
        failures.byCause[cause] = (failures.byCause[cause] ?? 0) + 1;
        failures.first ??= String(err.message).slice(0, 300);
      }
    }
    if (!answers) { failures.count += batch.length; continue; }
    for (const a of answers) {
      const t = batch[a.item];
      if (!t || !QUESTIONS[question].classes.includes(a.choice)) { failures.count += 1; continue; }
      fs.appendFileSync(out, JSON.stringify({text_sha256: t.text_sha256, source: SOURCE, model, choice: a.choice, confidence: Number(a.confidence)}) + '\n');
      answered += 1;
    }
    console.error(`${Math.min(i + size, texts.length)}/${texts.length}`);
  }
  console.log(JSON.stringify({reader: 'codex', model, texts: texts.length, answered, failures, seconds: Math.round((Date.now() - started) / 1000)}));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) await main();
