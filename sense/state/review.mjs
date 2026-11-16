#!/usr/bin/env node
/** One reader reads every unique screen text from the screen alone (no hook, no scenario), and its answers are added
 *  to `<readings-dir>/<source>.jsonl`, one line per text. Texts it has already answered are skipped, so a run that
 *  stops can go on. `screen_gold.py` makes the texts and triages the readings.
 *
 *    node sense/state/review.mjs <screen_texts.jsonl> <readings-dir> --reader jev|llm|local-jev
 *         [--question screen|turn_end] [--limit N] [--budget USD] [--at-once 12]
 *
 *  `jev` (TYPESAFE_API_KEY) is paid and capped: a run whose estimated cost passes the budget stops before its first
 *  call, and the reader stops asking once the budget is spent. `llm` is the local Qwen on the Mac's Ollama, free.
 *  `local-jev` (clef on Ollama) is Jev's free stand-in, through the same path.
 */
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {askTeacher, jevTeacher, llmTeacher, localTeacher, QUESTIONS, SURFACE_SCREEN_QUESTION} from './teacher.mjs';

// Jev bills input tokens only; a token is about 3 characters of screen text, and each call also carries the
// question and the eight classes' criteria.
const JEV_USD_PER_INPUT_TOKEN = 0.042 / 1e6;
const CHARS_PER_TOKEN = 3;
const QUESTION_TOKENS = 300;

export const READERS = {
  jev: () => jevTeacher({budgetUsd: Infinity}),
  llm: () => llmTeacher(),
  'local-jev': () => localTeacher(),
};

export function estimateJevUsd(texts) {
  const tokens = texts.reduce((n, t) => n + Math.ceil(t.text.length / CHARS_PER_TOKEN) + QUESTION_TOKENS, 0);
  return {tokens, usd: tokens * JEV_USD_PER_INPUT_TOKEN};
}

/** Reads `texts` with `teacher`, `atOnce` at a time; each answer is handed to `onAnswer` as it comes. */
export {QUESTIONS};

export async function readTexts({texts, teacher, atOnce = 12, onAnswer, question = SURFACE_SCREEN_QUESTION}) {
  let next = 0;
  const worker = async () => {
    while (next < texts.length) {
      const t = texts[next++];
      const ans = await askTeacher(teacher, t.text, question.instructions, question.criteria);
      if (ans && question.classes.includes(ans.choice)) {
        onAnswer({text_sha256: t.text_sha256, source: teacher.source, model: teacher.model, choice: ans.choice, confidence: Number(ans.confidence ?? 0)});
      } else if (ans) {
        teacher.failures.count += 1;
        teacher.failures.byCause['not a class'] = (teacher.failures.byCause['not a class'] ?? 0) + 1;
      }
    }
  };
  await Promise.all(Array.from({length: Math.min(atOnce, texts.length)}, worker));
}

const readLines = file => (fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : []);

function arg(name, fallback) {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 ? process.argv[at + 1] : fallback;
}

async function main() {
  const [textsFile, readingsDir] = process.argv.slice(2, 4);
  const kind = arg('reader', 'local-jev');
  const question = QUESTIONS[arg('question', 'screen')];
  if (!textsFile || !readingsDir || !READERS[kind] || !question) {
    console.error('usage: review.mjs <texts.jsonl> <readings-dir> --reader jev|llm|local-jev [--question screen|turn_end] [--limit N] [--budget USD] [--at-once 12]');
    process.exit(2);
  }
  const teacher = READERS[kind]();
  if (kind !== 'jev') teacher.timeoutMs = 180000;
  const out = path.join(readingsDir, `${teacher.source}.jsonl`);
  const done = new Set(readLines(out).map(r => r.text_sha256));
  const limit = Number(arg('limit', '0'));
  const all = readLines(textsFile).filter(t => !done.has(t.text_sha256));
  const texts = limit > 0 ? all.filter((_, i) => i % Math.max(1, Math.floor(all.length / limit)) === 0).slice(0, limit) : all;
  const budget = Number(arg('budget', '1'));
  const estimate = estimateJevUsd(texts);
  if (kind === 'jev') {
    if (estimate.usd > budget) {
      console.error(`[review] ${texts.length} texts would cost about $${estimate.usd.toFixed(3)}, past the $${budget} cap: no call made`);
      process.exit(3);
    }
    teacher.budgetUsd = budget;
  }
  fs.mkdirSync(readingsDir, {recursive: true});
  const started = Date.now();
  let answered = 0;
  await readTexts({
    texts, teacher, question, atOnce: Number(arg('at-once', '12')),
    onAnswer: r => {
      answered += 1;
      fs.appendFileSync(out, JSON.stringify(r) + '\n');
    },
  });
  const summary = {
    reader: kind, source: teacher.source, model: teacher.model, texts: texts.length, answered, unanswered: texts.length - answered,
    calls: teacher.calls, input_tokens: teacher.inputTokens, output_tokens: teacher.outputTokens, failures: teacher.failures,
    estimated_jev_usd: Number(estimate.usd.toFixed(4)), spent_usd: Number(teacher.spentUsd().toFixed(4)),
    seconds: Math.round((Date.now() - started) / 1000),
  };
  fs.appendFileSync(path.join(readingsDir, 'runs.jsonl'), JSON.stringify({at: new Date().toISOString(), ...summary}) + '\n');
  console.log(JSON.stringify(summary));
  if (teacher.spentUsd() >= teacher.budgetUsd) console.error(`[review] the $${budget} cap is spent: stopped`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch(err => {
    console.error(err);
    process.exit(1);
  });
}
