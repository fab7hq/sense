#!/usr/bin/env node
/** A teacher reads every HostLab screen in a labelled dataset from the screen alone, and its answer is kept beside
 *  each row's own label. Every row where the two differ goes to `disagreements.jsonl` for the person who labels the
 *  gold set; nothing is resolved here. `python -m decision.label.conflicts` adds the screens rows label differently
 *  to the same file.
 *
 *    node decision/label/review.mjs <dataset-dir> <out-dir> [--teacher local|jev] [--limit N] [--budget USD] [--at-once K]
 *
 *  `local` (the default) is the free stand-in on the Mac's Ollama; `jev` is TypeSafe's Jev, paid, with its key in
 *  TYPESAFE_API_KEY. A Jev run whose estimated cost passes the budget stops before its first call.
 */
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {jevTeacher, localTeacher, refineWithTeacher, screenOnlyText} from './teacher.mjs';

// Jev bills input tokens only; a token is about 3 characters of screen text, and each call carries the
// question's instructions and criteria too.
const JEV_USD_PER_INPUT_TOKEN = 0.042 / 1e6;
const CHARS_PER_TOKEN = 3;
const QUESTION_TOKENS = 250;

/** The rows that are HostLab screens: neither the made-up canonical corpus nor the contrastive negatives. */
export function hostlabScreens(rows) {
  return rows.filter(r => r.label_source !== 'contrastive_synthetic' && !/:split\d+$/.test(r.scenario_id));
}

export function estimateUsd(rows) {
  const tokens = rows.reduce((n, r) => n + Math.ceil(screenOnlyText(r.frame).length / CHARS_PER_TOKEN) + QUESTION_TOKENS, 0);
  return {tokens, usd: tokens * JEV_USD_PER_INPUT_TOKEN};
}

/** The row's own label beside the teacher's reading, for a person to settle. */
export function disagreement(row) {
  const f = row.frame;
  return {
    kind: 'teacher', run_id: f.run_id, harness: f.harness, scenario: f.scenario, step_index: f.step_index, trigger: f.trigger,
    screen: screenOnlyText(f), rule: row.class_name, rule_source: row.label_source,
    teacher: row.teacher.choice, teacher_source: row.teacher.source, confidence: row.teacher.confidence,
  };
}

/** Agreement between the teacher and the rows' own labels, per harness and per own class. */
export function agreement(rows) {
  const out = {harness: {}, class: {}};
  for (const r of rows.filter(x => x.teacher)) {
    for (const [group, key] of [['harness', r.frame.harness], ['class', r.class_name]]) {
      const cell = (out[group][key] ??= {rows: 0, agree: 0});
      cell.rows += 1;
      if (r.teacher.choice === r.class_name) cell.agree += 1;
    }
  }
  for (const group of Object.values(out)) for (const cell of Object.values(group)) cell.rate = Number((cell.agree / cell.rows).toFixed(3));
  return out;
}

export async function review({rows, teacher, atOnce = 8}) {
  const out = new Array(rows.length);
  let next = 0;
  const worker = async () => {
    while (next < rows.length) {
      const i = next++;
      out[i] = await refineWithTeacher(rows[i], teacher);
    }
  };
  await Promise.all(Array.from({length: Math.min(atOnce, rows.length)}, worker));
  return out;
}

function arg(name, fallback) {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 ? process.argv[at + 1] : fallback;
}

async function main() {
  const [datasetDir, outDir] = process.argv.slice(2, 4);
  if (!datasetDir || !outDir) {
    console.error('usage: review.mjs <dataset-dir> <out-dir> [--teacher local|jev] [--limit N] [--budget USD] [--at-once K]');
    process.exit(2);
  }
  const kind = arg('teacher', 'local');
  const budget = Number(arg('budget', '10'));
  const limit = Number(arg('limit', '0'));
  const all = fs.readFileSync(path.join(datasetDir, 'labeled_surface.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l));
  const screens = hostlabScreens(all);
  const picked = limit > 0 ? screens.filter((_, i) => i % Math.ceil(screens.length / limit) === 0).slice(0, limit) : screens;
  const estimate = estimateUsd(picked);
  if (kind === 'jev' && estimate.usd > budget) {
    console.error(`[review] ${picked.length} screens would cost about $${estimate.usd.toFixed(2)}, past the $${budget} budget: no call made`);
    process.exit(3);
  }
  const teacher = kind === 'jev' ? jevTeacher({budgetUsd: budget}) : localTeacher();
  if (kind === 'local') teacher.timeoutMs = 120000;
  const started = Date.now();
  const reviewed = await review({rows: picked, teacher, atOnce: Number(arg('at-once', kind === 'jev' ? '8' : '2'))});
  const byFrame = new Map(reviewed.map((r, i) => [picked[i], r]));
  const merged = all.map(r => byFrame.get(r) ?? r);

  fs.mkdirSync(outDir, {recursive: true});
  const disagreements = reviewed.filter(r => r.teacher && r.teacher.choice !== r.class_name).map(disagreement);
  const write = (name, rows) => fs.writeFileSync(path.join(outDir, name), rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''));
  write('labeled_surface.jsonl', merged);
  // The screens rows label differently (`decision.label.conflicts`) stay; the teacher's lines are this run's.
  const listed = path.join(outDir, 'disagreements.jsonl');
  const sameScreen = fs.existsSync(listed)
    ? fs.readFileSync(listed, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).filter(r => r.kind === 'same_screen')
    : [];
  write('disagreements.jsonl', [...disagreements, ...sameScreen]);
  const answered = reviewed.filter(r => r.teacher).length;
  const summary = {
    teacher: teacher.source, model: teacher.model, screens: picked.length, answered,
    unanswered: picked.length - answered, failures: teacher.failures, input_tokens: teacher.inputTokens,
    estimated_usd: Number(estimate.usd.toFixed(4)), spent_usd: Number(teacher.spentUsd().toFixed(4)),
    disagreements: disagreements.length, agreement: agreement(reviewed), seconds: Math.round((Date.now() - started) / 1000),
  };
  fs.writeFileSync(path.join(outDir, 'review.json'), JSON.stringify(summary, null, 2) + '\n');
  console.log(JSON.stringify({...summary, agreement: undefined}));
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch(err => {
    console.error(err);
    process.exit(1);
  });
}
