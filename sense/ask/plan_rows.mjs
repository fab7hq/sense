/** The plan head's rows from HostLab's generated Asks (`hostlab/bin/hostlab generate plan-asks`): each kept Ask × its
 *  plan, every plan it shares a word with (hard negatives), and up to 8 others, split by workspace.
 *
 *    node sense/ask/plan_rows.mjs <gen-plan-asks-dir> <private-dir>
 *
 *  Writes <private-dir>/queue/plan_generated.jsonl, candidates for the triage (pipeline §4).
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {openPrivateDir} from '../core/private.mjs';

const OTHERS = 8;
const STOPWORDS = new Set('the a an and or of to in on for with from into this that these those it its is are be as at by plan plans'.split(' '));
const words = text => new Set(text.toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length >= 4 && !STOPWORDS.has(w)));
const sha = text => crypto.createHash('sha256').update(text).digest();

/** Each workspace's split: the one with the most plans is test, so S6 meets the largest list; the next is
 *  calibration; the rest train. A workspace's plans never straddle two splits. */
export function workspaceSplits(workspaces) {
  const bySize = [...workspaces].sort((a, b) => b.plans.length - a.plans.length || a.name.localeCompare(b.name));
  return Object.fromEntries(bySize.map((w, i) => [w.name, i === 0 ? 'test' : i === 1 ? 'calibration' : 'train']));
}

/** An Ask's pair rows: its plan, the plans it shares a word with, and up to 8 others chosen by its text; a test Ask
 *  is paired with every plan, as Weft reads them. */
export function pairRows(ask, plans, split) {
  const said = words(ask.text);
  const shares = p => [...words(`${p.slug} ${p.title}`)].some(w => said.has(w));
  if (split === 'test') return plans.map(p => pairRow(ask, p, split));
  const kept = plans.filter(p => p.slug === ask.belongs || shares(p));
  const others = plans.filter(p => !kept.includes(p)).sort((a, b) => sha(ask.text + a.slug).compare(sha(ask.text + b.slug))).slice(0, OTHERS);
  return [...kept, ...others].map(p => pairRow(ask, p, split));
}

function pairRow(ask, p, split) {
  const askId = `a_${sha(ask.text).toString('hex').slice(0, 16)}`;
  return {
    kind: 'plan', id: `p_${sha(askId + ask.workspace + p.slug).toString('hex').slice(0, 16)}`, ask: askId, text: ask.text,
    plan: p.slug, title: p.title, candidate: `${p.slug}: ${p.title}: ${String(p.paragraph).slice(0, 300)}`,
    belongs: p.slug === ask.belongs, case: ask.case, source: 'harness', split, workspace: ask.workspace, writer: ask.harness,
  };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [genDir, privateDir] = process.argv.slice(2);
  const listed = JSON.parse(fs.readFileSync(path.join(genDir, 'workspaces.json'), 'utf8'));
  const workspaces = Object.fromEntries(listed.map(w => [w.name, w.plans]));
  const splits = workspaceSplits(listed);
  const asks = fs.readFileSync(path.join(genDir, 'asks.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).filter(a => !a.dropped);
  const rows = asks.flatMap(a => pairRows(a, workspaces[a.workspace], splits[a.workspace]));
  const out = path.join(openPrivateDir(privateDir), 'queue', 'plan_generated.jsonl');
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r)).join('\n') + '\n', {mode: 0o600});
  console.log(`${asks.length} Asks, ${rows.length} pairs (${rows.filter(r => r.belongs).length} positive) -> ${out}`);
}
