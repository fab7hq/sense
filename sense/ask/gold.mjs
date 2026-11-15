/** Writes the gold set the current harness labelled as `harness` rows in the private folder.
 *  A decision names an intent or window from the queue; an intent's rule ticks name the rules that
 *  bear on it, and every other candidate rule becomes a `relevant: false` row.
 *
 *    node sense/ask/gold.mjs <private-dir> <decisions.jsonl> [--practices <dir>]
 */
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {appendJsonl, readJsonl} from '../core/jsonl.mjs';
import {candidateRules, loadRules} from './practices.mjs';
import {openPrivateDir} from '../core/private.mjs';
import {askRows, windowRow} from './rows.mjs';
import {validateLabelRow} from '../core/schema.mjs';

const DEFAULT_PRACTICES = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..', 'fab7', 'products', 'ringframe', 'config', 'deltas', 'practices');

function rowsFor(decision, queued, rules) {
  const item = queued.get(decision.id);
  if (!item) throw new Error(`${decision.id} is not in the queue`);
  if (decision.kind === 'window') return {window: [windowRow(item, decision.explained, 'harness')]};
  const candidates = candidateRules(rules, decision.task ?? []).map(rule => rule.id);
  const stray = (decision.rules ?? []).filter(id => !candidates.includes(id));
  if (stray.length > 0) throw new Error(`${decision.id} ticks rules that are not candidates: ${stray.join(', ')}`);
  const ticks = Object.fromEntries(candidates.map(id => [id, decision.rules.includes(id)]));
  const {ask, rules: ruleRows} = askRows(item, decision, ticks, 'harness');
  return {ask: [ask], rule: ruleRows};
}

/** Validates every decision first, then appends; returns how many rows of each kind were written. */
export function writeGold(privateDir, decisions, rules) {
  const file = kind => path.join(privateDir, 'labels', `${kind}.jsonl`);
  const queued = new Map(
    [...readJsonl(path.join(privateDir, 'queue', 'intents.jsonl')), ...readJsonl(path.join(privateDir, 'queue', 'windows.jsonl'))].map(item => [item.id, item]),
  );
  const done = new Set([...readJsonl(file('ask')), ...readJsonl(file('window'))].map(row => row.id));
  const byKind = {ask: [], rule: [], window: []};
  for (const decision of decisions) {
    if (done.has(decision.id)) throw new Error(`${decision.id} is already labelled`);
    done.add(decision.id);
    for (const [kind, rows] of Object.entries(rowsFor(decision, queued, rules))) byKind[kind].push(...rows);
  }
  const errors = Object.values(byKind).flat().flatMap(row => validateLabelRow(row).map(e => `${row.id}: ${e}`));
  if (errors.length > 0) throw new Error(errors.join('\n'));
  for (const [kind, rows] of Object.entries(byKind)) if (rows.length > 0) appendJsonl(file(kind), rows);
  return Object.fromEntries(Object.entries(byKind).map(([kind, rows]) => [kind, rows.length]));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [privateDir, decisionsFile, flag, practices] = process.argv.slice(2);
  if (!decisionsFile) {
    console.error('usage: node sense/ask/gold.mjs <private-dir> <decisions.jsonl> [--practices <dir>]');
    process.exit(2);
  }
  const rules = loadRules(flag === '--practices' ? practices : DEFAULT_PRACTICES);
  console.log(JSON.stringify(writeGold(openPrivateDir(privateDir), readJsonl(decisionsFile), rules)));
}
