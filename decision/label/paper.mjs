/** Imports the paper's human-adjudicated hunk labels as `paper` window rows.
 *  Each labelled window is paired with every requirement of its instance: explained when the window,
 *  or the window it follows from, serves that requirement. The diffs and window facts come from an
 *  Eval of the instance under the HostLab runs.
 *
 *    node decision/label/paper.mjs <labels-dir> <runs-dir> <out.jsonl>
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {splitFor} from './rows.mjs';

const readJson = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const hash = text => crypto.createHash('sha256').update(text).digest('hex').slice(0, 12);

/** The first verify run of the instance whose Eval holds every labelled window. */
function findEval(runsDir, instance, windowIds) {
  const runs = fs.readdirSync(runsDir).filter(name => name.startsWith(`paper-verify-${instance}-`)).sort();
  for (const run of runs) {
    const ws = path.join(runsDir, run, 'ws');
    if (!fs.existsSync(ws)) continue;
    for (const repo of fs.readdirSync(ws)) {
      const evals = path.join(ws, repo, '.fab7', 'rf', 'evals');
      if (!fs.existsSync(evals)) continue;
      for (const id of fs.readdirSync(evals)) {
        const dir = path.join(evals, id);
        if (!fs.existsSync(path.join(dir, 'windows.json'))) continue;
        const diffs = readJson(path.join(dir, 'windows.json')).windows;
        if (windowIds.every(w => w in diffs)) return {dir, diffs, evidence: readJson(path.join(dir, 'evidence.json'))};
      }
    }
  }
  throw new Error(`no Eval under ${runsDir} holds the labelled windows of ${instance}`);
}

export function paperWindowRows(labelsDir, runsDir) {
  const rows = [];
  for (const file of fs.readdirSync(labelsDir).filter(f => f.endsWith('.json')).sort()) {
    const labels = readJson(path.join(labelsDir, file));
    const windowIds = Object.keys(labels.windows).sort();
    if (windowIds.length === 0) continue;
    const {diffs, evidence} = findEval(runsDir, labels.instance, windowIds);
    const facts = Object.fromEntries(evidence.windows.map(w => [w.id, {class: w.class, changed: w.changed, path: w.path}]));
    const serves = id => {
      const label = labels.windows[id];
      const followed = label.follows_from ? labels.windows[label.follows_from]?.serves ?? [] : [];
      return new Set([...label.serves, ...followed]);
    };
    for (const windowId of windowIds) {
      for (const requirement of evidence.obligations) {
        rows.push({
          kind: 'window',
          id: `w_${labels.instance}_${windowId}_${hash(requirement.id)}`,
          eval: labels.instance,
          requirement_id: requirement.id,
          requirement: `${requirement.text}\nDone when: ${requirement.done_when}`,
          window_id: windowId,
          window: diffs[windowId],
          dag: facts[windowId],
          explained: serves(windowId).has(requirement.id),
          source: 'paper',
          split: splitFor(`${labels.instance}:${requirement.id}`),
        });
      }
    }
  }
  return rows;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [labelsDir, runsDir, out] = process.argv.slice(2);
  if (!out) {
    console.error('usage: node decision/label/paper.mjs <labels-dir> <runs-dir> <out.jsonl>');
    process.exit(2);
  }
  const rows = paperWindowRows(labelsDir, runsDir);
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''));
  console.log(`wrote ${rows.length} paper window rows (${rows.filter(r => r.explained).length} explained) to ${out}`);
}
