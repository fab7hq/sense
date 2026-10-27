/** Builds window pairs for the gold set from an Eval: each sampled code or test window with the
 *  requirement that shares the most words with its diff, and one other requirement, so the queue
 *  holds both likely and unlikely pairs. The choice of pairs is never a label.
 *
 *    node decision/label/windows.mjs <private-dir> <eval-dir> <eval-name> <windows>
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {appendJsonl, readJsonl} from './jsonl.mjs';
import {openPrivateDir} from './private.mjs';

const readJson = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const hash = text => crypto.createHash('sha256').update(text).digest('hex');
const STOPWORDS = new Set(['with', 'that', 'this', 'from', 'when', 'each', 'into', 'only', 'then', 'they', 'have', 'does', 'what', 'none']);
const words = text => new Set((text.toLowerCase().match(/[a-z0-9]{4,}/g) ?? []).filter(w => !STOPWORDS.has(w)));

function overlap(a, b) {
  let shared = 0;
  for (const word of a) if (b.has(word)) shared++;
  return shared;
}

export function windowPairs(evalDir, evalName, maxWindows) {
  const diffs = readJson(path.join(evalDir, 'windows.json')).windows;
  const {obligations, windows} = readJson(path.join(evalDir, 'evidence.json'));
  const requirements = obligations.map(o => ({id: o.id, text: `${o.text}\nDone when: ${o.done_when}`}));
  if (requirements.length < 2) return [];
  const sampled = windows
    .filter(w => (w.class === 'code' || w.class === 'test') && diffs[w.id])
    .sort((a, b) => hash(a.id).localeCompare(hash(b.id)))
    .slice(0, maxWindows);
  const pairs = [];
  for (const window of sampled) {
    const diffWords = words(diffs[window.id]);
    const ranked = requirements
      .map((requirement, index) => ({requirement, score: overlap(words(requirement.text), diffWords), index}))
      .sort((a, b) => b.score - a.score || a.index - b.index);
    const others = ranked.slice(1);
    const other = others[parseInt(hash(window.id).slice(0, 8), 16) % others.length];
    for (const {requirement} of [ranked[0], other]) {
      pairs.push({
        id: `w_${evalName}_${window.id}_${hash(requirement.id).slice(0, 12)}`,
        eval: evalName,
        requirement_id: requirement.id,
        requirement: requirement.text,
        window_id: window.id,
        window: diffs[window.id],
        dag: {class: window.class, changed: window.changed, path: window.path},
      });
    }
  }
  return pairs;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [privateDir, evalDir, evalName, maxWindows] = process.argv.slice(2);
  if (!maxWindows) {
    console.error('usage: node decision/label/windows.mjs <private-dir> <eval-dir> <eval-name> <windows>');
    process.exit(2);
  }
  const queueFile = path.join(openPrivateDir(privateDir), 'queue', 'windows.jsonl');
  const queued = new Set(readJsonl(queueFile).map(item => item.id));
  const fresh = windowPairs(evalDir, evalName, Number(maxWindows)).filter(pair => !queued.has(pair.id));
  appendJsonl(queueFile, fresh);
  console.log(`${evalName}: ${fresh.length} new window pairs`);
}
