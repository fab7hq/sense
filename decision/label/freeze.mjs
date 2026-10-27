/** Freezes the splits: the SHA-256 of each kind and split's sorted row ids, for As built.
 *
 *    node decision/label/freeze.mjs <rows.jsonl>...
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';

export function freezeSplits(rows) {
  const ids = {};
  for (const row of rows) ((ids[row.kind] ??= {})[row.split] ??= []).push(row.id);
  const frozen = {};
  for (const [kind, splits] of Object.entries(ids)) {
    frozen[kind] = {};
    for (const split of Object.keys(splits).sort()) {
      const sorted = splits[split].sort();
      frozen[kind][split] = {count: sorted.length, sha256: crypto.createHash('sha256').update(sorted.join('\n')).digest('hex')};
    }
  }
  return frozen;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const files = process.argv.slice(2);
  const rows = files.flatMap(file => fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line)));
  console.log(JSON.stringify(freezeSplits(rows), null, 1));
}
