/** Reading and appending JSON Lines files. */
import fs from 'node:fs';
import path from 'node:path';

export function readJsonl(file) {
  if (!fs.existsSync(file)) return [];
  return fs
    .readFileSync(file, 'utf8')
    .split('\n')
    .filter(line => line.trim())
    .map(line => JSON.parse(line));
}

export function appendJsonl(file, rows) {
  fs.mkdirSync(path.dirname(file), {recursive: true, mode: 0o700});
  fs.appendFileSync(file, rows.map(row => JSON.stringify(row) + '\n').join(''));
}
