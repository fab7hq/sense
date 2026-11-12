/** The owner's private folder: outside the repository, readable by the owner only. */
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

export function openPrivateDir(dir) {
  const resolved = path.resolve(dir);
  if (resolved === REPO || resolved.startsWith(REPO + path.sep)) {
    throw new Error(`the private folder must be outside the repository: ${resolved}`);
  }
  fs.mkdirSync(resolved, {recursive: true, mode: 0o700});
  fs.chmodSync(resolved, 0o700);
  return resolved;
}
