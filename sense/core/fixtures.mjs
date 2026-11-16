/** A job's fixture in `data/` (spec/data.md §2), as `fixtures.py` reads it: a prompt's `{slots}` filled, and a schema's
 *  `"$name"` values (counts, lists) filled for one call. */
import fs from 'node:fs';

const DATA = new URL('../../data/', import.meta.url);

export function readData(rel) {
  return fs.readFileSync(new URL(rel, DATA), 'utf8');
}

export function prompt(rel, slots) {
  return readData(rel).replace(/\{(\w+)\}/g, (all, name) => (name in slots ? String(slots[name]) : all));
}

export function fill(node, values) {
  if (Array.isArray(node)) return node.map(v => fill(v, values));
  if (node && typeof node === 'object') return Object.fromEntries(Object.entries(node).map(([k, v]) => [k, fill(v, values)]));
  if (typeof node === 'string' && node.startsWith('$')) {
    if (!(node.slice(1) in values)) throw new Error(`the schema needs ${node}`);
    return values[node.slice(1)];
  }
  return node;
}

export function schema(rel, values) {
  return fill(JSON.parse(readData(rel)), values);
}
