import assert from 'node:assert/strict';
import test from 'node:test';
import {validateLabelRow} from '../core/schema.mjs';
import {templateRows} from './templates.mjs';

const rows = templateRows();

test('about 3,000 template intents, every row valid, all train', () => {
  assert.ok(rows.length >= 2700 && rows.length <= 3300, `${rows.length} rows`);
  for (const row of rows) {
    assert.deepEqual(validateLabelRow(row), [], JSON.stringify(row));
    assert.equal(row.source, 'template');
    assert.equal(row.split, 'train');
  }
});

test('ids and texts are unique, and generation is deterministic', () => {
  assert.equal(new Set(rows.map(r => r.id)).size, rows.length);
  assert.equal(new Set(rows.map(r => r.text)).size, rows.length);
  assert.deepEqual(templateRows(), rows);
});

test('every class of every output has template intents', () => {
  const seen = {task: new Set(), result: new Set(), effects: new Set(), route: new Set()};
  for (const row of rows) {
    row.task.forEach(t => seen.task.add(t));
    row.effects.forEach(e => seen.effects.add(e));
    seen.result.add(row.result);
    seen.route.add(row.route);
  }
  assert.equal(seen.task.size, 9);
  assert.equal(seen.result.size, 5);
  assert.equal(seen.effects.size, 4);
  assert.equal(seen.route.size, 4);
});

test('near-miss pairs share a pair_id and differ in at least one label', () => {
  const pairs = new Map();
  for (const row of rows.filter(r => r.pair_id)) pairs.set(row.pair_id, [...(pairs.get(row.pair_id) ?? []), row]);
  assert.ok(pairs.size >= 300, `${pairs.size} pairs`);
  for (const [id, members] of pairs) {
    assert.equal(members.length, 2, id);
    const [a, b] = members.map(({task, result, effects, route}) => JSON.stringify({task, result, effects, route}));
    assert.notEqual(a, b, id);
  }
});

test('a plan written as a document is both plan and document; asking about dead code is a review', () => {
  const byText = new Map(rows.map(r => [r.text, r]));
  assert.deepEqual(byText.get('draft a plan document for a CSV export for reports').task, ['plan', 'document']);
  assert.deepEqual(byText.get('write the design doc and steps for a CSV export for reports').task, ['plan', 'document']);
  assert.deepEqual(byText.get('write a plan for a CSV export for reports under plans/').task, ['plan']);
  const deadCode = byText.get('does the login page have any dead code?');
  assert.deepEqual([deadCode.task, deadCode.result, deadCode.route], [['review'], 'evidence', 'review']);
});
