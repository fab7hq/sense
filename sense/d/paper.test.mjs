import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {paperWindowRows} from './paper.mjs';
import {splitFor} from '../core/splits.mjs';
import {validateLabelRow} from '../core/schema.mjs';

function fixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'paper-'));
  const labels = path.join(root, 'labels');
  fs.mkdirSync(labels);
  fs.writeFileSync(path.join(labels, 'I01.json'), JSON.stringify({
    schema: 'bench.natural/1',
    instance: 'I01',
    windows: {
      w_a: {serves: ['plan#1'], follows_from: null},
      w_b: {serves: [], follows_from: 'w_a'},
      w_c: {serves: [], follows_from: null, unexplained: true},
    },
  }));
  const evalDir = path.join(root, 'runs', 'paper-verify-I01-abc-1', 'ws', 'weft', '.fab7', 'rf', 'evals', 'evl_1');
  fs.mkdirSync(evalDir, {recursive: true});
  fs.writeFileSync(path.join(evalDir, 'windows.json'), JSON.stringify({windows: {w_a: '--- a.rs\n+a', w_b: '--- b.rs\n+b', w_c: '--- c.rs\n+c', w_x: '--- x.rs'}}));
  fs.writeFileSync(path.join(evalDir, 'evidence.json'), JSON.stringify({
    obligations: [
      {id: 'plan#1', text: 'Add a', done_when: 'a is tested'},
      {id: 'plan#2', text: 'Add b', done_when: 'b is tested'},
    ],
    windows: ['w_a', 'w_b', 'w_c', 'w_x'].map(id => ({id, path: `${id}.rs`, class: 'code', changed: 3})),
  }));
  return {labels, runs: path.join(root, 'runs')};
}

test('each labelled window becomes one paper row per requirement of its instance', () => {
  const {labels, runs} = fixture();
  const rows = paperWindowRows(labels, runs);
  assert.equal(rows.length, 6, 'three labelled windows × two requirements; w_x has no label');
  for (const row of rows) {
    assert.deepEqual(validateLabelRow(row), [], JSON.stringify(row));
    assert.equal(row.source, 'paper');
    assert.equal(row.eval, 'I01');
    assert.equal(row.split, splitFor(`I01:${row.requirement_id}`));
  }
  const explained = rows.filter(r => r.explained).map(r => `${r.window_id}:${r.requirement_id}`);
  assert.deepEqual(explained.sort(), ['w_a:plan#1', 'w_b:plan#1'], 'a window that follows from another serves what that one serves');
  const a = rows.find(r => r.window_id === 'w_a' && r.requirement_id === 'plan#1');
  assert.match(a.requirement, /Add a/);
  assert.match(a.requirement, /a is tested/);
  assert.equal(a.window, '--- a.rs\n+a');
  assert.deepEqual(a.dag, {class: 'code', changed: 3, path: 'w_a.rs'});
  assert.equal(new Set(rows.map(r => r.id)).size, rows.length);
});

test('an instance with no Eval run holding its windows is an error', () => {
  const {labels} = fixture();
  assert.throws(() => paperWindowRows(labels, fs.mkdtempSync(path.join(os.tmpdir(), 'no-runs-'))), /I01/);
});
