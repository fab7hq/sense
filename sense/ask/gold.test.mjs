import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {writeGold} from './gold.mjs';
import {validateLabelJsonlFile} from '../core/schema.mjs';

function privateDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gold-'));
  fs.mkdirSync(path.join(dir, 'queue'));
  fs.writeFileSync(path.join(dir, 'queue', 'intents.jsonl'), [
    JSON.stringify({id: 'a_1', text: 'add dark mode', from: 'ask_1'}),
    JSON.stringify({id: 'a_2', text: 'how does sync work?', from: 'ask_2'}),
  ].join('\n') + '\n');
  fs.writeFileSync(path.join(dir, 'queue', 'windows.jsonl'), JSON.stringify({id: 'w_1', eval: 'evl_1', requirement_id: 'r1', requirement: 'Add a', window: '+a', dag: {class: 'code'}}) + '\n');
  return dir;
}

const RULES = [{id: 'practice.kiss', task: ['implement']}, {id: 'practice.yagni', task: ['implement']}, {id: 'practice.knuth', task: ['plan']}];

test('harness decisions become harness rows, with a rule row for every candidate', () => {
  const dir = privateDir();
  const decisions = [
    {kind: 'ask', id: 'a_1', task: ['implement'], result: 'workspace_change', effects: ['read', 'write'], route: 'plan', rules: ['practice.kiss']},
    {kind: 'window', id: 'w_1', explained: true},
  ];
  assert.deepEqual(writeGold(dir, decisions, RULES), {ask: 1, rule: 2, window: 1});
  const asks = validateLabelJsonlFile(path.join(dir, 'labels', 'ask.jsonl'));
  assert.deepEqual(asks.errors, []);
  assert.equal(asks.rows[0].source, 'harness');
  const rules = validateLabelJsonlFile(path.join(dir, 'labels', 'rule.jsonl'));
  assert.deepEqual(rules.rows.map(r => [r.rule, r.relevant]), [['practice.kiss', true], ['practice.yagni', false]]);
  const windows = validateLabelJsonlFile(path.join(dir, 'labels', 'window.jsonl'));
  assert.equal(windows.rows[0].source, 'harness');
  assert.equal(windows.rows[0].explained, true);
});

test('nothing is written when a decision is invalid, unknown, or ticks a rule that is not a candidate', () => {
  for (const bad of [
    {kind: 'ask', id: 'a_1', task: ['deploy'], result: 'workspace_change', effects: ['read'], route: 'plan', rules: []},
    {kind: 'ask', id: 'a_9', task: ['question'], result: 'answer', effects: ['read'], route: 'direct', rules: []},
    {kind: 'ask', id: 'a_2', task: ['question'], result: 'answer', effects: ['read'], route: 'direct', rules: ['practice.kiss']},
  ]) {
    const dir = privateDir();
    assert.throws(() => writeGold(dir, [bad], RULES));
    assert.equal(fs.existsSync(path.join(dir, 'labels')), false, JSON.stringify(bad));
  }
});

test('an intent already labelled is not written twice', () => {
  const dir = privateDir();
  const decision = {kind: 'ask', id: 'a_2', task: ['question'], result: 'answer', effects: ['read'], route: 'direct', rules: []};
  writeGold(dir, [decision], RULES);
  assert.throws(() => writeGold(dir, [decision], RULES), /already labelled/);
});
