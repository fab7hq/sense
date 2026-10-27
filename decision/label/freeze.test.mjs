import assert from 'node:assert/strict';
import test from 'node:test';
import {freezeSplits} from './freeze.mjs';

const rows = [
  {kind: 'ask', id: 'a_2', split: 'train'},
  {kind: 'ask', id: 'a_1', split: 'train'},
  {kind: 'ask', id: 'a_3', split: 'test'},
  {kind: 'rule', id: 'r_1', split: 'train'},
];

test('each kind and split is frozen by the SHA-256 of its sorted row ids', () => {
  const frozen = freezeSplits(rows);
  assert.equal(frozen.ask.train.count, 2);
  assert.match(frozen.ask.train.sha256, /^[0-9a-f]{64}$/);
  assert.equal(frozen.ask.test.count, 1);
  assert.equal(frozen.rule.train.count, 1);
  assert.deepEqual(freezeSplits([...rows].reverse()), frozen, 'row order does not change a digest');
  const grown = freezeSplits([...rows, {kind: 'ask', id: 'a_4', split: 'train'}]);
  assert.notEqual(grown.ask.train.sha256, frozen.ask.train.sha256);
  assert.equal(grown.ask.test.sha256, frozen.ask.test.sha256);
});
