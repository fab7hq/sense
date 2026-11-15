import assert from 'node:assert/strict';
import test from 'node:test';
import {validateLabelRow} from '../core/schema.mjs';

const ASK = {
  kind: 'ask',
  id: 'a_001',
  text: 'add a CSV export to the report page',
  task: ['implement'],
  result: 'workspace_change',
  effects: ['read', 'write'],
  route: 'goal',
  route_ambiguous: false,
  source: 'owner',
  split: 'train',
};
const RULE = {kind: 'rule', id: 'r_001', ask: 'a_001', rule: 'practice.yagni', relevant: true, source: 'owner', split: 'train'};
const WINDOW = {
  kind: 'window',
  id: 'w_001',
  requirement: 'the export button downloads a CSV',
  window: 'src/report.js: exportCsv()',
  dag: {link_score: 3.1, edge: 'tests', class: 'code', changed: 12},
  explained: true,
  source: 'paper',
  split: 'test',
};

test('valid ask, rule and window rows pass', () => {
  assert.deepEqual(validateLabelRow(ASK), []);
  assert.deepEqual(validateLabelRow(RULE), []);
  assert.deepEqual(validateLabelRow(WINDOW), []);
  assert.deepEqual(validateLabelRow({...ASK, source: 'template', pair_id: 'p_export'}), []);
  assert.deepEqual(validateLabelRow({...ASK, route_ambiguous: true, accepted_routes: ['goal', 'plan']}), []);
  assert.deepEqual(validateLabelRow({...ASK, source: 'harness'}), [], 'the gold set is labelled by the current harness');
});

test('a row with a model source fails', () => {
  for (const source of ['teacher_local', 'hook_exact', 'contrastive_synthetic', 'claude', 'llm']) {
    assert.ok(validateLabelRow({...ASK, source}).length > 0, source);
    assert.ok(validateLabelRow({...RULE, source}).length > 0, source);
    assert.ok(validateLabelRow({...WINDOW, source}).length > 0, source);
  }
});

test('a row with an unknown class fails', () => {
  assert.ok(validateLabelRow({...ASK, task: ['implement', 'deploy']}).length > 0);
  assert.ok(validateLabelRow({...ASK, task: []}).length > 0);
  assert.ok(validateLabelRow({...ASK, result: 'patch'}).length > 0);
  assert.ok(validateLabelRow({...ASK, effects: ['network']}).length > 0);
  assert.ok(validateLabelRow({...ASK, route: 'human_handoff'}).length > 0);
  assert.ok(validateLabelRow({...RULE, relevant: 'yes'}).length > 0);
  assert.ok(validateLabelRow({...WINDOW, explained: 1}).length > 0);
  assert.ok(validateLabelRow({...ASK, kind: 'intent'}).length > 0);
});

test('a row with a missing or unknown split fails', () => {
  for (const row of [ASK, RULE, WINDOW]) {
    const {split, ...noSplit} = row;
    assert.ok(validateLabelRow(noSplit).length > 0, row.kind);
    assert.ok(validateLabelRow({...row, split: 'validation'}).length > 0, row.kind);
  }
});

test('template rows are train only', () => {
  assert.ok(validateLabelRow({...ASK, source: 'template', split: 'test'}).length > 0);
  assert.ok(validateLabelRow({...ASK, source: 'template', split: 'calibration'}).length > 0);
});

test('an ambiguous route names the two routes the labeller would accept', () => {
  assert.ok(validateLabelRow({...ASK, route_ambiguous: true}).length > 0);
  assert.ok(validateLabelRow({...ASK, route_ambiguous: true, accepted_routes: ['goal']}).length > 0);
  assert.ok(validateLabelRow({...ASK, route_ambiguous: true, accepted_routes: ['plan', 'review']}).length > 0);
});

test('missing text, ids and references fail', () => {
  assert.ok(validateLabelRow({...ASK, text: ''}).length > 0);
  assert.ok(validateLabelRow({...ASK, id: ''}).length > 0);
  assert.ok(validateLabelRow({...RULE, ask: ''}).length > 0);
  assert.ok(validateLabelRow({...RULE, rule: ''}).length > 0);
  assert.ok(validateLabelRow({...WINDOW, requirement: ''}).length > 0);
  assert.ok(validateLabelRow({...WINDOW, dag: null}).length > 0);
});
