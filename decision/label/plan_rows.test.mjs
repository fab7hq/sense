import assert from 'node:assert/strict';
import test from 'node:test';
import {pairRows, workspaceSplits} from './plan_rows.mjs';

const plans = ['auth-harden', 'sync-engine', 'release-1-2', 'editor', 'billing', 'search', 'export', 'themes', 'backup', 'invite', 'audit']
  .map(slug => ({slug, title: `${slug} title`, paragraph: `About ${slug}.`}));

test("an Ask's pairs: its plan, every plan it shares a word with, and up to 8 others", () => {
  const ask = {workspace: 'notes', harness: 'codex', case: 'continues', text: 'harden the sync when devices reconnect', belongs: 'sync-engine'};
  const rows = pairRows(ask, plans, 'train');
  const by = Object.fromEntries(rows.map(r => [r.plan, r.belongs]));
  assert.equal(by['sync-engine'], true);
  assert.equal(by['auth-harden'], false, 'shares "harden": a hard negative is always kept');
  assert.equal(rows.filter(r => r.belongs).length, 1);
  assert.equal(rows.length, 2 + 8);
  assert.ok(rows.every(r => r.kind === 'plan' && r.split === 'train' && r.case === 'continues' && r.candidate.startsWith(`${r.plan}: `)));
});

test('the workspace with the most plans is test and the next calibration, so test has the largest plan list', () => {
  const ws = [{name: 'notes', plans: plans.slice(0, 3)}, {name: 'game', plans}, {name: 'shop', plans: plans.slice(0, 5)}, {name: 'cli', plans: plans.slice(0, 2)}];
  assert.deepEqual(workspaceSplits(ws), {game: 'test', shop: 'calibration', notes: 'train', cli: 'train'});
});

test('a test Ask is paired with every plan of its workspace, as Weft reads them', () => {
  const ask = {workspace: 'game', harness: 'grok', case: 'unrelated', text: 'what does the config loader do?', belongs: null};
  assert.equal(pairRows(ask, plans, 'test').length, plans.length);
  assert.equal(pairRows(ask, plans, 'train').length, 8);
});
