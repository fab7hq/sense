import assert from 'node:assert/strict';
import test from 'node:test';
import {pairRows, workspaceSplit} from './plan_rows.mjs';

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

test('a workspace goes to one split, the same every time', () => {
  assert.equal(workspaceSplit('notes'), workspaceSplit('notes'));
  const splits = new Set(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j'].map(workspaceSplit));
  assert.ok([...splits].every(s => ['train', 'calibration', 'test'].includes(s)));
});
