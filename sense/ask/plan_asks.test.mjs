import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {askTime, candidateText, plansAt} from './plan_asks.mjs';

test("a plan's candidate text is its slug, its title and its first paragraph, cut to 300 characters", () => {
  const md = '# Weft fixes from real use\n\nThe owner\'s fixes\nfrom 2026-11-09.\n\n## Phase 1\n';
  assert.equal(candidateText('weft-harden', md), "weft-harden: Weft fixes from real use: The owner's fixes from 2026-11-09.");
  assert.equal(candidateText('x', `# T\n\n${'a'.repeat(400)}\n`).length, 'x: T: '.length + 300);
  assert.equal(candidateText('bare', 'no heading\n'), 'bare: bare: no heading');
});

test("an Ask's time is its ULID's", () => {
  assert.equal(new Date(askTime('ask_01M6ESJYFWXH70JS209G6WX9XS')).toISOString().slice(0, 10), '2026-11-02');
});

test('the plans a workspace held at a time come from its last commit before then', () => {
  const ws = fs.mkdtempSync(path.join(os.tmpdir(), 'plans-'));
  const git = (...args) => execFileSync('git', ['-C', ws, '-c', 'user.name=t', '-c', 'user.email=t@t', ...args], {env: {...process.env, GIT_COMMITTER_DATE: process.env.WHEN, GIT_AUTHOR_DATE: process.env.WHEN}});
  const commit = (when, files) => {
    for (const [f, text] of Object.entries(files)) { fs.mkdirSync(path.dirname(path.join(ws, f)), {recursive: true}); fs.writeFileSync(path.join(ws, f), text); }
    process.env.WHEN = when;
    git('add', '-A'); git('commit', '-qm', when);
  };
  git('init', '-q');
  commit('2026-11-01T00:00:00Z', {'plans/site/plan.md': '# Site\n\nThe homepage.\n', 'plans/site/notes.md': 'x'});
  commit('2026-11-05T00:00:00Z', {'plans/sense-harden/plan.md': '# sense-harden plan\n\nSense fixes.\n', 'plans/empty/README.md': 'no plan'});
  assert.deepEqual(plansAt(ws, Date.parse('2026-11-02T00:00:00Z')).map(p => p.slug), ['site']);
  assert.deepEqual(plansAt(ws, Date.parse('2026-11-06T00:00:00Z')), [
    {slug: 'sense-harden', title: 'sense-harden plan', candidate: 'sense-harden: sense-harden plan: Sense fixes.'},
    {slug: 'site', title: 'Site', candidate: 'site: Site: The homepage.'},
  ]);
  assert.deepEqual(plansAt(ws, Date.parse('2026-10-01T00:00:00Z')), []);
  fs.rmSync(ws, {recursive: true});
});

test('a plan on disk that was not yet committed counts from when its plan.md was made', () => {
  const ws = fs.mkdtempSync(path.join(os.tmpdir(), 'plans-'));
  execFileSync('git', ['-C', ws, 'init', '-q']);
  fs.mkdirSync(path.join(ws, 'plans', 'draft'), {recursive: true});
  fs.writeFileSync(path.join(ws, 'plans', 'draft', 'plan.md'), '# Draft\n\nNot committed yet.\n');
  const made = fs.statSync(path.join(ws, 'plans', 'draft', 'plan.md')).birthtimeMs;
  assert.deepEqual(plansAt(ws, made + 1000).map(p => p.candidate), ['draft: Draft: Not committed yet.']);
  assert.deepEqual(plansAt(ws, made - 60000), []);
  fs.rmSync(ws, {recursive: true});
});

test("a typed request's time is its first user row's with the same words", async () => {
  const {typedAt} = await import('./plan_asks.mjs');
  const rows = [
    {type: 'user', timestamp: '2026-11-01T10:00:00Z', message: {content: 'earlier words'}},
    {type: 'user', timestamp: '2026-11-02T09:30:00Z', message: {content: [{type: 'text', text: '  plan the update  '}]}},
    {type: 'user', timestamp: '2026-11-03T09:30:00Z', message: {content: 'plan the update'}},
  ];
  assert.equal(typedAt(rows, 'plan the update'), Date.parse('2026-11-02T09:30:00Z'));
  assert.equal(typedAt(rows, 'never typed'), null);
});
