import assert from 'node:assert/strict';
import test from 'node:test';
import {lastReplies} from './turn_ends.mjs';

const person = text => ({type: 'user', message: {role: 'user', content: text}});
const reply = text => ({type: 'assistant', message: {role: 'assistant', content: [{type: 'text', text}]}});

test("each turn's last agent reply, its last 1,200 characters", () => {
  const rows = [person('Plan it.'), reply('Reading.'), reply('Plan: 1, 2, 3. Approve to proceed?'), person('Reply ok.'), reply('ok')];
  assert.deepEqual(lastReplies(rows, 'claude-code'), ['Plan: 1, 2, 3. Approve to proceed?', 'ok']);
  const long = 'y'.repeat(1500) + ' Which do you want?';
  assert.deepEqual(lastReplies([person('Go.'), reply(long)], 'claude-code'), [long.slice(-1200)]);
  assert.deepEqual(lastReplies([person('Go.')], 'claude-code'), [], 'a turn with no reply has none');
});

test('only a person\'s sessions count: Codex started from its TUI, Claude Code from its CLI', async () => {
  const {personSession} = await import('./turn_ends.mjs');
  assert.equal(personSession([{type: 'session_meta', payload: {originator: 'codex-tui'}}], 'codex'), true);
  assert.equal(personSession([{type: 'session_meta', payload: {originator: 'codex_exec'}}], 'codex'), false);
  assert.equal(personSession([{type: 'user', entrypoint: 'cli', message: {content: 'hi there you'}}], 'claude-code'), true);
  assert.equal(personSession([{type: 'user', entrypoint: 'sdk-cli', message: {content: 'judge this'}}], 'claude-code'), false);
});

test("Codex's memory citations are not part of a reply's words", () => {
  const cited = 'Which plan do you want?\n\n<oai-mem-citation>\n<citation_entries>\nMEMORY.md:1-2|note=[x]\n</citation_entries>\n</oai-mem-citation>';
  const rows = [{type: 'user', message: {role: 'user', content: 'Go.'}}, {type: 'assistant', message: {role: 'assistant', content: [{type: 'text', text: cited}]}}];
  assert.deepEqual(lastReplies(rows, 'claude-code'), ['Which plan do you want?']);
});

test("an Antigravity session a person ran has the person's own input; its plan reply is the turn's last", async () => {
  const {personSession} = await import('./turn_ends.mjs');
  const rows = [
    {source: 'USER_EXPLICIT', type: 'USER_INPUT', content: '<USER_REQUEST>\n/plan add a CONTRIBUTING.md\n</USER_REQUEST>'},
    {source: 'MODEL', type: 'PLANNER_RESPONSE', content: 'Decisions to Confirm: the licence. Please approve to proceed.'},
  ];
  assert.equal(personSession(rows, 'antigravity'), true);
  assert.equal(personSession(rows.slice(1), 'antigravity'), false);
  assert.deepEqual(lastReplies(rows, 'antigravity'), ['Decisions to Confirm: the licence. Please approve to proceed.']);
});

test("observation transcripts from the quick tier's small model give no turn ends", async () => {
  const fs = await import('node:fs');
  const os = await import('node:os');
  const path = await import('node:path');
  const {observedTranscripts} = await import('./turn_ends.mjs');
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'sense-turn-ends-'));
  for (const [run, profile] of [['observe-a', 'local'], ['observe-b', 'e2e']]) {
    fs.mkdirSync(path.join(root, run, 'codex-120x40'), {recursive: true});
    fs.writeFileSync(path.join(root, run, 'run.json'), JSON.stringify({model_profile: profile}));
    fs.writeFileSync(path.join(root, run, 'codex-120x40', 'transcript.jsonl'), '\n');
  }
  assert.deepEqual(observedTranscripts(root).map(f => path.relative(root, f)), [path.join('observe-b', 'codex-120x40', 'transcript.jsonl')]);
});
