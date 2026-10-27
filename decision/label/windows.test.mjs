import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {windowPairs} from './windows.mjs';

function evalDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'eval-'));
  const diffs = {
    w_seat: '--- src/seats.rs\n+fn count_seats(keys: &[Key]) -> usize { keys.len() }',
    w_docs: '--- docs/self-hosting.md\n+Set TOILE_HOSTS behind the reverse proxy.',
    w_lock: '--- Cargo.lock\n+version = "1.2.3"',
  };
  fs.writeFileSync(path.join(dir, 'windows.json'), JSON.stringify({windows: diffs}));
  fs.writeFileSync(path.join(dir, 'evidence.json'), JSON.stringify({
    obligations: [
      {id: 'plan#seats', text: 'Seats: count live agent keys and refuse a key over the limit', done_when: 'seats tests'},
      {id: 'plan#docs', text: 'docs/self-hosting.md: reverse proxy with TLS and TOILE_HOSTS', done_when: 'the doc exists'},
      {id: 'plan#licence', text: 'Relicense to Elastic', done_when: 'LICENSE names ELv2'},
    ],
    windows: [
      {id: 'w_seat', path: 'src/seats.rs', class: 'code', changed: 1},
      {id: 'w_docs', path: 'docs/self-hosting.md', class: 'code', changed: 1},
      {id: 'w_lock', path: 'Cargo.lock', class: 'lock', changed: 1},
    ],
  }));
  return dir;
}

test('each sampled code window is paired with its closest requirement and one other', () => {
  const pairs = windowPairs(evalDir(), 'I00', 10);
  assert.equal(pairs.length, 4, 'two code windows × two requirements; the lock window is left out');
  const seat = pairs.filter(p => p.window_id === 'w_seat');
  assert.equal(seat[0].requirement_id, 'plan#seats');
  assert.notEqual(seat[1].requirement_id, 'plan#seats');
  const docs = pairs.filter(p => p.window_id === 'w_docs');
  assert.equal(docs[0].requirement_id, 'plan#docs');
  for (const pair of pairs) {
    assert.equal(pair.eval, 'I00');
    assert.match(pair.window, /^--- /);
    assert.match(pair.requirement, /Done when:/);
    assert.equal(pair.dag.class, 'code');
  }
  assert.equal(new Set(pairs.map(p => p.id)).size, pairs.length);
  assert.deepEqual(windowPairs(evalDir(), 'I00', 10), pairs, 'the same pairs every time');
  assert.equal(windowPairs(evalDir(), 'I00', 1).length, 2, 'at most the given number of windows');
});
