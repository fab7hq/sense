import assert from 'node:assert/strict';
import test from 'node:test';
import {createLimiter, withRetry} from './limit.mjs';

function fakeClock() {
  let now = 0;
  return {now: () => now, sleep: async ms => { now += ms; }};
}

test('a limiter lets at most N calls start in any minute', async () => {
  const clock = fakeClock();
  const limit = createLimiter(3, clock);
  const starts = [];
  for (let i = 0; i < 7; i++) {
    await limit();
    starts.push(clock.now());
  }
  assert.deepEqual(starts, [0, 0, 0, 60000, 60000, 60000, 120000]);
});

test('a 429 is retried after the time the server asks for, then gives up', async () => {
  const clock = fakeClock();
  let calls = 0;
  const flaky = async () => {
    calls++;
    if (calls < 3) {
      const error = new Error('429');
      error.status = 429;
      error.retryAfter = 2;
      throw error;
    }
    return 'ok';
  };
  assert.equal(await withRetry(flaky, clock), 'ok');
  assert.equal(calls, 3);
  assert.equal(clock.now(), 4000);
  const always = async () => { const e = new Error('429'); e.status = 429; throw e; };
  await assert.rejects(withRetry(always, clock), /429/);
  const other = async () => { throw new Error('500'); };
  await assert.rejects(withRetry(other, clock), /500/);
});
