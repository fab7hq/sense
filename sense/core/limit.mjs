/** Keeping to a remote API's rate limit: a cap on calls started per minute, and retries on 429. */
const realClock = {now: () => Date.now(), sleep: ms => new Promise(resolve => setTimeout(resolve, ms))};

/** Returns a function to await before each call; at most `perMinute` calls start in any minute. */
export function createLimiter(perMinute, clock = realClock) {
  const starts = [];
  let turn = Promise.resolve();
  return () => {
    turn = turn.then(async () => {
      while (starts.length >= perMinute) {
        const wait = starts[0] + 60000 - clock.now();
        if (wait > 0) await clock.sleep(wait);
        starts.shift();
      }
      starts.push(clock.now());
    });
    return turn;
  };
}

/** Calls `fn`, waiting and calling again when it fails with status 429; gives up after `tries`. */
export async function withRetry(fn, clock = realClock, tries = 5) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await fn();
    } catch (error) {
      if (error.status !== 429 || attempt >= tries) throw error;
      await clock.sleep(error.retryAfter ? error.retryAfter * 1000 : 5000 * 2 ** attempt);
    }
  }
}
