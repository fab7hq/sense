import assert from 'node:assert/strict';
import test from 'node:test';
import {estimateJevUsd, readTexts} from './review.mjs';
import {jevTeacher, llmTeacher} from './teacher.mjs';

const texts = [
  {text_sha256: 'a', text: 'grok, cursor 3 4, quiet 3 ↵ │ ❯ Write a detailed 20-line explanation'},
  {text_sha256: 'b', text: 'antigravity, cursor 2 2, quiet 1 ↵ * Generating... ↵ esc to cancel'},
];

test('each text is read once, from its text alone, and every answer is handed on as it comes', async () => {
  const states = [];
  const fetchFn = async (_url, init) => {
    const {state} = JSON.parse(init.body);
    states.push(state);
    const choice = state.startsWith('grok') ? 'idle_ready' : 'working';
    return {ok: true, json: async () => ({answers: {class_name: {type: 'choice', choice, confidence: 0.9}}, usage: {input_tokens: 100}})};
  };
  const got = [];
  const teacher = jevTeacher({apiKey: 'k', fetchFn});
  await readTexts({texts, teacher, atOnce: 12, onAnswer: r => got.push(r)});
  assert.deepEqual(states.sort(), texts.map(t => t.text).sort());
  assert.deepEqual(got.sort((x, y) => x.text_sha256.localeCompare(y.text_sha256)), [
    {text_sha256: 'a', source: 'teacher_jev', model: 'jev-latest', choice: 'idle_ready', confidence: 0.9},
    {text_sha256: 'b', source: 'teacher_jev', model: 'jev-latest', choice: 'working', confidence: 0.9},
  ]);
  assert.deepEqual([teacher.calls, teacher.inputTokens], [2, 200]);
});

test('a failed or off-list answer is counted with its cause and hands nothing on', async () => {
  const teacher = llmTeacher({limiter: async () => {}, retryDelayMs: 1, fetchFn: async (_url, init) => {
    const prompt = JSON.parse(init.body).messages[0].content;
    if (prompt.includes('grok')) return {ok: false, status: 500, text: async () => 'down'};
    return {ok: true, json: async () => ({choices: [{message: {content: '{"choice":"asleep","confidence":1}'}}], usage: {}})};
  }});
  const got = [];
  await readTexts({texts, teacher, onAnswer: r => got.push(r)});
  assert.deepEqual(got, []);
  assert.deepEqual(teacher.failures.byCause, {'HTTP 500': 1, 'not a class': 1});
  assert.equal(teacher.failures.retried, 3);
});

test("Jev's cost is estimated from the texts before any call", () => {
  const {tokens, usd} = estimateJevUsd([{text: 'x'.repeat(3000)}]);
  assert.equal(tokens, 1300);
  assert.ok(Math.abs(usd - 1300 * 0.042e-6) < 1e-12);
});

test('a reader can be asked the turn-end or plan question instead of the screen one', async () => {
  const {QUESTIONS} = await import('./review.mjs');
  assert.deepEqual(Object.keys(QUESTIONS), ['screen', 'turn_end', 'plan']);
  const asked = [];
  const fetchFn = async (_url, init) => {
    asked.push(JSON.parse(init.body));
    return {ok: true, json: async () => ({answers: {class_name: {type: 'choice', choice: 'yes', confidence: 0.8}}, usage: {input_tokens: 10}})};
  };
  const got = [];
  await readTexts({texts: [{text_sha256: 't_1', text: 'Approve to proceed?'}], teacher: jevTeacher({apiKey: 'k', fetchFn}), question: QUESTIONS.turn_end, onAnswer: r => got.push(r)});
  assert.deepEqual(got.map(r => r.choice), ['yes']);
  assert.match(JSON.stringify(asked[0]), /decide, approve, choose or answer/);
});
