import assert from 'node:assert/strict';
import test from 'node:test';
import {batchPrompt, schema} from './codex_reader.mjs';

test('a screen batch reads as screens, with the screen states as its options', () => {
  const prompt = batchPrompt([{text: 'line one ↵ ❯'}]);
  assert.match(prompt, /=== 0 ===\nline one\n❯/);
  assert.match(prompt, /- idle_ready: /);
  assert.deepEqual(schema(1).properties.answers.items.properties.choice.enum.includes('idle_ready'), true);
});

test('a plan batch asks whether each request belongs to its plan, yes or no, without the screen reading', () => {
  const prompt = batchPrompt([{text: 'Request: fix the typo\n\nPlan: site: Site: the landing page'}], 'plan');
  assert.match(prompt, /Does the request's work belong to this plan/);
  assert.match(prompt, /- yes: /);
  assert.doesNotMatch(prompt, /terminal/);
  assert.match(prompt, /=== 0 ===\nRequest: fix the typo/);
  assert.deepEqual(schema(2, 'plan').properties.answers.items.properties.choice.enum, ['yes', 'no']);
  assert.equal(schema(2, 'plan').properties.answers.minItems, 2);
});
