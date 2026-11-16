import assert from 'node:assert/strict';
import test from 'node:test';
import {batchPrompt, schema} from './codex_reader.mjs';

test('a screen batch reads as screens, with the screen states as its options', () => {
  const prompt = batchPrompt([{text: 'line one ↵ ❯'}]);
  assert.match(prompt, /=== 0 ===\nline one\n❯/);
  assert.match(prompt, /- idle_ready: /);
  assert.deepEqual(schema(1).properties.answers.items.properties.choice.enum.includes('idle_ready'), true);
});

test('a turn-end batch asks whether each reply asks its person, yes or no, without the screen reading', () => {
  const prompt = batchPrompt([{text: 'Approve to proceed?'}], 'turn_end');
  assert.match(prompt, /decide, approve, choose or answer/);
  assert.match(prompt, /- yes: /);
  assert.doesNotMatch(prompt, /terminal/);
  assert.match(prompt, /=== 0 ===\nApprove to proceed\?/);
  assert.deepEqual(schema(2, 'turn_end').properties.answers.items.properties.choice.enum, ['yes', 'no']);
  assert.equal(schema(2, 'turn_end').properties.answers.minItems, 2);
});
