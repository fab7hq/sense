import assert from 'node:assert/strict';
import test from 'node:test';
import {agreement, disagreement, estimateUsd, hostlabScreens, review} from './review.mjs';
import {jevTeacher} from './teacher.mjs';

const frame = (harness, lines, extra = {}) => ({
  run_id: 'r1', harness, scenario: 'mid_turn_interrupt', step_index: 1, trigger: 'settled', dims: {rows: 24}, pty: {cursor: {row: 22, col: 2}, ms_since_last_output: 5600},
  hook: {hook_state: 'working', last_hook: 'PreInvocation'}, screen: {bottom_lines: lines}, ...extra,
});
const row = (harness, className, lines, extra = {}) => ({class_name: className, label_source: 'hook_exact', scenario_id: `${harness}:x:r1:80x24`, frame: frame(harness, lines), ...extra});

test('only HostLab screens are reviewed, not the made-up corpus or the contrastive negatives', () => {
  const real = row('grok', 'idle_ready', ['❯']);
  const rows = [real, row('grok', 'idle_ready', ['❯'], {scenario_id: 'grok:mid_turn_interrupt:split3'}), row('grok', 'working_tool', ['❯'], {label_source: 'contrastive_synthetic'})];
  assert.deepEqual(hostlabScreens(rows), [real]);
});

test('each screen gets the teacher reading beside its own label, and the rows that differ are listed for a person', async () => {
  const answers = {'grok': 'idle_ready', 'antigravity': 'working_generating'};
  const fetchFn = async (_url, init) => {
    const harness = JSON.parse(init.body).state.split(',')[0];
    return {ok: true, json: async () => ({answers: {class_name: {type: 'choice', choice: answers[harness], confidence: 0.8}}, usage: {input_tokens: 100}})};
  };
  const rows = [row('grok', 'idle_ready', ['❯']), row('antigravity', 'idle_ready', ['Interrupted · What should Antigravity CLI do instead?'])];
  const reviewed = await review({rows, teacher: jevTeacher({apiKey: 'k', fetchFn}), atOnce: 2});
  assert.deepEqual(reviewed.map(r => r.class_name), ['idle_ready', 'idle_ready'], 'no label is replaced');
  const differ = reviewed.filter(r => r.teacher.choice !== r.class_name).map(disagreement);
  assert.equal(differ.length, 1);
  assert.deepEqual(
    {...differ[0], screen: undefined},
    {kind: 'teacher', run_id: 'r1', harness: 'antigravity', scenario: 'mid_turn_interrupt', step_index: 1, trigger: 'settled', screen: undefined,
     rule: 'idle_ready', rule_source: 'hook_exact', teacher: 'working_generating', teacher_source: 'teacher_jev', confidence: 0.8},
  );
  assert.ok(!differ[0].screen.includes('PreInvocation'));
  const agree = agreement(reviewed);
  assert.deepEqual(agree.harness.grok, {rows: 1, agree: 1, rate: 1});
  assert.deepEqual(agree.class.idle_ready, {rows: 2, agree: 1, rate: 0.5});
});

test('the cost of a Jev run is estimated from its screens before any call', () => {
  const {tokens, usd} = estimateUsd([row('grok', 'idle_ready', ['x'.repeat(3000)])]);
  assert.ok(tokens > 1000 && tokens < 1400);
  assert.ok(usd > 0 && usd < 0.001);
});
