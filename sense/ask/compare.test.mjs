import assert from 'node:assert/strict';
import test from 'node:test';
import {compareRows, compareRuleRows, compareWindowRows} from './compare.mjs';

test('each model is compared with the rows label by label, one model after the other', async () => {
  const rows = [
    {id: 'a', text: 'how does the cache work?', task: ['question'], result: 'answer', effects: ['read'], route: 'direct'},
    {id: 'b', text: 'add dark mode', task: ['implement'], result: 'workspace_change', effects: ['read', 'write', 'execute'], route: 'plan'},
  ];
  const calls = [];
  const fakeFetch = async url => {
    calls.push(url.endsWith('/v1/systemone') ? 'decision' : 'llm');
    const content = JSON.stringify({task: ['question'], result: 'answer', effects: ['read'], route: 'direct'});
    const answers = {result: {choice: 'answer'}, route: {choice: 'direct'}, task_question: {noul: 0.9}, effects_read: {noul: 0.9}};
    return {ok: true, json: async () => ({answers, choices: [{message: {content}}]})};
  };
  const report = await compareRows(rows, {fetch: fakeFetch, apiKey: 'k', llmKey: 'oa'});
  assert.deepEqual(calls, ['decision', 'decision', 'llm', 'llm']);
  assert.equal(report.rows, 2);
  assert.deepEqual(report.agree.decision_model, {task: 1, result: 1, effects: 1, route: 1});
  assert.deepEqual(report.agree.llm, {task: 1, result: 1, effects: 1, route: 1});
  assert.equal(report.disagreements.length, 1);
  assert.equal(report.disagreements[0].id, 'b');
  assert.deepEqual(report.disagreements[0].fields, ['task', 'result', 'effects', 'route']);
});

test('window rows are compared with each model, one model after the other', async () => {
  const rows = [
    {kind: 'window', id: 'w1', requirement: 'count seats', window: '+fn count_seats()', explained: true},
    {kind: 'window', id: 'w2', requirement: 'count seats', window: '+version = 2', explained: false},
  ];
  const calls = [];
  const fakeFetch = async (url, init) => {
    const body = JSON.parse(init.body);
    calls.push(url.endsWith('/v1/systemone') ? 'decision' : 'llm');
    const explained = JSON.stringify(body).includes('count_seats');
    return {ok: true, json: async () => ({answers: {explained: {noul: explained ? 0.9 : 0.1}}, choices: [{message: {content: JSON.stringify({explained: true})}}]})};
  };
  const report = await compareWindowRows(rows, {fetch: fakeFetch, apiKey: 'k', llmKey: 'oa'});
  assert.deepEqual(calls, ['decision', 'decision', 'llm', 'llm']);
  assert.deepEqual(report.agree, {decision_model: 2, llm: 1});
  assert.deepEqual(report.disagreements.map(d => d.id), ['w2']);
});

test('rule rows are compared per intent: each model answers for all of an intent\'s candidate rules at once', async () => {
  const rows = [
    {kind: 'rule', id: 'r1', ask: 'a1', rule: 'practice.kiss', relevant: true},
    {kind: 'rule', id: 'r2', ask: 'a1', rule: 'practice.knuth', relevant: false},
  ];
  const intents = new Map([['a1', 'add a toggle']]);
  const rules = [{id: 'practice.kiss', when: 'keep it simple'}, {id: 'practice.knuth', when: 'measure before optimising'}];
  const calls = [];
  const fakeFetch = async (url, init) => {
    const body = JSON.parse(init.body);
    calls.push(url.endsWith('/v1/systemone') ? `decision:${Object.keys(body.questions).length}` : 'llm');
    return {ok: true, json: async () => ({
      answers: {rule_0: {noul: 0.9}, rule_1: {noul: 0.8}},
      choices: [{message: {content: JSON.stringify({relevant: ['practice.kiss']})}}],
    })};
  };
  const report = await compareRuleRows(rows, intents, rules, {fetch: fakeFetch, apiKey: 'k', llmKey: 'oa'});
  assert.deepEqual(calls, ['decision:2', 'llm']);
  assert.deepEqual(report.agree, {decision_model: 1, llm: 2});
  assert.deepEqual(report.disagreements.map(d => d.id), ['r2']);
});
