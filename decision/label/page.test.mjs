import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {startLabelServer} from './page.mjs';
import {candidateRules, loadRules} from './practices.mjs';
import {comparePrefills, prefillBoth, prefillFromDecisionModel, prefillFromLlm, prefillQueue} from './prefill.mjs';
import {splitFor} from './rows.mjs';
import {validateLabelJsonlFile} from './schema.mjs';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const PRACTICES = path.resolve(DIR, '..', '..', '..', 'fab7', 'products', 'ringframe', 'config', 'deltas', 'practices');

const INTENT = {id: 'a_0001', text: 'add a CSV export to the report page', from: 'ask_01TEST'};
const WINDOW = {
  id: 'w_0001',
  eval: 'evl_01TEST',
  requirement_id: 'plan#1',
  requirement: 'the export button downloads a CSV',
  window: 'src/report.js: exportCsv()',
  diff: '+export function exportCsv() {}',
  dag: {link_score: 3.1, edge: 'tests', class: 'code', changed: 12},
};
const LABELS = {task: ['implement'], result: 'workspace_change', effects: ['read', 'write'], route: 'goal', route_ambiguous: false};

function privateDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sense-private-'));
  fs.mkdirSync(path.join(dir, 'queue'));
  fs.writeFileSync(path.join(dir, 'queue', 'intents.jsonl'), JSON.stringify(INTENT) + '\n');
  fs.writeFileSync(path.join(dir, 'queue', 'windows.jsonl'), JSON.stringify(WINDOW) + '\n');
  return dir;
}

async function withServer(options, run) {
  const server = await startLabelServer({practicesDir: PRACTICES, port: 0, ...options});
  try {
    await run(`http://127.0.0.1:${server.address().port}`);
  } finally {
    server.close();
  }
}

const post = (url, body) =>
  fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});

test('the intent view writes a valid ask row and one rule row per candidate', async () => {
  const dir = privateDir();
  await withServer({privateDir: dir}, async base => {
    const next = await (await fetch(`${base}/api/intents`)).json();
    assert.equal(next.items[0].id, INTENT.id);
    const rules = candidateRules(next.rules, LABELS.task);
    assert.ok(rules.length > 0);
    const ticks = Object.fromEntries(rules.map((rule, i) => [rule.id, i === 0]));
    const res = await post(`${base}/api/ask`, {item: INTENT, labels: LABELS, ticks, confirmed: true});
    assert.equal(res.status, 200);
    const after = await (await fetch(`${base}/api/intents`)).json();
    assert.equal(after.items.length, 0, 'a labelled intent leaves the queue');
  });
  const asks = validateLabelJsonlFile(path.join(dir, 'labels', 'ask.jsonl'));
  assert.deepEqual(asks.errors, []);
  assert.equal(asks.count, 1);
  assert.equal(asks.rows[0].source, 'owner');
  assert.equal(asks.rows[0].split, splitFor(INTENT.id));
  const rules = validateLabelJsonlFile(path.join(dir, 'labels', 'rule.jsonl'));
  assert.deepEqual(rules.errors, []);
  assert.ok(rules.rows.every(row => row.ask === INTENT.id && row.split === asks.rows[0].split));
  assert.equal(rules.rows.filter(row => row.relevant).length, 1);
});

test('the window view writes a valid window row split by its requirement', async () => {
  const dir = privateDir();
  await withServer({privateDir: dir}, async base => {
    const next = await (await fetch(`${base}/api/windows`)).json();
    assert.equal(next.items[0].id, WINDOW.id);
    const res = await post(`${base}/api/window`, {item: WINDOW, explained: true, confirmed: true});
    assert.equal(res.status, 200);
  });
  const windows = validateLabelJsonlFile(path.join(dir, 'labels', 'window.jsonl'));
  assert.deepEqual(windows.errors, []);
  assert.equal(windows.rows[0].explained, true);
  assert.equal(windows.rows[0].split, splitFor(`${WINDOW.eval}:${WINDOW.requirement_id}`));
});

test('a prefilled row is not written until it is confirmed', async () => {
  const dir = privateDir();
  const prefill = async () => ({decision_model: {...LABELS, model: 'stub'}, llm: {...LABELS, model: 'stub'}});
  await withServer({privateDir: dir, prefill}, async base => {
    const shown = await (await post(`${base}/api/prefill`, {text: INTENT.text})).json();
    assert.equal(shown.confirmed, false);
    const unconfirmed = await post(`${base}/api/ask`, {item: INTENT, labels: shown.decision_model, ticks: {}});
    assert.equal(unconfirmed.status, 409);
    const windowUnconfirmed = await post(`${base}/api/window`, {item: WINDOW, explained: true});
    assert.equal(windowUnconfirmed.status, 409);
  });
  assert.equal(fs.existsSync(path.join(dir, 'labels', 'ask.jsonl')), false);
  assert.equal(fs.existsSync(path.join(dir, 'labels', 'window.jsonl')), false);
});

test('an invalid row is refused and nothing is written', async () => {
  const dir = privateDir();
  await withServer({privateDir: dir}, async base => {
    const res = await post(`${base}/api/ask`, {item: INTENT, labels: {...LABELS, route: 'human_handoff'}, ticks: {}, confirmed: true});
    assert.equal(res.status, 400);
  });
  assert.equal(fs.existsSync(path.join(dir, 'labels', 'ask.jsonl')), false);
});

test('candidate rules are the practices whose applies_to.task matches', () => {
  const rules = loadRules(PRACTICES);
  assert.ok(rules.length >= 50);
  assert.ok(rules.every(rule => rule.id && rule.label && rule.when && rule.task.length > 0));
  const forImplement = candidateRules(rules, ['implement']).map(rule => rule.id);
  assert.ok(forImplement.includes('practice.kiss'));
  assert.ok(!candidateRules(rules, ['question']).map(rule => rule.id).includes('practice.kiss'));
});

test('the decision model answers become labels', async () => {
  const answers = {
    result: {type: 'choice', choice: 'workspace_change'},
    route: {type: 'choice', choice: 'goal'},
    task_implement: {type: 'noul', noul: 0.9},
    task_plan: {type: 'noul', noul: 0.2},
    effects_read: {type: 'noul', noul: 0.8},
    effects_write: {type: 'noul', noul: 0.7},
    effects_execute: {type: 'noul', noul: 0.1},
  };
  let sent;
  const fakeFetch = async (url, init) => {
    sent = {url, headers: init.headers, body: JSON.parse(init.body)};
    return {ok: true, json: async () => ({answers})};
  };
  process.env.TYPESAFE_API_KEY = 'test-key';
  const labels = await prefillFromDecisionModel('add a CSV export', {fetch: fakeFetch});
  assert.equal(sent.url, 'https://api.typesafe.ai/v1/systemone');
  assert.equal(sent.headers.Authorization, 'Bearer test-key');
  assert.equal(sent.body.model, 'jev-latest');
  assert.deepEqual(labels, {task: ['implement'], result: 'workspace_change', effects: ['read', 'write'], route: 'goal', model: 'jev-latest'});
  delete process.env.TYPESAFE_API_KEY;
  await assert.rejects(prefillFromDecisionModel('add a CSV export', {fetch: fakeFetch}), /TYPESAFE_API_KEY/);
});

test('the LLM answer becomes labels, dropping unknown classes', async () => {
  const answer = JSON.stringify({task: ['implement', 'deploy'], result: 'workspace_change', effects: ['write'], route: 'direct'});
  let sent;
  const fakeFetch = async (url, init) => {
    sent = {url, headers: init.headers, body: JSON.parse(init.body)};
    return {ok: true, json: async () => ({choices: [{message: {content: '```json\n' + answer + '\n```'}}]})};
  };
  const labels = await prefillFromLlm('add a CSV export', {fetch: fakeFetch, llmKey: 'oa-key'});
  assert.equal(sent.url, 'https://api.openai.com/v1/chat/completions');
  assert.equal(sent.headers.Authorization, 'Bearer oa-key');
  assert.equal(sent.body.model, 'gpt-6-luna');
  assert.deepEqual(sent.body.response_format, {type: 'json_object'});
  assert.deepEqual(labels, {task: ['implement'], result: 'workspace_change', effects: ['write'], route: 'direct', model: 'gpt-6-luna'});
  const saved = process.env.OPENAI_API_KEY;
  delete process.env.OPENAI_API_KEY;
  await assert.rejects(prefillFromLlm('add a CSV export', {fetch: fakeFetch}), /OPENAI_API_KEY/);
  if (saved) process.env.OPENAI_API_KEY = saved;
});

test('comparing two prefills names the fields they agree on', () => {
  const a = {task: ['plan', 'implement'], result: 'workspace_change', effects: ['read'], route: 'goal'};
  const b = {task: ['implement', 'plan'], result: 'plan', effects: ['read'], route: 'goal'};
  assert.deepEqual(comparePrefills(a, b), {task: true, result: false, effects: true, route: true});
  assert.deepEqual(comparePrefills(a, null), {task: false, result: false, effects: false, route: false});
});

test('splits are deterministic and roughly 60/15/25', () => {
  assert.equal(splitFor('a_1'), splitFor('a_1'));
  const counts = {train: 0, calibration: 0, test: 0};
  for (let i = 0; i < 4000; i++) counts[splitFor(`a_${i}`)]++;
  assert.ok(Math.abs(counts.train / 4000 - 0.6) < 0.03, JSON.stringify(counts));
  assert.ok(Math.abs(counts.calibration / 4000 - 0.15) < 0.03, JSON.stringify(counts));
  assert.ok(Math.abs(counts.test / 4000 - 0.25) < 0.03, JSON.stringify(counts));
});

test('when no class passes 0.5, the decision model prefill keeps its most likely task and effect', async () => {
  const answers = {
    result: {choice: 'plan'},
    route: {choice: 'plan'},
    task_plan: {noul: 0.4},
    task_implement: {noul: 0.3},
    effects_read: {noul: 0.2},
    effects_write: {noul: 0.45},
  };
  const fakeFetch = async () => ({ok: true, json: async () => ({answers})});
  const labels = await prefillFromDecisionModel('plan the export', {fetch: fakeFetch, apiKey: 'test-key'});
  assert.deepEqual(labels.task, ['plan']);
  assert.deepEqual(labels.effects, ['write']);
});

test('a live prefill asks both models and names where they agree', async () => {
  const fakeFetch = async url => {
    const content = JSON.stringify({task: ['plan'], result: 'plan', effects: ['read'], route: 'plan'});
    return {ok: true, json: async () => ({answers: {result: {choice: 'plan'}, route: {choice: 'direct'}, task_plan: {noul: 0.9}, effects_read: {noul: 0.9}}, choices: [{message: {content}}]})};
  };
  const shown = await prefillBoth('plan the export', {fetch: fakeFetch, apiKey: 'k', llmKey: 'oa'});
  assert.equal(shown.decision_model.route, 'direct');
  assert.equal(shown.llm.route, 'plan');
  assert.deepEqual(shown.agree, {task: true, result: true, effects: true, route: false});
});

test('the queue is prefilled model by model into the private folder, and the page serves that cache', async () => {
  const dir = privateDir();
  fs.appendFileSync(path.join(dir, 'queue', 'intents.jsonl'), JSON.stringify({id: 'a_0002', text: 'what does seal record?'}) + '\n');
  const calls = [];
  const fakeFetch = async url => {
    calls.push(url.endsWith('/v1/systemone') ? 'decision' : 'llm');
    const content = JSON.stringify({task: ['question'], result: 'answer', effects: ['read'], route: 'direct'});
    return {ok: true, json: async () => ({answers: {result: {choice: 'answer'}, route: {choice: 'direct'}}, choices: [{message: {content}}]})};
  };
  assert.equal(await prefillQueue(dir, {fetch: fakeFetch, apiKey: 'k', llmKey: 'oa'}), 2);
  assert.deepEqual(calls, ['decision', 'decision', 'llm', 'llm']);
  assert.equal(await prefillQueue(dir, {fetch: fakeFetch, apiKey: 'k', llmKey: 'oa'}), 0, 'cached intents are not asked again');

  const live = async () => assert.fail('a cached intent needs no live prefill');
  await withServer({privateDir: dir, prefill: live}, async base => {
    const shown = await (await post(`${base}/api/prefill`, {id: INTENT.id, text: INTENT.text})).json();
    assert.equal(shown.confirmed, false);
    assert.equal(shown.llm.route, 'direct');
    assert.equal(shown.decision_model.result, 'answer');
    assert.equal(typeof shown.agree.route, 'boolean');
  });
});

test('the private folder is made 0700 and may not be inside the repository', async () => {
  const dir = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'sense-home-')), 'sense-private');
  const server = await startLabelServer({privateDir: dir, practicesDir: PRACTICES, port: 0});
  server.close();
  assert.equal(fs.statSync(dir).mode & 0o777, 0o700);
  await assert.rejects(startLabelServer({privateDir: path.join(DIR, '..', 'dataset', 'private'), practicesDir: PRACTICES, port: 0}), /outside the repository/);
  assert.equal(fs.existsSync(path.join(DIR, '..', 'dataset', 'private')), false);
});

test('an unconfirmed write is refused before its labels are read', async () => {
  const dir = privateDir();
  await withServer({privateDir: dir}, async base => {
    assert.equal((await post(`${base}/api/ask`, {item: INTENT})).status, 409);
  });
});

test('requests from another host or origin are refused', async () => {
  const dir = privateDir();
  await withServer({privateDir: dir}, async base => {
    const port = new URL(base).port;
    const raw = (method, pathname, headers, body) =>
      new Promise((resolve, reject) => {
        const req = http.request({host: '127.0.0.1', port, method, path: pathname, headers}, res => resolve(res.statusCode));
        req.on('error', reject);
        req.end(body);
      });
    assert.equal(await raw('GET', '/api/intents', {Host: `evil.example:${port}`}), 403);
    const body = JSON.stringify({item: INTENT, labels: LABELS, ticks: {}, confirmed: true});
    assert.equal(await raw('POST', '/api/ask', {'Content-Type': 'application/json', Origin: 'http://evil.example'}, body), 403);
    assert.equal(await raw('POST', '/api/ask', {'Content-Type': 'text/plain'}, body), 403);
    assert.equal(await raw('GET', '/api/intents', {}), 200);
  });
  assert.equal(fs.existsSync(path.join(dir, 'labels', 'ask.jsonl')), false);
});
