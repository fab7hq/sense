import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {isRequestFromLlm} from './prefill.mjs';
import {addIntents, intentsFromAsks, intentsFromCodex, intentsFromTranscripts, onlyRequests} from './queue.mjs';

function asksDir(sources) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'asks-'));
  sources.forEach((text, i) => {
    fs.mkdirSync(path.join(dir, `ask_0${i}`));
    fs.writeFileSync(path.join(dir, `ask_0${i}`, 'source.txt'), text);
  });
  fs.mkdirSync(path.join(dir, 'ask_empty'));
  return dir;
}

test('intents come from each Ask source, one per distinct text, with a stable id', () => {
  const dir = asksDir(['add a CSV export', 'fix the login bug', 'add a CSV export', '   ']);
  const intents = intentsFromAsks(dir);
  assert.deepEqual(intents.map(i => i.text), ['add a CSV export', 'fix the login bug']);
  assert.equal(intents[0].from, 'ask_00');
  assert.match(intents[0].id, /^a_[0-9a-f]{16}$/);
  assert.deepEqual(intentsFromAsks(dir), intents);
});

test('adding intents to a queue keeps what is there and skips texts already queued', () => {
  const queue = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'queue-')), 'queue', 'intents.jsonl');
  assert.equal(addIntents(queue, intentsFromAsks(asksDir(['add a CSV export']))), 1);
  assert.equal(addIntents(queue, intentsFromAsks(asksDir(['add a CSV export', 'write the README']))), 1);
  const rows = fs.readFileSync(queue, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  assert.deepEqual(rows.map(r => r.text), ['add a CSV export', 'write the README']);
});

test('intents come from the person typing in Claude Code transcripts, not tool output, meta rows or sub-agents', async () => {
  const projects = fs.mkdtempSync(path.join(os.tmpdir(), 'projects-'));
  fs.mkdirSync(path.join(projects, '-work-app'));
  const user = (content, extra = {}) => JSON.stringify({type: 'user', entrypoint: 'cli', message: {role: 'user', content}, ...extra});
  fs.writeFileSync(path.join(projects, '-work-app', 'session-1.jsonl'), [
    user('add a dark mode toggle to settings'),
    user([{type: 'text', text: 'why does the sync daemon crash on wake?'}]),
    user([{type: 'tool_result', content: 'ok'}]),
    user('<command-name>/clear</command-name>'),
    user('Caveat: meta text here', {isMeta: true}),
    user('summarise the sub-agent findings', {isSidechain: true}),
    user('run the scripted probe now', {entrypoint: 'sdk-cli'}),
    user('ok go'),
    user('add a dark mode toggle to settings'),
    JSON.stringify({type: 'assistant', message: {content: 'done'}}),
    'not json',
  ].join('\n'));
  const intents = await intentsFromTranscripts(projects);
  assert.deepEqual(intents.map(i => i.text), ['add a dark mode toggle to settings', 'why does the sync daemon crash on wake?']);
  assert.equal(intents[0].from, 'claude:-work-app/session-1');
});

test('the decision model keeps only messages that are requests', async () => {
  const fakeFetch = async (url, init) => {
    const {state} = JSON.parse(init.body);
    return {ok: true, json: async () => ({answers: {request: {noul: state.message.startsWith('add') ? 0.9 : 0.1}}})};
  };
  const kept = await onlyRequests([{id: 'a', text: 'add a toggle'}, {id: 'b', text: 'thanks, that works'}], {fetch: fakeFetch, apiKey: 'k'});
  assert.deepEqual(kept.map(i => i.id), ['a']);
});

test('intents come from the person typing in Codex sessions, not internal context, developer or agent messages', async () => {
  const sessions = fs.mkdtempSync(path.join(os.tmpdir(), 'codex-'));
  fs.mkdirSync(path.join(sessions, '2026', '10', '14'), {recursive: true});
  const message = (role, text) => JSON.stringify({type: 'response_item', payload: {type: 'message', role, content: [{type: 'input_text', text}]}});
  fs.writeFileSync(path.join(sessions, '2026', '10', '14', 'rollout-1.jsonl'), [
    message('user', 'add retries to the upload client'),
    message('user', '<codex_internal_context source="goal">Continue working toward the goal</codex_internal_context>'),
    message('developer', 'you are a coding agent'),
    message('assistant', 'done, retries added'),
    message('user', 'ok'),
    JSON.stringify({type: 'event_msg', payload: {type: 'user_message', message: 'why does the upload hang on large files?'}}),
    message('user', 'add retries to the upload client'),
    'not json',
  ].join('\n'));
  const intents = await intentsFromCodex(sessions);
  assert.deepEqual(intents.map(i => i.text), ['add retries to the upload client', 'why does the upload hang on large files?']);
  assert.equal(intents[0].from, 'codex:2026/10/14/rollout-1');
  assert.match(intents[0].id, /^a_[0-9a-f]{16}$/);
});

test('the LLM can be the judge of which messages are requests', async () => {
  const fakeFetch = async (url, init) => {
    const prompt = JSON.parse(init.body).messages[0].content;
    const yes = prompt.includes('add a toggle');
    return {ok: true, json: async () => ({choices: [{message: {content: JSON.stringify({request: yes})}}]})};
  };
  const kept = await onlyRequests([{id: 'a', text: 'add a toggle'}, {id: 'b', text: 'thanks, that works'}], {fetch: fakeFetch, llmKey: 'k'}, isRequestFromLlm);
  assert.deepEqual(kept.map(i => i.id), ['a']);
});
