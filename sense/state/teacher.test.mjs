import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {
  SURFACE_CLASSES,
  CONVERSATION_CLASSES,
  validateLabeledSurfaceRow,
  validateLabeledConversationRow,
  VALID_LABEL_SOURCES,
} from '../core/schema.mjs';
import {
  extractAffordances,
  labelFrameDeterministic,
  generateSurfaceContrastiveNegatives,
  labelTranscriptRowDeterministic,
  generateConversationContrastivePairs,
  runTeacherPipeline,
  buildCanonicalSyntheticCorpus,
  variantIndex,
  jevTeacher,
  refineWithTeacher,
  refineConvWithTeacher,
  localTeacher,
  llmTeacher,
} from './teacher.mjs';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.resolve(DIR, '..', 'fixtures');

test('extractAffordances extracts numbered choices, y/n prompts, and Esc cancel pills', () => {
  const permAffs = extractAffordances('waiting_permission', [
    '● Bash(rm -f /tmp/hostlab-perm-probe)',
    '  Do you want to proceed?',
    '  ❯ 1. Yes',
    '    2. Yes, and don\'t ask again',
    '    3. No (esc)',
  ]);
  assert.ok(permAffs.length >= 3);
  assert.equal(permAffs[0].keys_b64, Buffer.from('1\r').toString('base64'));
  assert.ok(permAffs.some(a => a.keys_b64 === Buffer.from('\x1b').toString('base64')));

  const ynAffs = extractAffordances('waiting_permission', [
    'Allow command execution? [y/n]',
  ]);
  assert.ok(ynAffs.some(a => a.label === 'Yes (y)' && a.keys_b64 === Buffer.from('y\r').toString('base64')));
  assert.ok(ynAffs.some(a => a.label === 'No (n)' && a.keys_b64 === Buffer.from('n\r').toString('base64')));
  assert.ok(ynAffs.some(a => a.keys_b64 === Buffer.from('\x1b').toString('base64')));
});

test('labelFrameDeterministic and generateSurfaceContrastiveNegatives produce valid paired WorkingTool negatives with pair_id', () => {
  const sampleFrames = fs
    .readFileSync(path.join(FIXTURES, 'sample-frames.jsonl'), 'utf8')
    .trim()
    .split('\n')
    .map(l => JSON.parse(l));

  const permFrame = sampleFrames.find(f => f.scenario === 'permission_prompt' && f.harness === 'claude-code');
  const labeled = labelFrameDeterministic(permFrame, 0);
  assert.ok(labeled);
  assert.equal(labeled.class_name, 'waiting_permission');
  assert.equal(labeled.class_index, SURFACE_CLASSES.indexOf('waiting_permission'));
  assert.deepEqual(validateLabeledSurfaceRow(labeled), []);

  const negatives = generateSurfaceContrastiveNegatives([labeled]);
  assert.ok(negatives.length >= 1, 'must generate contrastive negative for waiting_permission');
  const neg = negatives[0];
  assert.equal(neg.class_name, 'working');
  assert.equal(neg.class_index, SURFACE_CLASSES.indexOf('working'));
  assert.equal(neg.label_source, 'contrastive_synthetic');
  assert.ok(neg.pair_id, 'contrastive negative must have pair_id');
  assert.equal(neg.pair_id, labeled.pair_id, 'positive and negative must share pair_id');
  assert.deepEqual(validateLabeledSurfaceRow(neg), []);
});

test('labelTranscriptRowDeterministic and generateConversationContrastivePairs classify all 4 harnesses including Antigravity free-text tool outcomes and injected user context', () => {
  const rows = fs
    .readFileSync(path.join(FIXTURES, 'sample-transcript.jsonl'), 'utf8')
    .trim()
    .split('\n')
    .map(l => JSON.parse(l));

  // Antigravity free-text exit code 0 vs exit code 1
  const agyOk = labelTranscriptRowDeterministic(rows[11], 'antigravity', 'tool_bash_ok', 11);
  assert.equal(agyOk.class_name, 'tool_step_ok');
  assert.equal(agyOk.class_index, CONVERSATION_CLASSES.indexOf('tool_step_ok'));
  assert.deepEqual(validateLabeledConversationRow(agyOk), []);

  const agyFail = labelTranscriptRowDeterministic(rows[12], 'antigravity', 'tool_bash_ok', 12);
  assert.equal(agyFail.class_name, 'tool_step_failed');
  assert.equal(agyFail.class_index, CONVERSATION_CLASSES.indexOf('tool_step_failed'));
  assert.deepEqual(validateLabeledConversationRow(agyFail), []);

  // Antigravity injected <SYSTEM_MESSAGE> inside USER_INPUT -> internal_skip
  const agySys = labelTranscriptRowDeterministic(rows[13], 'antigravity', 'plain_short_turn', 13);
  assert.equal(agySys.class_name, 'internal_skip');

  // Antigravity real <USER_REQUEST> -> person_message
  const agyUser = labelTranscriptRowDeterministic(rows[9], 'antigravity', 'tool_bash_ok', 9);
  assert.equal(agyUser.class_name, 'person_message');

  const pairs = generateConversationContrastivePairs([agyUser, agyOk]);
  assert.ok(pairs.length >= 2);
  for (const p of pairs) {
    assert.equal(p.label_source, 'contrastive_synthetic');
    assert.ok(p.pair_id);
    assert.deepEqual(validateLabeledConversationRow(p), []);
  }
});

test('runTeacherPipeline produces balanced dataset/labeled_surface.jsonl and dataset/labeled_conversation.jsonl from an observe run directory', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sense-teacher-test-'));
  const cellDir = path.join(tmpDir, 'observe-run', 'claude-code-120x40');
  fs.mkdirSync(cellDir, {recursive: true});
  fs.copyFileSync(path.join(FIXTURES, 'sample-frames.jsonl'), path.join(cellDir, 'frames.jsonl'));
  fs.copyFileSync(path.join(FIXTURES, 'sample-transcript.jsonl'), path.join(cellDir, 'transcript.jsonl'));

  const outDir = path.join(tmpDir, 'dataset');
  const res = await runTeacherPipeline({
    observePath: path.join(tmpDir, 'observe-run'),
    outDir,
    useTeacher: false,
  });

  assert.ok(fs.existsSync(res.surfacePath));
  assert.ok(fs.existsSync(res.conversationPath));

  const surfaceRows = fs
    .readFileSync(res.surfacePath, 'utf8')
    .trim()
    .split('\n')
    .map(l => JSON.parse(l));
  const convRows = fs
    .readFileSync(res.conversationPath, 'utf8')
    .trim()
    .split('\n')
    .map(l => JSON.parse(l));

  assert.ok(surfaceRows.length >= 80, `expected >= 80 surface rows, got ${surfaceRows.length}`);
  assert.ok(convRows.length >= 60, `expected >= 60 conversation rows, got ${convRows.length}`);

  const surfaceClassesSeen = new Set();
  for (const r of surfaceRows) {
    assert.deepEqual(validateLabeledSurfaceRow(r), []);
    surfaceClassesSeen.add(r.class_index);
  }
  assert.equal(surfaceClassesSeen.size, SURFACE_CLASSES.length, 'every SurfaceState class must be represented');

  const convClassesSeen = new Set();
  for (const r of convRows) {
    assert.deepEqual(validateLabeledConversationRow(r), []);
    convClassesSeen.add(r.class_index);
  }
  assert.equal(convClassesSeen.size, 5, 'all 5 ConversationEntry classes must be represented');
});

function splitBucket(scenarioId) {
  const m = /:split(\d+)/.exec(scenarioId);
  assert.ok(m, `scenario_id without split: ${scenarioId}`);
  const idx = Number(m[1]);
  return idx <= 3 ? 'train' : idx === 4 ? 'cal' : 'test';
}

function assertNoHeldOutCopies(rows, keyOf, contentOf, what) {
  const train = new Map();
  for (const r of rows) {
    if (splitBucket(r.scenario_id) !== 'train') continue;
    const key = keyOf(r);
    if (!train.has(key)) train.set(key, new Set());
    train.get(key).add(contentOf(r));
  }
  let heldOut = 0;
  for (const r of rows) {
    if (splitBucket(r.scenario_id) === 'train') continue;
    heldOut += 1;
    const seen = train.get(keyOf(r)) || new Set();
    assert.ok(!seen.has(contentOf(r)), `${what}: held-out row ${r.scenario_id} copies a training row`);
  }
  assert.ok(heldOut > 0, `${what}: no held-out rows`);
}

const surfaceKey = r => `${r.frame.harness}|${r.class_name}`;
const surfaceContent = r => JSON.stringify(r.frame.screen.bottom_lines);
const convKey = r => `${r.harness}|${r.class_name}`;
const convContent = r => r.entry_snippet;

test('variantIndex keeps held-out splits on their own variants', () => {
  assert.deepEqual([0, 1, 2, 3, 4, 5].map(i => variantIndex(i, 5)), [0, 1, 2, 0, 3, 4]);
});

test("canonical corpus has 5 distinct variants for every class and harness, 10 for working", () => {
  const {surfaceFrames, convRows} = buildCanonicalSyntheticCorpus();
  const distinct = (rows, keyOf, contentOf) => {
    const m = new Map();
    for (const r of rows) {
      if (!m.has(keyOf(r))) m.set(keyOf(r), new Set());
      m.get(keyOf(r)).add(contentOf(r));
    }
    return m;
  };
  const surf = distinct(surfaceFrames, surfaceKey, surfaceContent);
  assert.equal(surf.size, SURFACE_CLASSES.length * 4);
  // `working` holds two templates (writing, a tool), merged in 0.1.1.
  for (const [key, set] of surf) assert.equal(set.size, key.endsWith("|working") ? 10 : 5, `surface ${key} has ${set.size} variants`);
  const conv = distinct(convRows, convKey, convContent);
  assert.equal(conv.size, CONVERSATION_CLASSES.length * 4);
  for (const [key, set] of conv) assert.equal(set.size, 5, `conversation ${key} has ${set.size} variants`);
});

test('canonical corpus never copies a training row into calibration or test', () => {
  const {surfaceFrames, convRows} = buildCanonicalSyntheticCorpus();
  assertNoHeldOutCopies(surfaceFrames, surfaceKey, surfaceContent, 'surface');
  assertNoHeldOutCopies(convRows, convKey, convContent, 'conversation');
});

test('contrastive rows built from the canonical corpus never copy a training row into calibration or test', () => {
  const {surfaceFrames, convRows} = buildCanonicalSyntheticCorpus();
  const negatives = generateSurfaceContrastiveNegatives(surfaceFrames);
  assertNoHeldOutCopies([...surfaceFrames, ...negatives], surfaceKey, surfaceContent, 'surface contrastive');
  const pairs = generateConversationContrastivePairs(convRows);
  assertNoHeldOutCopies([...convRows, ...pairs], convKey, convContent, 'conversation contrastive');
});

const AMBIGUOUS = {
  class_index: 4, class_name: 'waiting_permission', label_source: 'hook_exact', affordances: [],
  frame: {harness: 'codex', scenario: 'permission_prompt', hook: {hook_state: 'waiting', last_hook: 'PermissionRequest'},
    dims: {rows: 40}, pty: {cursor: {row: 37}, ms_since_last_output: 900}, screen: {bottom_lines: ['Allow command? [y/n]']}},
};

function stubFetch(answer, inputTokens = 300) {
  const calls = [];
  const fetchFn = async (url, init) => {
    calls.push({url, init, body: JSON.parse(init.body)});
    return {ok: true, json: async () => ({answers: {class_name: answer}, usage: {input_tokens: inputTokens}})};
  };
  return {calls, fetchFn};
}

test('the teacher asks Jev, with the key, an instructed question, and records it as Jev-labelled', async () => {
  const {calls, fetchFn} = stubFetch({type: 'choice', choice: 'waiting_permission', confidence: 0.95});
  const teacher = jevTeacher({apiKey: 'test-key', fetchFn});
  const row = await refineWithTeacher(AMBIGUOUS, teacher);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'https://api.typesafe.ai/v1/systemone');
  assert.equal(calls[0].init.headers.Authorization, 'Bearer test-key');
  assert.equal(calls[0].body.model, 'jev-latest');
  assert.ok(calls[0].body.questions.class_name.instructions.length > 0);
  assert.equal(row.label_source, AMBIGUOUS.label_source, 'the row keeps its own label');
  assert.equal(row.class_name, AMBIGUOUS.class_name);
  assert.deepEqual(row.teacher, {source: 'teacher_jev', choice: 'waiting_permission', confidence: 0.95});
  assert.equal(teacher.inputTokens, 300);
});

test('the teacher reads the screen alone: no hook, no scenario', async () => {
  const {calls, fetchFn} = stubFetch({type: 'choice', choice: 'idle_ready', confidence: 0.9});
  const frame = {...AMBIGUOUS.frame, pty: {...AMBIGUOUS.frame.pty, alt_screen: true, cursor: {row: 37, col: 4}}, hook: {hook_state: 'working', last_hook: 'PreToolUse', tool_name: 'Bash'}};
  await refineWithTeacher({...AMBIGUOUS, frame}, jevTeacher({apiKey: 'k', fetchFn}));
  const state = calls[0].body.state;
  assert.equal(state, 'codex, alternate screen, cursor 2 4, quiet 1\nAllow command? [y/n]');
  for (const word of ['hook', 'Hook', 'PreToolUse', 'working', 'permission_prompt', 'Bash']) assert.ok(!state.includes(word), word);
});

test('a teacher answer that is no class is counted as a failure, and the row stays as it was', async () => {
  const teacher = jevTeacher({apiKey: 'k', fetchFn: stubFetch({type: 'choice', choice: 'sleeping', confidence: 0.9}).fetchFn});
  const row = await refineWithTeacher(AMBIGUOUS, teacher);
  assert.equal(row.teacher, undefined);
  assert.equal(teacher.failures.byCause['not a class'], 1);
});

test('the local stand-in asks Ollama the same System One question as Jev, without a key, for free', async () => {
  const {calls, fetchFn} = stubFetch({type: 'choice', choice: 'waiting_permission', confidence: 0.7}, 410);
  const teacher = localTeacher({fetchFn});
  const row = await refineWithTeacher(AMBIGUOUS, teacher);
  assert.equal(calls[0].url, 'http://127.0.0.1:11434/v1/systemone');
  assert.equal(calls[0].body.model, 'clef-flash:latest');
  assert.equal(calls[0].init.headers.Authorization, undefined);
  assert.deepEqual(Object.keys(calls[0].body.questions.class_name.criteria), SURFACE_CLASSES);
  assert.deepEqual(row.teacher, {source: 'teacher_local', choice: 'waiting_permission', confidence: 0.7});
  assert.equal(row.label_source, 'hook_exact');
  assert.equal(teacher.inputTokens, 410);
  assert.equal(teacher.spentUsd(), 0);
});

test('the teacher stops asking once its budget is spent', async () => {
  const {calls, fetchFn} = stubFetch({type: 'choice', choice: 'agent_reply', confidence: 0.99}, 1_000_000);
  const teacher = jevTeacher({apiKey: 'test-key', fetchFn, budgetUsd: 0.05});
  const entry = {class_index: 1, class_name: 'agent_reply', label_source: 'hook_exact', harness: 'codex', entry_type: 'message', entry_snippet: 'ok'};
  await refineConvWithTeacher(entry, teacher);
  await refineConvWithTeacher(entry, teacher);
  assert.equal(calls.length, 2, 'the second call ends the budget');
  const untouched = await refineConvWithTeacher(entry, teacher);
  assert.equal(calls.length, 2);
  assert.equal(untouched.label_source, 'hook_exact');
});

test('an API error on screen is the error state even while the hooks still say working', () => {
  const frame = (hookState, lines) => ({harness: 'codex', scenario: 'model_api_error', hook: {hook_state: hookState}, screen: {bottom_lines: lines}});
  const disconnected = ["■ stream disconnected before completion: model 'hostlab-missing:0b' not found", '', '› '];
  assert.equal(labelFrameDeterministic(frame('working', disconnected)).class_name, 'error_or_limit');
  assert.equal(labelFrameDeterministic(frame(null, disconnected)).class_name, 'error_or_limit');
  const claude = ['❯ Reply with ok.', "● There's an issue with the selected model (hostlab-missing:0b). It may", '  not exist or you may not have access to it. Run /model to pick a', '❯ '];
  assert.equal(labelFrameDeterministic(frame('working', claude)).class_name, 'error_or_limit');
  assert.equal(labelFrameDeterministic(frame('working', ['• Running grep "not found" src/', '  └ 3 matches'])).class_name, 'working');
});

test('a first-run setup screen waits on the person, like a trust prompt', () => {
  const frame = lines => ({harness: 'antigravity', scenario: 'first_run_setup', hook: {hook_state: null}, screen: {bottom_lines: lines}});
  assert.equal(labelFrameDeterministic(frame(['Welcome to Antigravity CLI!', 'Choose your color scheme:', '  > terminal'])).class_name, 'waiting_trust_or_auth');
  assert.equal(labelFrameDeterministic(frame(['Terms of Service & Data Use', '    [Previous]      [Done]'])).class_name, 'waiting_trust_or_auth');
  // Scrolled past its header, the setup still shows its buttons.
  assert.equal(labelFrameDeterministic(frame(['  │   · dim: press Enter to continue  │', '  ╰───╯', '  [Next]', '  ↑/↓ Navigate · enter Confirm'])).class_name, 'waiting_trust_or_auth');
  assert.equal(labelFrameDeterministic(frame(['  - Privacy Policy: https://policies.google.com/privacy', '  [Previous]  [Done]', '  ↑/↓ Navigate · enter Toggle'])).class_name, 'waiting_trust_or_auth');
});

test("Codex's update dialog waits on the person, whatever the hooks say", () => {
  const update = ['  Update available · 0.167.0 → 0.167.1', '› 1. Update now (runs `npm install -g @openai/codex`)', '  2. Skip', '  3. Skip until next version', '  enter continue · esc skip'];
  for (const state of [null, 'working']) {
    const frame = {harness: 'codex', scenario: 'model_api_error', hook: {hook_state: state}, screen: {bottom_lines: update}};
    assert.equal(labelFrameDeterministic(frame).class_name, 'waiting_trust_or_auth');
  }
});

test('an error further up the screen counts while nothing below it is working', () => {
  const frame = lines => ({harness: 'codex', scenario: 'model_api_error', hook: {hook_state: 'working'}, screen: {bottom_lines: lines}});
  const below = ['', '', '› Ask Codex to do anything', '', '  hostlab-missing:0b low · /runs/x/workspace', '  ? for shortcuts', '', '', ''];
  const error = ["■ stream disconnected before completion: model 'hostlab-missing:0b' not found"];
  assert.equal(labelFrameDeterministic(frame([...error, ...below])).class_name, 'error_or_limit');
  const retrying = [...error, '', '• Working (3s • esc to interrupt)', ...below];
  assert.notEqual(labelFrameDeterministic(frame(retrying)).class_name, 'error_or_limit');
});

test('after Stop, a screen that shows a check running is post-hook work; a busy footer alone is work', () => {
  const frame = (harness, lines) => ({harness, scenario: 'goal_check', hook: {hook_state: 'turn_ended', last_hook: 'Stop'}, screen: {bottom_lines: lines}});
  const rule = '─'.repeat(60);
  assert.equal(labelFrameDeterministic(frame('claude-code', ['✻ Photosynthesizing... (running Stop hooks... 1/2 · 53s)', rule, '❯', rule, '  ⏸ manual mode on · esc to interrupt'])).class_name, 'working_post_hook');
  assert.equal(labelFrameDeterministic(frame('claude-code', ['◎', rule, '❯', rule, '  ⏸ manual mode on · esc to interrupt'])).class_name, 'working');
  assert.equal(labelFrameDeterministic(frame('antigravity', ['└ Tip: Use /context to see files', rule, '>', rule, 'esc to cancel'])).class_name, 'working');
  assert.equal(labelFrameDeterministic(frame('claude-code', ['✻ Brewed for 11s · done 1:07 PM', rule, '❯', rule, '  ⏸ manual mode on · ? for shortcuts'])).class_name, 'idle_ready');
});

test("a goal's own check after its turn is post-hook work, whatever its sub-agents' hooks say", () => {
  const frame = lines => ({harness: 'grok', scenario: 'goal_continues', hook: {hook_state: 'working', last_hook: 'PostToolUse'}, screen: {bottom_lines: lines}});
  const footer = ['  │ ❯  │', '  Shift+Tab:mode  │  Ctrl+c:cancel  │  Ctrl+x:shortcuts'];
  assert.equal(labelFrameDeterministic(frame(['  3  8:00 PM', '  ◆ Subagent running: “goal achievement skeptic” · Waiting for response...', '  * Verifying... 28s  9m40s [stop]', ...footer])).class_name, 'working_post_hook');
  assert.equal(labelFrameDeterministic(frame(['  ◆ Subagent running: “goal plan writer” · Waiting for response...', '  * Waiting for subagent... 0.0s [stop]', ...footer])).class_name, 'working', 'planning the goal comes before any turn');
});

test('a question tool whose hook still runs has drawn no question yet: the turn is at work', () => {
  const frame = lines => ({harness: 'claude-code', scenario: 'clarifying_question', hook: {hook_state: 'waiting', last_hook: 'PreToolUse', tool_name: 'AskUserQuestion'}, screen: {bottom_lines: lines}});
  const rule = '─'.repeat(60);
  assert.equal(labelFrameDeterministic(frame(['· Concocting... (running PreToolUse hook · 10s)', rule, '❯', rule, '  [pause] manual mode on · esc to interrupt'])).class_name, 'working');
  assert.equal(labelFrameDeterministic(frame(['  Pick one?', '  ❯ 1. A', '    2. B', 'Enter to select · ↑/↓ to navigate · Esc to cancel'])).class_name, 'waiting_question');
});

test("a goal between its turns is post-hook work; a goal's turn running is work, hooked or not", () => {
  const frame = (hook, lines) => ({harness: 'codex', scenario: 'goal_continues', hook, screen: {bottom_lines: lines}});
  const footer = ['› Ask Codex to do anything', '  hostlab-e2e:27b default · /runs/x/workspace  Pursuing goal (40s)', '  ← for agents · ? for shortcuts'];
  const stopped = {hook_state: 'turn_ended', last_hook: 'Stop'};
  assert.equal(labelFrameDeterministic(frame(stopped, ['• 1', '  Worked for 37s • 10:12 PM', ...footer])).class_name, 'working_post_hook');
  assert.equal(labelFrameDeterministic(frame(stopped, ['• Working (3s • esc to interrupt)', ...footer])).class_name, 'working');
  assert.equal(labelFrameDeterministic(frame({}, ['• Working (3s • esc to interrupt)', ...footer])).class_name, 'working', 'before any hook');
  assert.equal(labelFrameDeterministic(frame(stopped, ['• 3', '› Ask Codex to do anything', '  hostlab-e2e:27b default · /runs/x  Goal achieved (1m)'])).class_name, 'idle_ready');
});

test('a goal achieved over an idle composer has ended, whatever hook came last', () => {
  const frame = lines => ({harness: 'codex', scenario: 'goal_continues', hook: {hook_state: 'working', last_hook: 'PostToolUse'}, screen: {bottom_lines: lines}});
  assert.equal(labelFrameDeterministic(frame(['• 3', '› Ask Codex to do anything', '  hostlab-e2e:27b default · /runs/x  Goal achieved (1m)', '  ← for agents · ? for shortcuts'])).class_name, 'idle_ready');
  assert.equal(labelFrameDeterministic(frame(['• Working (3s • esc to interrupt)', '› Ask Codex to do anything', '  hostlab-e2e:27b default · /runs/x  Goal achieved (1m)'])).class_name, 'working');
});

test("a spinner line above queued messages is a turn at work, after the turn's Stop hook", () => {
  const frame = spinner => ({harness: 'antigravity', scenario: 'turn_ends_reporting', hook: {hook_state: 'turn_ended', last_hook: 'Stop'},
    screen: {bottom_lines: ['  Would you like me to proceed with this plan?', spinner, '└ Tip: Press ctrl+r to review pending artifacts.',
      '▸ Without running tools, state in one sentence th... (alt+m to send immediately)', '───', '>', '───', '  Press up to edit queued messages  Gemini 3.8 Flash · low']}});
  for (const spinner of ['*  Generating...', '⢿  Working...', '⠋  Running command...', '⣾  Generating...']) {
    assert.equal(labelFrameDeterministic(frame(spinner)).class_name, 'working', spinner);
  }
  assert.equal(labelFrameDeterministic(frame('  ok')).class_name, 'idle_ready');
});

test("after its turn's Stop, a sub-agent still running is post-hook work; mid-turn it is work", () => {
  const frame = (hook, lines) => ({harness: 'claude-code', scenario: 'subagent_running', hook, screen: {bottom_lines: lines}});
  const stopped = {hook_state: 'turn_ended', last_hook: 'Stop'};
  const rule = '─'.repeat(60);
  assert.equal(labelFrameDeterministic(frame(stopped, ['✻ Waiting for 1 background agent to finish', rule, '❯', rule, '  ⏸ manual mode on · ? for shortcuts · ↓ to manage',
    '  ● main', '  ◯ general-purpose  List files in workspace folder  (12s) · ↓ 6.7k tokens'])).class_name, 'working_post_hook', 'with its panel below');
  const agy = {...frame(stopped, ['  ● Agent(self: File lister) · Gemini 3.8 Flash  Working · 8s', rule, '>', rule, '? for shortcuts                       Gemini 3.8 Flash · low · 1 subagent(s)']), harness: 'antigravity'};
  assert.equal(labelFrameDeterministic(agy).class_name, 'working_post_hook');
  const busy = {...frame(stopped, ['● Spawned 1 subagent (ctrl+o to expand)', '⣻  Delegating...', rule, '>', rule, '  ● Agent(self: File lister) · Gemini 3.8 Flash  Working · 8s', rule,
    'esc to cancel                       Gemini 3.8 Flash · low · 1 subagent(s)']), harness: 'antigravity'};
  assert.equal(labelFrameDeterministic(busy).class_name, 'working', 'its own spinner still runs');
  const sub = status => ({...frame(stopped, ['Count: 1', rule, '>', rule, `  ● Agent(self: File lister) · Gemini 3.8 Flash  ${status}`, rule,
    '? for shortcuts                       Gemini 3.8 Flash · low · 1 subagent(s)']), harness: 'antigravity'});
  assert.equal(labelFrameDeterministic(sub('Generating · 58s')).class_name, 'working_post_hook');
  assert.equal(labelFrameDeterministic(sub('Running command · 59s')).class_name, 'working_post_hook');
  assert.equal(labelFrameDeterministic(sub('Messaged Parent Agent · 1m23s')).class_name, 'idle_ready', 'a sub-agent that has reported back is done');
  assert.equal(labelFrameDeterministic(frame({hook_state: 'working', last_hook: 'PreToolUse'}, ['✽ Embellishing... (56s)', rule, '❯', rule, '  ⏸ manual mode on · esc to interrupt · ↓ to manage', '  ● main', '  ◯ Explore  List files'])).class_name, 'working');
});

test('frames of one scenario in one session share a split group, whatever their order', () => {
  const frame = (runId, cols, scenario) => ({run_id: runId, harness: 'codex', scenario, dims: {cols, rows: 24}, hook: {hook_state: 'ready'}, screen: {bottom_lines: ['› ']}});
  const id = (f, idx) => labelFrameDeterministic(f, idx).scenario_id;
  assert.equal(id(frame('r1', 80, 'tool_bash_ok'), 0), id(frame('r1', 80, 'tool_bash_ok'), 57));
  assert.notEqual(id(frame('r1', 80, 'tool_bash_ok'), 0), id(frame('r1', 120, 'tool_bash_ok'), 0));
  assert.notEqual(id(frame('r1', 80, 'tool_bash_ok'), 0), id(frame('r2', 80, 'tool_bash_ok'), 0));
});

test('entries of one transcript share a split group', () => {
  const raw = {type: 'user', message: {content: 'hi'}};
  const a = labelTranscriptRowDeterministic(raw, 'codex', 'observe-r1/codex-80x24', 0).scenario_id;
  const b = labelTranscriptRowDeterministic(raw, 'codex', 'observe-r1/codex-80x24', 99).scenario_id;
  assert.equal(a, b);
});

test('a question tool on the hook is a question, and a tip line is not tool output', () => {
  const picker = {harness: 'claude-code', scenario: 'goal_check', hook: {hook_state: 'waiting', last_hook: 'PermissionRequest', tool_name: 'AskUserQuestion'}, screen: {bottom_lines: ['Pick one?', '❯ 1. [ ] A', '  2. [ ] B', 'Enter to select · ↑/↓ to navigate · Esc to cancel']}};
  assert.equal(labelFrameDeterministic(picker).class_name, 'waiting_question');
  const thinking = {harness: 'claude-code', scenario: 'plain_short_turn', hook: {hook_state: 'working', last_hook: 'UserPromptSubmit'}, screen: {bottom_lines: ['✽ Stewing… (1m 17s)', "  ⎿  Tip: Use /btw to ask a quick side question without interrupting Claude's current work", '❯ ', '  ⏸ manual mode on · esc to interrupt']}};
  assert.equal(labelFrameDeterministic(thinking).class_name, 'working');
  const explore = {...thinking, hook: {hook_state: 'working', last_hook: 'PreToolUse', tool_name: 'Agent'}};
  assert.equal(labelFrameDeterministic(explore).class_name, 'working');
});

test('a row Jev was unsure about keeps its own label and source, with Jev\'s answer beside it', async () => {
  const {fetchFn} = stubFetch({type: 'choice', choice: 'waiting_question', confidence: 0.55});
  const row = await refineWithTeacher(AMBIGUOUS, jevTeacher({apiKey: 'test-key', fetchFn}));
  assert.equal(row.class_name, AMBIGUOUS.class_name);
  assert.equal(row.label_source, AMBIGUOUS.label_source);
  assert.deepEqual(row.teacher, {source: 'teacher_jev', choice: 'waiting_question', confidence: 0.55});
});

test('Jev confirms an entry only when it picks the same kind', async () => {
  const entry = {class_index: 1, class_name: 'agent_reply', label_source: 'hook_exact', harness: 'codex', entry_type: 'message', entry_snippet: 'ok'};
  const same = await refineConvWithTeacher(entry, jevTeacher({apiKey: 'k', fetchFn: stubFetch({type: 'choice', choice: 'agent_reply', confidence: 0.9}).fetchFn}));
  assert.equal(same.label_source, 'teacher_jev');
  const other = await refineConvWithTeacher(entry, jevTeacher({apiKey: 'k', fetchFn: stubFetch({type: 'choice', choice: 'internal_skip', confidence: 0.9}).fetchFn}));
  assert.equal(other.label_source, 'hook_exact');
  assert.deepEqual(other.teacher, {choice: 'internal_skip', confidence: 0.9});
});

test('a failed Jev call is counted with its cause, never silently dropped', async () => {
  const entry = {class_index: 1, class_name: 'agent_reply', label_source: 'hook_exact', harness: 'codex', entry_type: 'message', entry_snippet: 'ok'};
  const refused = jevTeacher({apiKey: 'k', retryDelayMs: 1, fetchFn: async () => ({ok: false, status: 429, text: async () => 'rate limited'})});
  await refineConvWithTeacher(entry, refused);
  await refineConvWithTeacher(entry, refused);
  assert.deepEqual(refused.failures, {count: 2, byCause: {'HTTP 429': 2}, first: 'HTTP 429: rate limited', retried: 6}, 'each call tried three times more');
  assert.equal(refused.calls, 8);
  const broken = jevTeacher({apiKey: 'k', fetchFn: async () => { throw new Error('socket hang up'); }});
  await refineConvWithTeacher(entry, broken);
  assert.deepEqual(broken.failures, {count: 1, byCause: {Error: 1}, first: 'Error: socket hang up'});
});

test('a settled frame after the interrupt key with no sign of work is idle, from the scenario, whatever the hook says', () => {
  const rule = '─'.repeat(60);
  const frame = (harness, scenario, stepIndex, lines, trigger = 'settled', hook = {hook_state: 'working', last_hook: 'UserPromptSubmit'}) => ({
    run_id: 'r1', harness, scenario, step_index: stepIndex, trigger, dims: {cols: 80, rows: 24}, pty: {ms_since_last_output: 5600}, hook, screen: {bottom_lines: lines},
  });
  const agyInterrupted = ['> Write a detailed 20-line explanation of terminal emulators.', 'Interrupted · What should Antigravity CLI do instead?', rule, '>', rule, '? for shortcuts'];
  const grokRestored = ['  ╭' + rule, '  │ ❯ Write a detailed 20-line explanation of terminal emulators.', '  ╰' + rule, '', '  Shift+Tab:mode  │  Ctrl+x:shortcuts'];
  for (const [harness, lines] of [['antigravity', agyInterrupted], ['grok', grokRestored]]) {
    for (const scenario of ['mid_turn_interrupt', 'mid_turn_interrupt_early']) {
      const row = labelFrameDeterministic(frame(harness, scenario, 1, lines));
      assert.equal(row.class_name, 'idle_ready');
      assert.equal(row.label_source, 'scenario_exact');
      assert.equal(row._ambiguous, false);
      assert.ok(!validateLabeledSurfaceRow(row).some(e => e.includes('label_source')));
    }
  }
  const sameHookNoFrame = labelFrameDeterministic(frame('antigravity', 'mid_turn_interrupt', 1, agyInterrupted, 'settled', {hook_state: null}));
  assert.equal(sameHookNoFrame.label_source, 'scenario_exact');
});

test('a frame after the interrupt key that still shows work, or before it, keeps its hook label', () => {
  const rule = '─'.repeat(60);
  const frame = (harness, stepIndex, lines, trigger = 'settled') => ({
    run_id: 'r1', harness, scenario: 'mid_turn_interrupt', step_index: stepIndex, trigger, dims: {cols: 80, rows: 24}, pty: {ms_since_last_output: 1100},
    hook: {hook_state: 'working', last_hook: 'UserPromptSubmit'}, screen: {bottom_lines: lines},
  });
  const agyWorking = ['> Write a detailed 20-line explanation of terminal emulators.', '⣽ Generating...', rule, '>', rule, 'esc to cancel'];
  const grokWaiting = ['    ⠹ Waiting for response… 0.3s', '', '  ╭' + rule, '  │ ❯', '  ╰' + rule, '', '  Shift+Tab:mode  │  Ctrl+c:cancel  │  Ctrl+x:shortcuts'];
  const idle = ['Interrupted · What should Antigravity CLI do instead?', rule, '>', rule, '? for shortcuts'];
  for (const [harness, lines] of [['antigravity', agyWorking], ['grok', grokWaiting]]) {
    const row = labelFrameDeterministic(frame(harness, 1, lines));
    assert.equal(row.class_name, 'working');
    assert.equal(row.label_source, 'hook_exact');
  }
  assert.equal(labelFrameDeterministic(frame('antigravity', 0, idle)).label_source, 'hook_exact', 'before the interrupt key');
  assert.equal(labelFrameDeterministic(frame('antigravity', 1, idle, 'hook')).label_source, 'hook_exact', 'a hook frame, not a settled one');
  assert.equal(labelFrameDeterministic({...frame('antigravity', 1, idle), scenario: 'plain_short_turn'}).label_source, 'hook_exact', 'another scenario');
  assert.equal(labelFrameDeterministic(frame('grok', 1, ['', ''])).class_name, 'working', 'a blank screen is still drawing');
});

test('a server error is tried again, and an answer after it counts', async () => {
  let n = 0;
  const fetchFn = async () => (++n < 3 ? {ok: false, status: 503, text: async () => 'busy'} : {ok: true, json: async () => ({answers: {class_name: {choice: 'idle_ready', confidence: 0.9}}, usage: {input_tokens: 10}})});
  const teacher = jevTeacher({apiKey: 'k', retryDelayMs: 1, fetchFn});
  const row = await refineWithTeacher(AMBIGUOUS, teacher);
  assert.equal(row.teacher.choice, 'idle_ready');
  assert.deepEqual(teacher.failures, {count: 0, byCause: {}, first: null, retried: 2});
});

test('the LLM reader is the local Qwen on Ollama: the screen alone, structured output, no key, thinking off', async () => {
  const calls = [];
  let turns = 0;
  const fetchFn = async (url, init) => {
    calls.push({url, init, body: JSON.parse(init.body)});
    return {ok: true, json: async () => ({choices: [{message: {content: '{"choice":"waiting_permission","confidence":0.8}'}}], usage: {prompt_tokens: 700, completion_tokens: 20}})};
  };
  const teacher = llmTeacher({fetchFn, limiter: async () => { turns++; }});
  const row = await refineWithTeacher(AMBIGUOUS, teacher);
  assert.equal(calls[0].url, 'http://127.0.0.1:11434/v1/chat/completions');
  assert.equal(calls[0].init.headers.Authorization, undefined);
  assert.equal(calls[0].body.model, 'qwen3.6:35b-a3b-mxfp8');
  assert.equal(calls[0].body.reasoning_effort, 'none');
  assert.deepEqual(calls[0].body.response_format.json_schema.schema.properties.choice.enum, SURFACE_CLASSES);
  const prompt = calls[0].body.messages[0].content;
  for (const word of ['PermissionRequest', 'permission_prompt', 'Hook']) assert.ok(!prompt.includes(word), word);
  assert.deepEqual(row.teacher, {source: 'teacher_llm', choice: 'waiting_permission', confidence: 0.8});
  assert.equal(row.class_name, AMBIGUOUS.class_name);
  assert.equal(turns, 1);
  assert.deepEqual([teacher.inputTokens, teacher.outputTokens, teacher.calls], [700, 20, 1]);
});

test("Antigravity's executor error ends a turn on an error, as the other harnesses' error wordings do", () => {
  const rule = '─'.repeat(40);
  const lines = ['⚠ agent executor error: generating and executing: Error 500, Message: {"error":{}}', 'Error ID: 5cecea8e-5', rule, '>', rule, '? for shortcuts  Gemini 3.8 Flash · low'];
  const f = {harness: 'antigravity', scenario: 'tool_bash_ok', trigger: 'settled', hook: {hook_state: 'turn_ended', last_hook: 'Stop'}, screen: {bottom_lines: lines}};
  assert.equal(labelFrameDeterministic(f).class_name, 'error_or_limit');
});

test("Antigravity's permission prompt reads waiting while its hooks say working, however far its options wrap", () => {
  const frame = lines => ({harness: 'antigravity', scenario: 'permission_prompt', trigger: 'settled', hook: {hook_state: 'working'}, screen: {bottom_lines: lines}});
  const wrapped = [
    '   touch ~/hostlab-perm-probe', '', 'Run this command?', '> 1. Yes, run command',
    '  2. Yes, and always allow in this conversation for commands that start with', "'touch'",
    "  3. Yes, and always allow for commands that start with 'touch' (Persist to", 'settings.json)', '  4. No, cancel', '',
    '  ↑/↓ Navigate · tab Amend · ctrl+g edit/expand command', 'esc to cancel                                             Gemini 3.8 Flash · low',
  ];
  assert.equal(labelFrameDeterministic(frame(wrapped)).class_name, 'waiting_permission');
  assert.equal(labelFrameDeterministic(frame(['Run this command?', '◦ Working… (3s)', 'esc to cancel'])).class_name, 'working');
});

test('a screen still running its turn reads working, though the hook already says ready or turn ended', () => {
  const frame = (state, lines, harness = 'antigravity') => ({harness, scenario: 'plain_short_turn', trigger: 'hook', hook: {hook_state: state}, screen: {bottom_lines: lines}});
  const agy = ['> Reply with ok.', '*  Generating...', '───', '>', '───', 'esc to cancel  Gemini 3.8 Flash · low'];
  assert.equal(labelFrameDeterministic(frame('ready', agy)).class_name, 'working');
  const grok = ['  * Responding... 0.2s  19s [down]11.4k [stop]', '  │ ❯  │', '  Shift+Tab:mode  │  Ctrl+c:cancel  │  Ctrl+x:shortcuts'];
  assert.equal(labelFrameDeterministic(frame('turn_ended', grok, 'grok')).class_name, 'working');
  const idle = ['  Worked for 10s', '  │ ❯  │', '  Shift+Tab:mode  │  Ctrl+x:shortcuts'];
  assert.equal(labelFrameDeterministic(frame('turn_ended', idle, 'grok')).class_name, 'idle_ready');
  assert.equal(labelFrameDeterministic(frame('ready', ['? for shortcuts'])).class_name, 'idle_ready');
});

test("Grok's permission menu reads waiting while its hooks say working", () => {
  const frame = lines => ({harness: 'grok', scenario: 'permission_prompt', trigger: 'settled', hook: {hook_state: 'working'}, screen: {bottom_lines: lines}});
  const menu = ['  ┃  1 (●) Yes, and don\'t ask again for anything (always-approve mode)', '  ┃  2 (○) Always allow: false', '  ┃  3 (○) Yes, proceed',
                '  ┃  4 (○) No, reject (type to add feedback)', '  ┃  5 (○) Never allow: false', '  ↑/↓:choose  │  Ctrl+c:cancel  │  Esc:scrollback'];
  assert.equal(labelFrameDeterministic(frame(menu)).class_name, 'waiting_permission');
  assert.equal(labelFrameDeterministic(frame(['  ⠸ Responding… 0.0s', '  │ ❯  │', '  Shift+Tab:mode  │  Ctrl+c:cancel'])).class_name, 'working');
});

test('an entry is cut to 512 characters unless the caller asks for all of it', () => {
  const reply = 'x'.repeat(700) + ' Would you like me to proceed?';
  const raw = {type: 'assistant', message: {role: 'assistant', content: [{type: 'text', text: reply}]}};
  assert.equal(labelTranscriptRowDeterministic(raw, 'claude-code').entry_snippet.length, 512);
  const whole = labelTranscriptRowDeterministic(raw, 'claude-code', 'transcript:0', 0, Infinity);
  assert.equal(whole.class_name, 'agent_reply');
  assert.ok(whole.entry_snippet.endsWith('proceed?'));
});

test('an error with a later prompt and reply below it is not the latest thing on screen', () => {
  const frame = lines => ({harness: 'antigravity', scenario: 'goal_post_stop_check', trigger: 'settled', hook: {hook_state: 'turn_ended'}, screen: {bottom_lines: lines}});
  const error = ['⚠ agent executor error: generating and executing: Error 400', 'Error ID: e2df-13'];
  assert.equal(labelFrameDeterministic(frame([...error, '>', '? for shortcuts'])).class_name, 'error_or_limit');
  assert.equal(labelFrameDeterministic(frame([...error, '> /goal Reply with ok and complete the goal.', '  ok', '>', '? for shortcuts'])).class_name, 'idle_ready');
});

test("frames and transcripts observed on the quick tier's small model are not labelled; its missing-model error launch is", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sense-teacher-tier-'));
  const frames = fs.readFileSync(path.join(FIXTURES, 'sample-frames.jsonl'), 'utf8').trim().split('\n').map(l => JSON.parse(l));
  const cell = (run, name, profile, rows, transcript) => {
    const dir = path.join(tmpDir, run, name);
    fs.mkdirSync(dir, {recursive: true});
    fs.writeFileSync(path.join(tmpDir, run, 'run.json'), JSON.stringify({model_profile: profile}));
    fs.writeFileSync(path.join(dir, 'frames.jsonl'), rows.map(r => JSON.stringify(r)).join('\n') + '\n');
    if (transcript) fs.copyFileSync(path.join(FIXTURES, 'sample-transcript.jsonl'), path.join(dir, 'transcript.jsonl'));
  };
  const as = (profile, model, runId, scenario) => frames.map(f => ({...f, model_profile: profile, model, run_id: runId, scenario: scenario ?? f.scenario}));
  cell('observe-a', 'claude-code-120x40', 'local', as('local', 'hostlab-granite:3b', 'A'), true);
  cell('observe-a', 'claude-code-120x40-model_api_error', 'local', as('local', 'hostlab-missing:0b', 'A', 'model_api_error'), false);
  cell('observe-b', 'claude-code-120x40', 'e2e', as('e2e', 'hostlab-e2e:27b', 'B'), true);

  const res = await runTeacherPipeline({observePath: tmpDir, outDir: path.join(tmpDir, 'dataset'), useTeacher: false});
  const surface = fs.readFileSync(res.surfacePath, 'utf8').trim().split('\n').map(l => JSON.parse(l));
  const observed = surface.filter(r => ['A', 'B'].includes(r.frame.run_id) && r.label_source !== 'contrastive_synthetic');
  assert.equal(observed.filter(r => r.frame.run_id === 'B').length, frames.length);
  assert.deepEqual([...new Set(observed.filter(r => r.frame.run_id === 'A').map(r => r.frame.scenario))], ['model_api_error']);
  const conv = fs.readFileSync(res.conversationPath, 'utf8').trim().split('\n').map(l => JSON.parse(l));
  const runs = new Set(conv.map(r => r.scenario_id.split(':')[1]).filter(s => s.startsWith('observe-')).map(s => s.split('/')[0]));
  assert.deepEqual([...runs], ['observe-b']);
});

test('a blank pane is still drawing, whatever its hook says', () => {
  for (const hookState of ['ready', 'turn_ended', null]) {
    const blank = {schema: 'hostlab.observe.frame/1', harness: 'claude-code', scenario: 'cold_boot_idle', screen: {bottom_lines: ['', '  ']},
                   hook: {hook_state: hookState}, pty: {ms_since_last_output: 80}};
    const labeled = labelFrameDeterministic(blank);
    assert.equal(labeled.class_name, 'working');
    assert.equal(labeled.label_source, 'scenario_exact');
  }
});
