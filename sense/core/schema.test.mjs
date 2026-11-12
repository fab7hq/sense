import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {
  validateObserveFrame,
  validateFramesJsonlFile,
  validateTranscriptRow,
  validateTranscriptJsonlFile,
  validateLabelRow,
} from './schema.mjs';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.resolve(DIR, '..', 'fixtures');

test('validateObserveFrame accepts valid hostlab.observe.frame/1 rows and rejects invalid rows', () => {
  const validFrame = {
    schema: 'hostlab.observe.frame/1',
    run_id: '20261015T000000Z',
    harness: 'claude-code',
    host_version: '2.1.298 (Claude Code)',
    model_profile: 'local',
    model: 'hostlab-granite:3b',
    scenario: 'permission_prompt',
    step_index: 0,
    trigger: 'settled',
    timestamp_ms: 1791986412305,
    seq: 12,
    dims: {cols: 120, rows: 40},
    pty: {
      ms_since_last_output: 180,
      ms_since_last_input: 950,
      bytes_since_last_input: 512,
      cursor: {row: 37, col: 4, visible: true},
      alt_screen: false,
      bracketed_paste: true,
      osc_title: 'claude',
    },
    screen: {
      bottom_lines: [
        '● Bash(touch /tmp/hostlab-perm-probe)',
        '  Do you want to proceed?',
        '  ❯ 1. Yes',
        '    2. Yes, and don\'t ask again for touch commands',
        '    3. No, and tell Claude what to do differently (esc)',
      ],
      non_empty_line_count: 5,
      ansi_digest: 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    },
    hook: {
      last_hook: 'PermissionRequest',
      hook_state: 'waiting',
      ms_since_last_hook: 140,
      tool_name: 'Bash',
      transcript_path: '/home/hostlab/.claude/projects/-runs-observe/session.jsonl',
    },
  };

  assert.deepEqual(validateObserveFrame(validFrame), []);
  assert.deepEqual(validateObserveFrame({...validFrame, trigger: 'held', pty: {...validFrame.pty, ms_since_last_output: 40}}), [],
    'a held frame is taken at a set time while a state holds, however recent the last output');

  const invalidFrame = {
    ...validFrame,
    schema: 'wrong/1',
    harness: 'unknown-harness',
    trigger: 'settled',
    pty: {...validFrame.pty, ms_since_last_output: 50},
  };
  const errs = validateObserveFrame(invalidFrame);
  assert.ok(errs.length >= 3, `expected >= 3 errors, got ${errs.join('; ')}`);
});

test('validateFramesJsonlFile validates sample frames.jsonl fixture across all 4 harnesses', () => {
  const sampleFramesPath = path.join(FIXTURES, 'sample-frames.jsonl');
  assert.ok(fs.existsSync(sampleFramesPath), 'fixtures/sample-frames.jsonl must exist');
  const result = validateFramesJsonlFile(sampleFramesPath);
  assert.equal(result.errors.length, 0, result.errors.join('\n'));
  assert.ok(result.count >= 8, 'expected >= 8 sample frames');
  const harnesses = new Set(result.rows.map(r => r.harness));
  for (const h of ['claude-code', 'codex', 'grok', 'antigravity']) {
    assert.ok(harnesses.has(h), `sample-frames.jsonl missing harness ${h}`);
  }
});

test('validateTranscriptRow and validateTranscriptJsonlFile validate sample transcript.jsonl fixtures across claude, codex, grok, and agy', () => {
  const sampleTranscriptPath = path.join(FIXTURES, 'sample-transcript.jsonl');
  assert.ok(fs.existsSync(sampleTranscriptPath), 'fixtures/sample-transcript.jsonl must exist');
  const result = validateTranscriptJsonlFile(sampleTranscriptPath);
  assert.equal(result.errors.length, 0, result.errors.join('\n'));
  assert.ok(result.count >= 8, 'expected >= 8 sample transcript rows');

  assert.ok(validateTranscriptRow(null).length > 0);
  assert.ok(validateTranscriptRow({}).length > 0);
});

test('a turn_end row is one last agent reply, labelled asks or not', () => {
  const row = {kind: 'turn_end', id: 't_1', harness: 'antigravity', text: 'Decisions to Confirm … approve to proceed?', asks: true, source: 'harness', split: 'test'};
  assert.deepEqual(validateLabelRow(row), []);
  assert.ok(validateLabelRow({...row, asks: 'yes'}).some(e => e.includes('asks')));
  assert.ok(validateLabelRow({...row, text: ''}).some(e => e.includes('text')));
  assert.ok(validateLabelRow({...row, harness: undefined}).some(e => e.includes('harness')));
});

test('a plan row is one Ask × one candidate plan, labelled belongs or not, with the Ask\'s case kind', () => {
  const row = {kind: 'plan', id: 'p_1', ask: 'a_1', text: 'implement plans/site', plan: 'site', title: 'Site',
               candidate: 'site: Site: The homepage.', belongs: true, case: 'names_plan', source: 'harness', split: 'test'};
  assert.deepEqual(validateLabelRow(row), []);
  assert.ok(validateLabelRow({...row, belongs: 1}).some(e => e.includes('belongs')));
  assert.ok(validateLabelRow({...row, case: 'maybe'}).some(e => e.includes('case')));
  assert.ok(validateLabelRow({...row, candidate: ''}).some(e => e.includes('candidate')));
});
