/** Input & labeled dataset schema validators for `fab7hq/sense` (ADR-0001, ADR-0002).
 *  Validates:
 *  - `frames.jsonl` (`hostlab.observe.frame/1`)
 *  - `transcript.jsonl` across claude-code, codex, grok, and antigravity
 *  - `dataset/labeled_surface.jsonl` (`SurfaceState` 0..7 + affordances)
 *  - `dataset/labeled_conversation.jsonl` (`ConversationEntry` 0..4)
 *  - `ask`, `rule` and `window` label rows for the new heads
 */
import fs from 'node:fs';

export const VALID_HARNESSES = new Set(['claude-code', 'codex', 'grok', 'antigravity']);
// `held`: taken at a set time while a state holds, however busy the screen is.
export const VALID_TRIGGERS = new Set(['settled', 'hook', 'held']);
export const VALID_HOOK_STATES = new Set(['ready', 'working', 'waiting', 'turn_ended', 'ended', null]);

export const SURFACE_CLASSES = [
  'idle_ready',
  'working',
  'working_post_hook',
  'waiting_permission',
  'waiting_question',
  'waiting_trust_or_auth',
  'error_or_limit',
];

export const CONVERSATION_CLASSES = [
  'person_message',
  'agent_reply',
  'tool_step_ok',
  'tool_step_failed',
  'internal_skip',
];

export const VALID_LABEL_SOURCES = new Set(['hook_exact', 'scenario_exact', 'teacher_local', 'teacher_jev', 'contrastive_synthetic']);

export function validateObserveFrame(frame) {
  const errors = [];
  if (!frame || typeof frame !== 'object') return ['frame must be an object'];
  if (frame.schema !== 'hostlab.observe.frame/1') errors.push(`schema=${frame.schema}`);
  if (typeof frame.run_id !== 'string' || !frame.run_id) errors.push('run_id must be non-empty string');
  if (!VALID_HARNESSES.has(frame.harness)) errors.push(`invalid harness=${frame.harness}`);
  if (typeof frame.host_version !== 'string' || !frame.host_version) errors.push('host_version must be non-empty string');
  if (typeof frame.model_profile !== 'string' || !frame.model_profile) errors.push('model_profile must be non-empty string');
  if (typeof frame.model !== 'string' || !frame.model) errors.push('model must be non-empty string');
  if (typeof frame.scenario !== 'string' || !frame.scenario) errors.push('scenario must be non-empty string');
  if (!Number.isInteger(frame.step_index) || frame.step_index < 0) errors.push('step_index must be integer >= 0');
  if (!VALID_TRIGGERS.has(frame.trigger)) errors.push(`invalid trigger=${frame.trigger}`);
  if (!Number.isInteger(frame.timestamp_ms) || frame.timestamp_ms <= 0) errors.push('timestamp_ms must be positive integer');
  if (!Number.isInteger(frame.seq) || frame.seq < 1) errors.push(`seq must be integer >= 1 (got ${frame.seq})`);

  if (!frame.dims || !Number.isInteger(frame.dims.cols) || !Number.isInteger(frame.dims.rows)) {
    errors.push('dims.cols and dims.rows must be integers');
  }

  const pty = frame.pty;
  if (!pty || typeof pty !== 'object') {
    errors.push('pty must be an object');
  } else {
    if (!Number.isInteger(pty.ms_since_last_output) || pty.ms_since_last_output < 0) {
      errors.push('pty.ms_since_last_output must be integer >= 0');
    }
    if (frame.trigger === 'settled' && pty.ms_since_last_output < 150) {
      errors.push(`settled frame must have ms_since_last_output >= 150 (got ${pty.ms_since_last_output})`);
    }
    if (!Number.isInteger(pty.ms_since_last_input) || pty.ms_since_last_input < 0) {
      errors.push('pty.ms_since_last_input must be integer >= 0');
    }
    if (!Number.isInteger(pty.bytes_since_last_input) || pty.bytes_since_last_input < 0) {
      errors.push('pty.bytes_since_last_input must be integer >= 0');
    }
    if (
      !pty.cursor ||
      !Number.isInteger(pty.cursor.row) ||
      !Number.isInteger(pty.cursor.col) ||
      pty.cursor.row < 0 ||
      pty.cursor.col < 0 ||
      (frame.dims && (pty.cursor.row >= frame.dims.rows || pty.cursor.col >= frame.dims.cols)) ||
      typeof pty.cursor.visible !== 'boolean'
    ) {
      errors.push('pty.cursor invalid');
    }
    if (typeof pty.alt_screen !== 'boolean') errors.push('pty.alt_screen must be boolean');
    if (typeof pty.bracketed_paste !== 'boolean') errors.push('pty.bracketed_paste must be boolean');
    if (typeof pty.osc_title !== 'string') errors.push('pty.osc_title must be string');
  }

  const screen = frame.screen;
  if (!screen || typeof screen !== 'object') {
    errors.push('screen must be an object');
  } else {
    if (!Array.isArray(screen.bottom_lines) || screen.bottom_lines.length > 20 || !screen.bottom_lines.every(l => typeof l === 'string')) {
      errors.push('screen.bottom_lines must be array of <= 20 strings');
    }
    if (!Number.isInteger(screen.non_empty_line_count) || screen.non_empty_line_count < 0) {
      errors.push('screen.non_empty_line_count must be integer >= 0');
    }
    if (typeof screen.ansi_digest !== 'string' || !/^[0-9a-f]{64}$/.test(screen.ansi_digest)) {
      errors.push('screen.ansi_digest must be 64-char sha256 hex');
    }
  }

  const hook = frame.hook;
  if (!hook || typeof hook !== 'object') {
    errors.push('hook must be an object');
  } else {
    if (hook.last_hook !== null && typeof hook.last_hook !== 'string') {
      errors.push('hook.last_hook must be string or null');
    }
    if (!VALID_HOOK_STATES.has(hook.hook_state)) {
      errors.push(`invalid hook.hook_state=${hook.hook_state}`);
    }
    if (hook.ms_since_last_hook !== null && (!Number.isInteger(hook.ms_since_last_hook) || hook.ms_since_last_hook < 0)) {
      errors.push('hook.ms_since_last_hook must be integer >= 0 or null');
    }
    if (hook.tool_name !== null && typeof hook.tool_name !== 'string') {
      errors.push('hook.tool_name must be string or null');
    }
    if (hook.transcript_path !== null && typeof hook.transcript_path !== 'string') {
      errors.push('hook.transcript_path must be string or null');
    }
  }

  return errors;
}

export function validateFramesJsonlFile(filePath) {
  const raw = fs.readFileSync(filePath, 'utf8');
  const lines = raw.split('\n').filter(l => l.trim().length > 0);
  const errors = [];
  const rows = [];
  for (let i = 0; i < lines.length; i++) {
    let parsed;
    try {
      parsed = JSON.parse(lines[i]);
    } catch (e) {
      errors.push(`line ${i + 1}: invalid JSON (${e.message})`);
      continue;
    }
    const rowErrs = validateObserveFrame(parsed);
    for (const err of rowErrs) {
      errors.push(`line ${i + 1}: ${err}`);
    }
    rows.push(parsed);
  }
  return {count: rows.length, rows, errors};
}

/** Validates one line of a native session transcript.jsonl across:
 *  - Claude Code: `{type: "user"|"assistant"|"system"|"progress"|..., message?: ...}`
 *  - Codex: `{type: "session_meta"|"response_item"|"event_msg"|"turn_context", payload?: ...}`
 *  - Grok: `{session_id?: ..., update?: ..., type?: ..., role?: ...}`
 *  - Antigravity: `{step_index?: number, type: "USER_INPUT"|"PLANNER_RESPONSE"|..., content?: ...}`
 */
export function validateTranscriptRow(row) {
  if (!row || typeof row !== 'object' || Array.isArray(row)) {
    return ['transcript row must be a JSON object'];
  }
  const hasType = typeof row.type === 'string' && row.type.length > 0;
  const hasRole = typeof row.role === 'string' && row.role.length > 0;
  const hasUpdate = row.update && typeof row.update === 'object';
  const hasMessage = row.message && typeof row.message === 'object';
  const hasEvent = typeof row.event === 'string' && row.event.length > 0;
  if (!hasType && !hasRole && !hasUpdate && !hasMessage && !hasEvent) {
    return ['transcript row must have at least one of type, role, update, message, or event'];
  }
  return [];
}

export function validateTranscriptJsonlFile(filePath) {
  const raw = fs.readFileSync(filePath, 'utf8');
  const lines = raw.split('\n').filter(l => l.trim().length > 0);
  const errors = [];
  const rows = [];
  for (let i = 0; i < lines.length; i++) {
    let parsed;
    try {
      parsed = JSON.parse(lines[i]);
    } catch (e) {
      errors.push(`line ${i + 1}: invalid JSON (${e.message})`);
      continue;
    }
    const rowErrs = validateTranscriptRow(parsed);
    for (const err of rowErrs) {
      errors.push(`line ${i + 1}: ${err}`);
    }
    rows.push(parsed);
  }
  return {count: rows.length, rows, errors};
}

export function validateLabeledSurfaceRow(row) {
  const errors = [];
  if (!row || typeof row !== 'object') return ['row must be an object'];
  if (!Number.isInteger(row.class_index) || row.class_index < 0 || row.class_index >= SURFACE_CLASSES.length) {
    errors.push(`invalid class_index=${row.class_index}`);
  }
  if (row.class_name !== SURFACE_CLASSES[row.class_index]) {
    errors.push(`class_name=${row.class_name} does not match class_index=${row.class_index}`);
  }
  if (typeof row.scenario_id !== 'string' || !row.scenario_id) {
    errors.push('scenario_id must be a non-empty string');
  }
  if (!VALID_LABEL_SOURCES.has(row.label_source)) {
    errors.push(`invalid label_source=${row.label_source}`);
  }
  if (row.pair_id !== undefined && row.pair_id !== null && (typeof row.pair_id !== 'string' || !row.pair_id)) {
    errors.push('pair_id must be a non-empty string when present');
  }
  if (!Array.isArray(row.affordances)) {
    errors.push('affordances must be an array');
  }
  const frameErrs = validateObserveFrame(row.frame);
  for (const e of frameErrs) errors.push(`frame.${e}`);
  return errors;
}

export function validateLabeledConversationRow(row) {
  const errors = [];
  if (!row || typeof row !== 'object') return ['row must be an object'];
  if (!Number.isInteger(row.class_index) || row.class_index < 0 || row.class_index >= CONVERSATION_CLASSES.length) {
    errors.push(`invalid class_index=${row.class_index}`);
  }
  if (row.class_name !== CONVERSATION_CLASSES[row.class_index]) {
    errors.push(`class_name=${row.class_name} does not match class_index=${row.class_index}`);
  }
  if (typeof row.scenario_id !== 'string' || !row.scenario_id) {
    errors.push('scenario_id must be a non-empty string');
  }
  if (!VALID_LABEL_SOURCES.has(row.label_source)) {
    errors.push(`invalid label_source=${row.label_source}`);
  }
  if (row.pair_id !== undefined && row.pair_id !== null && (typeof row.pair_id !== 'string' || !row.pair_id)) {
    errors.push('pair_id must be a non-empty string when present');
  }
  if (typeof row.harness !== 'string' || ! row.harness) {
    errors.push('harness must be a non-empty string');
  }
  if (typeof row.entry_type !== 'string' || !row.entry_type) {
    errors.push('entry_type must be a non-empty string');
  }
  if (typeof row.entry_snippet !== 'string') {
    errors.push('entry_snippet must be a string');
  }
  return errors;
}

/** Rows for the Ask, rule-relevance and recall-net heads. Every label comes from a person,
 *  a template, the paper or, for the gold set, the current harness; a local model is never a source. */
export const ASK_TASK_CLASSES = ['question', 'research', 'clarify', 'plan', 'implement', 'diagnose', 'review', 'operate', 'document'];
export const ASK_RESULT_CLASSES = ['answer', 'plan', 'workspace_change', 'evidence', 'continuing_objective'];
export const ASK_EFFECT_CLASSES = ['read', 'write', 'execute', 'external_effect'];
export const ASK_ROUTE_CLASSES = ['direct', 'plan', 'goal', 'review'];
export const LABEL_SOURCES = new Set(['owner', 'template', 'paper', 'owner_edit', 'harness']);
export const SPLITS = new Set(['train', 'calibration', 'test']);

const isText = value => typeof value === 'string' && value.length > 0;

function checkClasses(errors, name, values, classes) {
  if (!Array.isArray(values) || values.length === 0) {
    errors.push(`${name} must be a non-empty array`);
    return;
  }
  for (const value of values) {
    if (!classes.includes(value)) errors.push(`unknown ${name} class=${value}`);
  }
}

function checkCommon(errors, row) {
  if (!isText(row.id)) errors.push('id must be a non-empty string');
  if (!LABEL_SOURCES.has(row.source)) errors.push(`invalid source=${row.source}`);
  if (!SPLITS.has(row.split)) errors.push(`invalid split=${row.split}`);
  if (row.source === 'template' && row.split !== 'train') errors.push('template rows are train only');
  if (row.pair_id !== undefined && !isText(row.pair_id)) errors.push('pair_id must be a non-empty string when present');
}

function checkAsk(errors, row) {
  if (!isText(row.text)) errors.push('text must be a non-empty string');
  checkClasses(errors, 'task', row.task, ASK_TASK_CLASSES);
  if (!ASK_RESULT_CLASSES.includes(row.result)) errors.push(`unknown result class=${row.result}`);
  checkClasses(errors, 'effects', row.effects, ASK_EFFECT_CLASSES);
  if (!ASK_ROUTE_CLASSES.includes(row.route)) errors.push(`unknown route class=${row.route}`);
  if (typeof row.route_ambiguous !== 'boolean') errors.push('route_ambiguous must be boolean');
  if (row.route_ambiguous) {
    const accepted = row.accepted_routes;
    const valid =
      Array.isArray(accepted) &&
      accepted.length === 2 &&
      accepted[0] !== accepted[1] &&
      accepted.every(route => ASK_ROUTE_CLASSES.includes(route)) &&
      accepted.includes(row.route);
    if (!valid) errors.push('an ambiguous route needs accepted_routes: two distinct routes including route');
  }
}

function checkRule(errors, row) {
  if (!isText(row.ask)) errors.push('ask must be a non-empty string');
  if (!isText(row.rule)) errors.push('rule must be a non-empty string');
  if (typeof row.relevant !== 'boolean') errors.push('relevant must be boolean');
}

function checkWindow(errors, row) {
  if (!isText(row.requirement)) errors.push('requirement must be a non-empty string');
  if (!isText(row.window)) errors.push('window must be a non-empty string');
  if (!row.dag || typeof row.dag !== 'object') errors.push('dag must be an object');
  if (typeof row.explained !== 'boolean') errors.push('explained must be boolean');
}

/** The case kinds an Ask's plan pick is reported by (plans/sense-harden/spec/cases.md, S6). */
export const PLAN_CASES = ['names_plan', 'continues', 'new_plan', 'shares_words', 'unrelated'];

function checkTurnEnd(errors, row) {
  if (!isText(row.harness)) errors.push('harness must be a non-empty string');
  if (!isText(row.text)) errors.push('text must be a non-empty string');
  if (typeof row.asks !== 'boolean') errors.push('asks must be boolean');
}

function checkPlan(errors, row) {
  for (const field of ['ask', 'text', 'plan', 'title', 'candidate']) {
    if (!isText(row[field])) errors.push(`${field} must be a non-empty string`);
  }
  if (typeof row.belongs !== 'boolean') errors.push('belongs must be boolean');
  if (!PLAN_CASES.includes(row.case)) errors.push(`unknown case=${row.case}`);
}

const KIND_CHECKS = {ask: checkAsk, rule: checkRule, window: checkWindow, turn_end: checkTurnEnd, plan: checkPlan};

export function validateLabelRow(row) {
  if (!row || typeof row !== 'object') return ['row must be an object'];
  const checkKind = KIND_CHECKS[row.kind];
  if (!checkKind) return [`unknown kind=${row.kind}`];
  const errors = [];
  checkCommon(errors, row);
  checkKind(errors, row);
  return errors;
}

export function validateLabelJsonlFile(filePath) {
  const lines = fs.readFileSync(filePath, 'utf8').split('\n').filter(line => line.trim().length > 0);
  const errors = [];
  const rows = [];
  lines.forEach((line, i) => {
    let row;
    try {
      row = JSON.parse(line);
    } catch (e) {
      errors.push(`line ${i + 1}: invalid JSON (${e.message})`);
      return;
    }
    for (const err of validateLabelRow(row)) errors.push(`line ${i + 1}: ${err}`);
    rows.push(row);
  });
  return {count: rows.length, rows, errors};
}
