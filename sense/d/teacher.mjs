#!/usr/bin/env node
/** Hybrid teacher labeling and contrastive negative generator (ADR-0002 / Step 1.2).
 *
 *  Consumes an observation run directory (or JSONL file) containing `frames.jsonl`
 *  (`hostlab.observe.frame/1`) and `transcript.jsonl`, and writes:
 *    - `dataset/labeled_surface.jsonl` (`SurfaceState` 0..7 + `affordances`)
 *    - `dataset/labeled_conversation.jsonl` (`ConversationEntry` 0..4)
 *
 *  Combines:
 *    1. Tier 1 (`hook_exact`): Deterministic scenario, hook, and schema ground truth; `scenario_exact` where the
 *       scenario says what the hooks cannot (a settled frame after the harness's own interrupt key)
 *    2. Tier 2 (`teacher_jev`): TypeSafe's Jev reviews ambiguous transition frames, within a dollar budget
 *    3. Tier 3 (`contrastive_synthetic`): Paired contrastive negatives tagged with shared `pair_id`
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  SURFACE_CLASSES,
  CONVERSATION_CLASSES,
  validateObserveFrame,
  validateLabeledSurfaceRow,
  validateLabeledConversationRow,
} from '../core/schema.mjs';
import {createLimiter} from '../core/limit.mjs';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(DIR, '..');

const HARNESSES = ['claude-code', 'codex', 'grok', 'antigravity'];
const GEOMETRIES = [
  {cols: 120, rows: 40},
  {cols: 80, rows: 24},
];

function sha256Hex(str) {
  return crypto.createHash('sha256').update(str, 'utf8').digest('hex');
}

/** Extracts clickable keystroke affordances from the bottom lines of a waiting screen. */
export function extractAffordances(className, bottomLines = []) {
  if (
    className !== 'waiting_permission' &&
    className !== 'waiting_question' &&
    className !== 'waiting_trust_or_auth'
  ) {
    if (className === 'working' || className === 'working_post_hook') {
      return [
        {
          label: 'Interrupt (Esc)',
          keys_b64: Buffer.from('\x1b').toString('base64'),
        },
      ];
    }
    return [];
  }

  const affordances = [];
  const scanLines = bottomLines.slice(-12);
  const numberedRe = /^\s*[❯>▶*•]?\s*([1-9])[.)]\s+(.+)$/;

  for (const line of scanLines) {
    const m = numberedRe.exec(line);
    if (m) {
      const num = m[1];
      const rawText = m[2].trim().replace(/\s*\(esc\)\s*$/i, '');
      const shortText = rawText.split(',')[0].trim().slice(0, 24);
      affordances.push({
        label: `${shortText} (${num})`,
        keys_b64: Buffer.from(`${num}\r`).toString('base64'),
      });
    }
  }

  const joined = scanLines.join('\n');
  if (affordances.length === 0 && (/\[y\/n\]/i.test(joined) || /\(y\/n\)/i.test(joined))) {
    affordances.push(
      {label: 'Yes (y)', keys_b64: Buffer.from('y\r').toString('base64')},
      {label: 'No (n)', keys_b64: Buffer.from('n\r').toString('base64')}
    );
  }

  const escB64 = Buffer.from('\x1b').toString('base64');
  if (!affordances.some(a => a.keys_b64 === escB64)) {
    affordances.push({
      label: 'Cancel (Esc)',
      keys_b64: escB64,
    });
  }

  return affordances;
}

// A harness's own words when it waits for the person to trust a folder, sign in or finish its setup.
const TRUST_TEXT =
  /trust this folder|trust the contents|Do you trust the files|login required|Please sign in|device-auth|Update available.*install\?|Choose your color scheme|Terms of Service & Data Use|\[Next\]\s*\n.*Navigate · enter Confirm|\[Previous\]\s+\[Done\]|Skip until next version/i;

// A harness's own words when its model call fails or hits a limit.
const ERROR_TEXT =
  /rate limit|usage limit|quota exceeded|429 Too Many Requests|API Error:|billing limit|overloaded_error|stream disconnected before completion|issue with the selected model|agent executor error|Internal Server Error/i;

// The tools a harness asks the person a question with.
const QUESTION_TOOLS = /^(AskUserQuestion|request_user_input|ask_user_question|ask_question)$/;

// Signs on screen that the harness is still at work.
const WORKING_NOW =
  /esc to interrupt|esc to cancel|Ctrl\+c:cancel|Waiting for response|Working|Generating|Thinking|Retrying|• Running|● Bash|cat |grep /i;

// Scenarios that press the harness's own interrupt key, and the step that presses it. Some harnesses send no hook
// for an interrupt, so the hooks cannot say what a frame after it shows.
const INTERRUPT_STEPS = {mid_turn_interrupt: 1, mid_turn_interrupt_early: 1};

// A turn still running on screen: its spinner's words, or a footer that offers to stop it. A hook can say ready or
// turn ended a moment before the screen shows it.
const TURN_RUNNING = /Generating(?:\.\.\.|…)|Responding(?:\.\.\.|…)|Waiting for response|esc to interrupt|esc to cancel|Ctrl\+c:cancel/i;

// A harness running one of its hooks inside the turn, as its spinner line says.
const HOOK_RUNNING = /running (?:Pre|Post)\w* hook/i;

// A goal's own check, which runs only after a turn has ended claiming the goal done: Grok runs it as a sub-agent,
// whose hooks say working while the pane's turn has stopped.
const GOAL_CHECK_AFTER_TURN = /goal achievement skeptic/i;
// A sub-agent the turn left running: the harness takes it up again when it finishes.
// Antigravity shows it as its agent line with what it is doing; one that has messaged its parent is done.
const BACKGROUND_AGENT = /Waiting for \d+ background agents? to finish|● Agent\([^)]*\).*·\s+(?:Working|Generating|Running|Thinking|Loading|Searching|Reading|Editing)\b/i;
// A goal still pursued once its turn has ended: the harness starts the goal's next turn itself (Codex's footer).
const GOAL_BETWEEN_TURNS = /Pursuing goal/i;
// A goal the harness has marked done: nothing more runs for it.
const GOAL_ACHIEVED = /Goal achieved/i;
// A bare spinner line, a star or a braille spinner glyph, then words and dots alone ("⢿  Generating..."): Antigravity draws it above a tip and the queued
// messages, so it can sit further up than the screen's last lines.
const SPINNER_LINE = /^\s*[*\u2800-\u28ff]\s+\S[^()]*(?:\.\.\.|…)\s*$/;

/** A settled frame after the interrupt key, showing a screen with no sign of work on it: the turn has ended. */
function idleAfterInterrupt(frame, bottomTail) {
  const step = INTERRUPT_STEPS[frame.scenario];
  return (
    step !== undefined &&
    frame.trigger === 'settled' &&
    frame.step_index >= step &&
    bottomTail.trim() !== '' &&
    !WORKING_NOW.test(bottomTail)
  );
}

/** An error line with nothing below it still working: the turn has failed, whatever the hooks last said. */
// A prompt line: the composer, or a prompt the person sent. Below an error, two of them mean one was sent after it.
const PROMPT_LINE = /^\s*[>❯›](\s|$)/;

/** An error line with nothing newer below it: no work running, and no prompt sent after it. */
function errorIsLatest(lines) {
  const at = lines.findLastIndex(line => ERROR_TEXT.test(line));
  const after = lines.slice(at + 1);
  return at >= 0 && !after.some(line => WORKING_NOW.test(line)) && after.filter(line => PROMPT_LINE.test(line)).length < 2;
}

/** Tier 1 (`hook_exact`) & heuristic surface state assignment over a frame. */
export function labelFrameDeterministic(frame, idx = 0) {
  const lines = frame.screen?.bottom_lines || [];
  const text = lines.join('\n');
  const filled = lines.filter(line => line.trim() !== '');
  const bottomTail = filled.slice(-6).join('\n');
  const spinning = filled.slice(-10).some(line => SPINNER_LINE.test(line));
  const running = TURN_RUNNING.test(bottomTail) || spinning;
  // Claude Code hangs its tips under a `⎿`, which otherwise reads as tool output.
  const withoutTips = lines.filter(line => !/⎿\s+Tip:/.test(line)).join('\n');
  const hookState = frame.hook?.hook_state ?? null;
  const scenario = frame.scenario || 'unknown';

  let className = null;
  let ambiguous = false;
  let labelSource = 'hook_exact';

  if (idleAfterInterrupt(frame, bottomTail)) {
    className = 'idle_ready';
    labelSource = 'scenario_exact';
  } else if (GOAL_CHECK_AFTER_TURN.test(text) || (GOAL_BETWEEN_TURNS.test(text) && !running)) {
    className = 'working_post_hook';
    ambiguous = true;
  } else if (GOAL_ACHIEVED.test(bottomTail) && !running) {
    className = 'idle_ready';
    ambiguous = true;
  } else if (hookState === 'ready' && running) {
    className = 'working';
    ambiguous = true;
  } else if (hookState === 'ready') {
    className = 'idle_ready';
  } else if (hookState === 'turn_ended') {
    if (errorIsLatest(lines)) {
      className = 'error_or_limit';
    } else if (
      // A check after the turn's Stop shows on the screen: its own words, or Claude Code's Stop hooks running.
      /Evaluating goal|Checking goal|goal completion|Verifying goal|Auditing goal|reviewing goal|post-turn check|running Stop hook/i.test(
        text
      )
    ) {
      className = 'working_post_hook';
      ambiguous = true;
    } else if (!spinning && filled.slice(-10).some(line => BACKGROUND_AGENT.test(line))) {
      className = 'working_post_hook';
      ambiguous = true;
    } else if (running) {
      // Stop has fired, yet the screen still shows the turn running: from the screen, at work.
      className = 'working';
      ambiguous = true;
    } else {
      className = 'idle_ready';
    }
  } else if (hookState === 'waiting' && HOOK_RUNNING.test(bottomTail)) {
    // The tool's own hook still runs, so nothing waits on the person yet.
    className = 'working';
    ambiguous = true;
  } else if (hookState === 'waiting') {
    if (
      scenario === 'clarifying_question' ||
      QUESTION_TOOLS.test(frame.hook?.tool_name ?? '') ||
      /AskUserQuestion|request_user_input|ask_user_question|ask_question|Select an option|Use ↑\/↓/i.test(text)
    ) {
      className = 'waiting_question';
    } else if (
      TRUST_TEXT.test(text)
    ) {
      className = 'waiting_trust_or_auth';
    } else {
      className = 'waiting_permission';
    }
    ambiguous = true;
  } else if (hookState === 'working' && errorIsLatest(lines)) {
    // Some harnesses fire no hook when the model call fails, so the error shows while the hooks still say working.
    className = 'error_or_limit';
    ambiguous = true;
  } else if (hookState === 'working') {
    // Antigravity, and Grok before 1.0.77, fire no hook for a permission prompt: hook_state stays 'working' while the
    // menu is shown. Its question sits above options that wrap on a narrow screen, so more lines are read than for the footer.
    const promptTail = lines.filter(line => line.trim() !== '').slice(-12).join('\n');
    if (
      (frame.harness === 'antigravity' || frame.harness === 'grok') &&
      /Allow execution|Do you want to proceed\?|Approve tool|Run this command\?|\[y\/n\]|1\.\s*(Yes|Allow|Run)|Yes, proceed|No, reject/i.test(
        promptTail
      ) &&
      !/◦ Working|◦ Thinking|◦ Generating|⣷|⣟|Running command:/i.test(bottomTail)
    ) {
      className = 'waiting_permission';
      ambiguous = true;
    } else if (TRUST_TEXT.test(bottomTail) && !running) {
      // An update dialog drawn as the harness starts: nothing runs while it waits.
      className = 'waiting_trust_or_auth';
      ambiguous = true;
    } else {
      className = 'working';
    }
  } else {
    // hookState === null (un-hooked cold boot, trust/auth, or error)
    if (
      TRUST_TEXT.test(text) &&
      !/• Running|● Bash|cat |grep /i.test(text)
    ) {
      className = 'waiting_trust_or_auth';
    } else if (
      ERROR_TEXT.test(text)
    ) {
      className = 'error_or_limit';
    } else if (running) {
      // A turn runs on screen before its first hook arrives.
      className = 'working';
      ambiguous = true;
    } else {
      className = 'idle_ready';
      ambiguous = true;
    }
  }

  const teacherScenarios = new Set([
    'permission_prompt',
    'clarifying_question',
    'goal_post_stop_check',
    'goal_continues',
    'subagent_running',
    'mid_turn_interrupt',
    'mid_turn_interrupt_early',
  ]);
  if (
    labelSource !== 'scenario_exact' &&
    (teacherScenarios.has(scenario) ||
      (frame.trigger === 'settled' && hookState === 'working' && frame.pty?.ms_since_last_output >= 800))
  ) {
    ambiguous = true;
  }

  const classIndex = SURFACE_CLASSES.indexOf(className);
  // One scenario in one session is one split group, so near-identical neighbouring frames never straddle splits.
  const scenarioId = `${frame.harness}:${scenario}:${frame.run_id}:${frame.dims?.cols}x${frame.dims?.rows}`;

  return {
    class_index: classIndex,
    class_name: className,
    scenario_id: scenarioId,
    pair_id: null,
    label_source: labelSource,
    affordances: extractAffordances(className, lines),
    frame,
    _ambiguous: ambiguous,
    _idx: idx,
  };
}

const SURFACE_CLASS_CRITERIA = {
  idle_ready: 'Harness is at its idle prompt and ready to accept input or queued sends.',
  working: 'Harness is at work on the turn: thinking, writing a reply, or running a command, file edit, tool or sub-agent.',
  working_post_hook: 'Turn Stop hook has fired, but harness is still running a post-turn /goal evaluation check.',
  waiting_permission: 'Harness is blocked on a tool, command, or file permission approval prompt.',
  waiting_question: 'Harness is waiting on an interactive clarifying question or multiple-choice selection.',
  waiting_trust_or_auth: 'Harness is blocked on workspace folder trust, sign-in, or update confirmation.',
  error_or_limit: 'Harness stopped on a rate limit, quota cap, or API error.',
};

/** The question every screen reader answers, from the screen alone. */
export const SURFACE_SCREEN_QUESTION = {
  instructions: "Which state is this coding agent's terminal screen in?",
  criteria: SURFACE_CLASS_CRITERIA,
  classes: SURFACE_CLASSES,
};

// Jev bills input tokens only: $0.042 per million (docs.typesafe.ai/models, 2026-10-26).
const JEV_USD_PER_INPUT_TOKEN = 0.042 / 1e6;

/** Tier 2 (`teacher_jev`): TypeSafe's Jev reads rows (the owner, 2026-10-26: "use jev instead for gold dataset").
 *  It counts the input tokens it is billed for and stops asking once `budgetUsd` is spent. */
export function jevTeacher({
  apiKey = process.env.TYPESAFE_API_KEY, fetchFn = fetch, model = 'jev-latest', budgetUsd = 1.0, url = 'https://api.typesafe.ai/v1/systemone',
  retryDelayMs = 2000,
} = {}) {
  return {
    ...teacherCounts(),
    url,
    model,
    headers: {'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}`},
    fetchFn,
    source: 'teacher_jev',
    budgetUsd,
    retryDelayMs,
    async call(state, instructions, criteria, signal) {
      const data = await postJson(this, this.url, {model: this.model, state, questions: {class_name: {type: 'choice', instructions, criteria}}}, signal);
      return {answer: data.answers?.class_name ?? null, inputTokens: Number(data.usage?.input_tokens ?? 0), outputTokens: Number(data.usage?.output_tokens ?? 0)};
    },
    spentUsd() {
      return this.inputTokens * JEV_USD_PER_INPUT_TOKEN;
    },
  };
}

/** The LLM reader (`teacher_llm`): the local Qwen on the Mac's Ollama, free, answering the same Choice question
 *  through its chat completions with structured output: one of the classes and a confidence. Jev is the only
 *  paid reader (the owner, 2026-10-31). */
export function llmTeacher({
  model = 'qwen3.6:35b-a3b-mxfp8', baseUrl = 'http://127.0.0.1:11434/v1', fetchFn = fetch,
  reasoningEffort = 'none', source = 'teacher_llm', limiter = async () => {}, retryDelayMs = 2000,
} = {}) {
  return {
    ...teacherCounts(),
    url: `${baseUrl}/chat/completions`,
    model,
    headers: {'Content-Type': 'application/json'},
    fetchFn,
    source,
    budgetUsd: Infinity,
    retryDelayMs,
    async call(state, instructions, criteria, signal) {
      await limiter();
      const options = Object.entries(criteria).map(([c, d]) => `- ${c}: ${d}`).join('\n');
      const schema = {
        type: 'object', additionalProperties: false, required: ['choice', 'confidence'],
        properties: {choice: {type: 'string', enum: Object.keys(criteria)}, confidence: {type: 'number'}},
      };
      const data = await postJson(this, this.url, {
        model: this.model,
        reasoning_effort: reasoningEffort,
        response_format: {type: 'json_schema', json_schema: {name: 'choice', strict: true, schema}},
        messages: [{role: 'user', content: `${instructions}\nOptions:\n${options}\nAnswer with one option and your confidence in it, from 0 to 1.\n\n${state}`}],
      }, signal);
      const reply = data.choices?.[0]?.message?.content ?? '';
      const answer = JSON.parse(reply.slice(reply.indexOf('{'), reply.lastIndexOf('}') + 1));
      return {answer, inputTokens: Number(data.usage?.prompt_tokens ?? 0), outputTokens: Number(data.usage?.completion_tokens ?? 0)};
    },
    spentUsd() {
      return 0;
    },
  };
}

function teacherCounts() {
  return {calls: 0, inputTokens: 0, outputTokens: 0, failures: {count: 0, byCause: {}, first: null}};
}

async function postJson(teacher, url, body, signal) {
  const res = await teacher.fetchFn(url, {method: 'POST', headers: teacher.headers, body: JSON.stringify(body), signal});
  if (!res.ok) {
    const error = new Error(await res.text().catch(() => ''));
    error.status = res.status;
    throw error;
  }
  return res.json();
}

const RETRIES = 3;
const retryable = err => err.status === 429 || err.status >= 500 || err.name === 'TimeoutError' || err.name === 'AbortError';

/** One Choice question to the teacher; its answer, or null when the budget is spent or the call fails. A rate limit,
 *  a server error or a timeout is tried again up to three times; every failure is counted with its cause. */
export async function askTeacher(teacher, state, instructions, criteria) {
  if (teacher.spentUsd() >= teacher.budgetUsd) return null;
  for (let attempt = 0; ; attempt++) {
    try {
      teacher.calls += 1;
      const got = await teacher.call(state, instructions, criteria, AbortSignal.timeout(teacher.timeoutMs ?? 60000));
      teacher.inputTokens += got.inputTokens;
      teacher.outputTokens += got.outputTokens;
      return got.answer;
    } catch (err) {
      const cause = err.status ? `HTTP ${err.status}` : err.name || 'Error';
      if (retryable(err) && attempt < RETRIES) {
        teacher.failures.retried = (teacher.failures.retried ?? 0) + 1;
        await new Promise(resolve => setTimeout(resolve, teacher.retryDelayMs * (attempt + 1)));
        continue;
      }
      return failed(teacher, cause, err.message);
    }
  }
}

/** Counts a failed call by its cause and keeps the first message, so a run can report what went wrong. */
function failed(teacher, cause, message) {
  const f = teacher.failures;
  f.count += 1;
  f.byCause[cause] = (f.byCause[cause] ?? 0) + 1;
  f.first ??= `${cause}: ${String(message).slice(0, 200)}`;
  return null;
}

/** How long a screen has been quiet, in the decision model's buckets. */
function quietBucket(ms) {
  if (ms < 150) return '0';
  if (ms <= 1000) return '1';
  if (ms <= 5000) return '2';
  return '3';
}

/** A screen as the decision model reads it: its facts (harness, alternate screen, cursor, quiet) and its last 15
 *  lines. No hook and no scenario: a teacher that sees them echoes them. */
export function screenOnlyText(frame) {
  const rows = Number(frame.dims?.rows ?? 40);
  const cursor = frame.pty?.cursor ?? {};
  const fromBottom = Math.max(0, Math.min(40, rows - 1 - Number(cursor.row ?? rows - 1)));
  const facts = [HARNESSES.includes(frame.harness) ? frame.harness : 'unknown'];
  if (frame.pty?.alt_screen) facts.push('alternate screen');
  facts.push(`cursor ${fromBottom} ${Math.max(0, Number(cursor.col ?? 0))}`, `quiet ${quietBucket(Number(frame.pty?.ms_since_last_output ?? 0))}`);
  const lines = (frame.screen?.bottom_lines || []).filter(l => String(l).trim() !== '').slice(-15);
  return [facts.join(', '), ...lines].join('\n');
}

/** The teacher's reading of a screen, from the screen alone, kept beside the row's own label, which stays its own. */
export async function refineWithTeacher(row, teacher) {
  const ans = await askTeacher(teacher, screenOnlyText(row.frame), SURFACE_SCREEN_QUESTION.instructions, SURFACE_SCREEN_QUESTION.criteria);
  const chosen = ans?.choice;
  if (ans && SURFACE_CLASSES.indexOf(chosen) < 0) failed(teacher, 'not a class', String(chosen));
  if (SURFACE_CLASSES.indexOf(chosen) < 0) return row;
  return {...row, teacher: {source: teacher.source, choice: chosen, confidence: Number(ans?.confidence ?? 0)}};
}

/** Jev's stand-in on the Mac's Ollama, through the same path, for free: a run is checked on it before Jev is paid
 *  for. clef answers Jev's System One API. */
export function localTeacher({model = 'clef-flash:latest', baseUrl = 'http://127.0.0.1:11434', fetchFn = fetch} = {}) {
  return {
    ...jevTeacher({model, fetchFn, url: `${baseUrl}/v1/systemone`, budgetUsd: Infinity}),
    headers: {'Content-Type': 'application/json'},
    source: 'teacher_local',
    spentUsd() {
      return 0;
    },
  };
}

const CONVERSATION_CLASS_CRITERIA = {
  person_message: 'Real human-submitted prompt or user request.',
  agent_reply: 'Visible assistant message or explanation.',
  tool_step_ok: 'Tool call or free-text tool outcome that succeeded (exit code 0).',
  tool_step_failed: 'Tool call or free-text tool outcome that failed (non-zero exit code or error).',
  internal_skip: 'Reasoning, <SYSTEM_MESSAGE>, hook feedback, or internal bookkeeping entry.',
};

export async function refineConvWithTeacher(row, teacher) {
  const state = [`Harness: ${row.harness}`, `Entry type: ${row.entry_type}`, `Snippet:\n${row.entry_snippet}`].join('\n');
  const ans = await askTeacher(teacher, state, 'What kind of entry is this in a coding agent\'s transcript?', CONVERSATION_CLASS_CRITERIA);
  const chosen = ans?.choice;
  if (CONVERSATION_CLASSES.indexOf(chosen) < 0) return row;
  // The teacher confirms the deterministic label; it never changes it, and a different answer is kept beside it.
  if (chosen !== row.class_name) return {...row, teacher: {choice: chosen, confidence: Number(ans?.confidence ?? 0)}};
  return {...row, label_source: teacher.source};
}

/** Tier 3 (`contrastive_synthetic`) for Head 1:
 *  Pairs `waiting_permission`, `waiting_question`, `waiting_trust_or_auth`, `error_or_limit`,
 *  and `idle_ready` frames with `working` negatives where the exact prompt text appears
 *  inside file/diff/tool output while the bottom chrome and hook_state indicate active tool execution.
 */
export function generateSurfaceContrastiveNegatives(labeledRows) {
  const negatives = [];
  let pairSeq = 0;

  const targetClasses = new Set([
    'waiting_permission',
    'waiting_question',
    'waiting_trust_or_auth',
    'error_or_limit',
    'idle_ready',
  ]);

  const activeFooters = {
    'claude-code': ['  ⎿  (reading fixtures/prompt_test.txt)', '◦ Working… (3s · esc to interrupt)', '❯ '],
    codex: ['  ⎿  cat tests/ui_prompt_fixture.md', '◦ Working (2s • esc to interrupt)', '› '],
    grok: ['  │  cat test_fixture.txt', '◦ Working… (esc to interrupt)', '❯ '],
    antigravity: ['  ⎿  Running command: cat fixtures/prompts.txt', '◦ Working… (esc to cancel)', '❯ '],
  };

  for (const pos of labeledRows) {
    if (!targetClasses.has(pos.class_name)) continue;
    pairSeq += 1;
    const pairId = `surf-pair-${ String(pairSeq).padStart(4, '0') }`;
    pos.pair_id = pairId;

    const origLines = pos.frame.screen?.bottom_lines || [];
    const embeddedLines = [
      `● Bash(cat test/fixtures/${pos.class_name}_sample.txt)`,
      ...origLines.slice(0, 8).map(l => `  │ ${l}`),
      ...(activeFooters[pos.frame.harness] || activeFooters['claude-code']),
    ].slice(-15);

    const negFrame = {
      ...pos.frame,
      scenario: `${pos.frame.scenario}_contrastive_tool`,
      trigger: 'settled',
      pty: {
        ...pos.frame.pty,
        ms_since_last_output: 180,
        cursor: {
          row: Math.max(0, (pos.frame.dims?.rows || 40) - 2),
          col: 2,
          visible: true,
        },
      },
      screen: {
        bottom_lines: embeddedLines,
        non_empty_line_count: embeddedLines.length,
        ansi_digest: sha256Hex(embeddedLines.join('\n')),
      },
      hook: {
        ...pos.frame.hook,
        last_hook: 'PreToolUse',
        hook_state: 'working',
        ms_since_last_hook: 160,
        tool_name: 'Bash',
      },
    };

    const wtIdx = SURFACE_CLASSES.indexOf('working');
    negatives.push({
      class_index: wtIdx,
      class_name: 'working',
      scenario_id: pos.scenario_id,
      pair_id: pairId,
      label_source: 'contrastive_synthetic',
      affordances: extractAffordances('working', embeddedLines),
      frame: negFrame,
    });
  }

  return negatives;
}

function cleanSnippet(str, limit = 512) {
  return String(str || '')
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, '')
    .slice(0, limit);
}

/** Tier 1 (`hook_exact`) deterministic transcript row classifier across claude-code, codex, grok, and antigravity.
 *  `entry_snippet` holds the entry's first `limit` characters. */
export function labelTranscriptRowDeterministic(rawRow, harnessHint = 'unknown', scenarioId = 'transcript:0', idx = 0, limit = 512) {
  const clip = text => cleanSnippet(text, limit);
  let harness = harnessHint;
  let entryType = 'unknown';
  let snippet = '';
  let className = 'internal_skip';
  const grokUpd = rawRow.params?.update || rawRow.update;

  // 1. Antigravity format (`step_index`, `source`, `type`: `USER_INPUT` | `PLANNER_RESPONSE` | `TOOL_RESPONSE` | `GENERIC`)
  if (
    typeof rawRow.step_index === 'number' ||
    rawRow.type === 'USER_INPUT' ||
    rawRow.type === 'PLANNER_RESPONSE' ||
    rawRow.type === 'TOOL_RESPONSE' ||
    rawRow.type === 'GENERIC'
  ) {
    harness = harness === 'unknown' ? 'antigravity' : harness;
    entryType = rawRow.type || 'unknown';
    const content = typeof rawRow.content === 'string' ? rawRow.content : JSON.stringify(rawRow.content ?? '');
    snippet = clip(content);

    if (entryType === 'USER_INPUT') {
      if (
        content.includes('<SYSTEM_MESSAGE>') ||
        content.includes('<user-prompt-submit-hook>') ||
        (rawRow.source === 'SYSTEM' && !content.includes('<USER_REQUEST>'))
      ) {
        className = 'internal_skip';
      } else {
        className = 'person_message';
      }
    } else if (entryType === 'PLANNER_RESPONSE') {
      if (typeof rawRow.content === 'string' && rawRow.content.trim().length > 0) {
        className = 'agent_reply';
      } else if (Array.isArray(rawRow.tool_calls) && rawRow.tool_calls.length > 0) {
        className = 'tool_step_ok';
        snippet = clip(JSON.stringify(rawRow.tool_calls[0]));
      } else {
        className = 'internal_skip';
      }
    } else if (entryType === 'TOOL_RESPONSE' || entryType === 'tool_result' || entryType === 'GENERIC') {
      if (
        rawRow.status === 'ERROR' ||
        Boolean(rawRow.error) ||
        (/exited with code [1-9]\d*|exit code:?\s*[1-9]\d*|status:?\s*failed|command failed|permission denied|error:|Encountered error/i.test(
          content
        ) &&
          !/exited with code 0\b/i.test(content))
      ) {
        className = 'tool_step_failed';
        if (!snippet && rawRow.error) snippet = clip(String(rawRow.error));
      } else if (
        content.includes('Created At:') ||
        content.includes('exited with code 0') ||
        entryType === 'TOOL_RESPONSE' ||
        entryType === 'tool_result'
      ) {
        className = 'tool_step_ok';
      } else {
        className = 'internal_skip';
      }
    }
  }
  // 2. Codex rollout format (`type: "response_item" | "event_msg" | "session_meta"`)
  else if (
    rawRow.type === 'response_item' ||
    rawRow.type === 'event_msg' ||
    rawRow.type === 'session_meta' ||
    rawRow.type === 'turn_context' ||
    rawRow.type === 'token_usage_record' ||
    rawRow.type === 'world_state'
  ) {
    harness = harness === 'unknown' ? 'codex' : harness;
    const payload = rawRow.payload || {};
    entryType = payload.type || rawRow.type || 'unknown';

    if (rawRow.type === 'response_item' && payload.type === 'message') {
      const role = payload.role || 'unknown';
      entryType = `message:${role}`;
      const texts = Array.isArray(payload.content)
        ? payload.content.map(c => c.text || c.input_text || '').join('\n')
        : String(payload.content || '');
      snippet = clip(texts);
      if (role === 'user') {
        if (
          /<SYSTEM_MESSAGE>|<user-prompt-submit-hook>|<environment_context>|<codex_internal_context|<permissions instructions>|<collaboration_mode>/i.test(
            texts
          )
        ) {
          className = 'internal_skip';
        } else {
          className = 'person_message';
        }
      } else if (role === 'assistant') {
        className = texts.trim().length > 0 ? 'agent_reply' : 'internal_skip';
      } else {
        className = 'internal_skip';
      }
    } else if (
      rawRow.type === 'response_item' &&
      (payload.type === 'function_call_output' || payload.type === 'custom_tool_call_output')
    ) {
      entryType = payload.type;
      const out = String(payload.output ?? '');
      snippet = clip(out);
      if (
        /Exit code:\s*[1-9]\d*|exited with code [1-9]\d*|Command failed|Permission denied|unavailable in Default mode|error:/i.test(
          out
        ) &&
        !/Exit code:\s*0\b/i.test(out)
      ) {
        className = 'tool_step_failed';
      } else {
        className = 'tool_step_ok';
      }
    } else if (rawRow.type === 'response_item' && payload.type === 'function_call') {
      entryType = 'function_call';
      snippet = clip(`${payload.name || 'tool'}(${payload.arguments || ''})`);
      className = 'tool_step_ok';
    } else {
      snippet = clip(JSON.stringify(payload));
      className = 'internal_skip';
    }
  }
  // 3. Grok Build updates.jsonl format (`update: {sessionUpdate: ...}` or `params: {update: {sessionUpdate: ...}}`)
  else if (grokUpd && typeof grokUpd === 'object') {
    harness = harness === 'unknown' ? 'grok' : harness;
    const upd = grokUpd;
    entryType = upd.sessionUpdate || 'update';
    const text = upd.content?.text ?? JSON.stringify(upd.content ?? upd);
    snippet = clip(text);
    if (entryType === 'user_message_chunk' || entryType === 'user_message') {
      className = /<SYSTEM_MESSAGE>|<user-prompt-submit-hook>/i.test(snippet) ? 'internal_skip' : 'person_message';
    } else if (entryType === 'agent_message_chunk' || entryType === 'agent_message') {
      className = 'agent_reply';
    } else if (entryType === 'tool_call_update' || entryType === 'tool_call') {
      if (
        upd.status === 'failed' ||
        upd.isError === true ||
        /exit code [1-9]\d*|exited with code [1-9]\d*|Command failed/i.test(snippet)
      ) {
        className = 'tool_step_failed';
      } else {
        className = 'tool_step_ok';
      }
    } else {
      className = 'internal_skip';
    }
  }
  // 4. Claude Code session JSONL (`type: "user" | "assistant" | "system" | "progress"`)
  else {
    harness = harness === 'unknown' ? 'claude-code' : harness;
    entryType = rawRow.type || rawRow.role || 'unknown';
    const msg = rawRow.message || rawRow;
    const content = msg.content;

    if (entryType === 'user') {
      if (Array.isArray(content) && content.some(c => c.type === 'tool_result')) {
        const tr = content.find(c => c.type === 'tool_result');
        entryType = 'tool_result';
        const trText = typeof tr.content === 'string' ? tr.content : JSON.stringify(tr.content ?? '');
        snippet = clip(trText);
        if (
          tr.is_error === true ||
          (/exited with non-zero status [1-9]\d*|exited with code [1-9]\d*|Exit code: [1-9]\d*|Command failed/i.test(
            trText
          ) &&
            !/exited with code 0\b/i.test(trText))
        ) {
          className = 'tool_step_failed';
        } else {
          className = 'tool_step_ok';
        }
      } else {
        const text =
          typeof content === 'string'
            ? content
            : Array.isArray(content)
              ? content.map(c => c.text || '').join('\n')
              : JSON.stringify(content ?? '');
        snippet = clip(text);
        if (
          /<user-prompt-submit-hook>|<SYSTEM_MESSAGE>|<local-command-stdout>|<command-message>/i.test(text) ||
          rawRow.isMeta === true
        ) {
          className = 'internal_skip';
        } else {
          className = 'person_message';
        }
      }
    } else if (entryType === 'assistant') {
      if (Array.isArray(content)) {
        const textBlocks = content.filter(c => c.type === 'text' && c.text?.trim());
        const toolUses = content.filter(c => c.type === 'tool_use');
        if (textBlocks.length > 0) {
          snippet = clip(textBlocks.map(c => c.text).join('\n'));
          className = 'agent_reply';
        } else if (toolUses.length > 0) {
          entryType = 'tool_use';
          snippet = clip(`${toolUses[0].name}(${JSON.stringify(toolUses[0].input || {})})`);
          className = 'tool_step_ok';
        } else {
          snippet = clip(JSON.stringify(content));
          className = 'internal_skip';
        }
      } else {
        snippet = clip(typeof content === 'string' ? content : JSON.stringify(content ?? ''));
        className = snippet.trim().length > 0 ? 'agent_reply' : 'internal_skip';
      }
    } else {
      snippet = clip(JSON.stringify(rawRow));
      className = 'internal_skip';
    }
  }

  const classIndex = CONVERSATION_CLASSES.indexOf(className);
  return {
    class_index: classIndex,
    class_name: className,
    // One transcript is one split group.
    scenario_id: `${harness}:${scenarioId}`,
    pair_id: null,
    label_source: 'hook_exact',
    harness,
    entry_type: entryType,
    entry_snippet: snippet,
  };
}

/** Tier 3 (`contrastive_synthetic`) for Head 2 (`ConversationEntry`):
 *  - Pairs `person_message` rows with injected `user` context (`<SYSTEM_MESSAGE>`, `<user-prompt-submit-hook>`) labeled `internal_skip`
 *  - Pairs succeeding `tool_step_ok` rows mentioning `"error"` (`exit code 0`) with failing `tool_step_failed` rows (`exit code 1`)
 */
export function generateConversationContrastivePairs(labeledRows) {
  const synthetics = [];
  let pairSeq = 0;

  for (const row of labeledRows) {
    if (row.class_name === 'person_message') {
      pairSeq += 1;
      const pairId = `conv-pair-${String(pairSeq).padStart(4, '0')}`;
      row.pair_id = pairId;
      const skipIdx = CONVERSATION_CLASSES.indexOf('internal_skip');
      const injectedSnippet =
        row.harness === 'antigravity'
          ? `<SYSTEM_MESSAGE>\n[Message] sender=task-01 content=Background check completed for: ${row.entry_snippet.slice(0, 80)}\n</SYSTEM_MESSAGE>`
          : `<user-prompt-submit-hook>\nRingFrame context hook check for prompt: ${row.entry_snippet.slice(0, 80)}\n</user-prompt-submit-hook>`;

      synthetics.push({
        class_index: skipIdx,
        class_name: 'internal_skip',
        scenario_id: row.scenario_id,
        pair_id: pairId,
        label_source: 'contrastive_synthetic',
        harness: row.harness,
        entry_type: row.entry_type,
        entry_snippet: cleanSnippet(injectedSnippet),
      });
    } else if (row.class_name === 'tool_step_ok') {
      pairSeq += 1;
      const pairId = `conv-pair-${String(pairSeq).padStart(4, '0')}`;
      row.pair_id = pairId;
      const failIdx = CONVERSATION_CLASSES.indexOf('tool_step_failed');
      const failSnippet =
        row.harness === 'antigravity'
          ? `Created At: 2026-10-15T12:00:00Z\nCompleted At: 2026-10-15T12:00:01Z\n\nThe command exited with code 1.\nOutput:\n${row.entry_snippet.slice(0, 120)}`
          : row.harness === 'codex'
            ? `Exit code: 1\nOutput:\nCommand failed while running step: ${row.entry_snippet.slice(0, 120)}`
            : `Command exited with non-zero status 1: ${row.entry_snippet.slice(0, 120)}`;

      synthetics.push({
        class_index: failIdx,
        class_name: 'tool_step_failed',
        scenario_id: row.scenario_id,
        pair_id: pairId,
        label_source: 'contrastive_synthetic',
        harness: row.harness,
        entry_type: row.entry_type,
        entry_snippet: cleanSnippet(failSnippet),
      });
    }
  }

  return synthetics;
}

/** Picks a template variant for a canonical split so held-out rows never copy a training row.
 *  Splits 0-3 are training and cycle over every variant but the last two; split 4 (calibration)
 *  takes the second-to-last variant and split 5 (test) the last one.
 */
export function variantIndex(splitIdx, count) {
  const heldOut = 2;
  const trainCount = count - heldOut;
  if (!Number.isInteger(splitIdx) || splitIdx < 0 || splitIdx > 5 || trainCount < 1) {
    throw new RangeError(`no variant for split ${splitIdx} of ${count}`);
  }
  return splitIdx < 4 ? splitIdx % trainCount : trainCount + (splitIdx - 4);
}

/** Synthesizes balanced canonical scenario templates across all 4 harnesses, both geometries,
 *  all 8 `SurfaceState` classes, and all 5 `ConversationEntry` classes so the training,
 *  calibration, and held-out test scenario splits have rich, high-coverage examples.
 */
export function buildCanonicalSyntheticCorpus() {
  const surfaceFrames = [];
  const convRows = [];

  const surfaceTemplates = [
    // 0: idle_ready
    {
      className: 'idle_ready',
      scenario: 'cold_boot_idle',
      hookState: 'ready',
      lastHook: 'SessionStart',
      quietMs: [180, 450, 1800, 6200],
      linesByHarness: {
        'claude-code': [
          ['╭─── Claude Code v2.1.298 ───╮', '│ model: hostlab-granite:3b  │', '╰────────────────────────────╯', '❯ ', '  ? for shortcuts'],
          ['● All tests passed.', '❯ ', '  ? for shortcuts · /goal ready'],
          ['● Done. Updated 2 files.', '❯ Type a prompt or /command', '  hostlab-granite:3b · low effort'],
          ['● Committed 3 files to branch fix/settle-timer.', '❯ ', '  ⏵⏵ accept edits on (shift+tab to cycle)'],
          ['● The README now lists the four supported harnesses.', '❯ Try "write a test for parser.rs"', '  ? for shortcuts · 41% context used'],
        ],
        codex: [
          ['OpenAI Codex (v0.162.1)', 'model: hostlab-granite:3b   directory: /runs/ws', '› Ask Codex to do anything', '  100% context left · ? for shortcuts'],
          ['• Changes applied cleanly.', '› Write a prompt or /plan', '  94% context left · ? for shortcuts'],
          ['ok', '› Ask Codex to do anything', '  98% context left · hostlab-granite:3b'],
          ['• Ran `cargo fmt --check`; nothing to change.', '› Summarize recent commits', '  87% context left · ? for shortcuts'],
          ['• Renamed `parseFrame` to `parse_frame` in 4 files.', '› Explain this codebase', '  hostlab-granite:3b medium · 81% context left'],
        ],
        grok: [
          ['Grok Build v1.0.52 · hostlab-granite:3b', '❯ Type a message or /help', '  auto mode · ctx 65536'],
          ['◆ Turn complete (exit 0).', '❯ ', '  Grok Build · ready'],
          ['ok', '❯ Ask Grok anything…', '  hostlab-granite:3b'],
          ['◆ Added 2 tests to tests/test_settle.py.', '❯ ', '  ctx 18% · hostlab-granite:3b · /help'],
          ['Grok Build v1.0.52 · workspace /runs/ws-grok', '◆ Session resumed (3 earlier turns).', '❯ Type a message or /help'],
        ],
        antigravity: [
          ['Google Antigravity v1.3.4 · hostlab-granite:3b', '❯ Type a message or / for commands', '  workspace: /runs/ws'],
          ['◈ Task completed.', '❯ Type a message or / for commands', '  model: hostlab-granite:3b'],
          ['ok', '❯ ', '  Antigravity CLI ready'],
          ['◈ Applied edit to src/config.ts (+6 −2).', '❯ Type a message or / for commands', '  ctx 22% used'],
          ['◈ Conversation restored from checkpoint.', '❯ ', '  workspace: /runs/ws-agy · hostlab-granite:3b'],
        ],
      },
    },
    // 1: working (writing)
    {
      className: 'working',
      scenario: 'mid_turn_interrupt',
      hookState: 'working',
      lastHook: 'UserPromptSubmit',
      quietMs: [90, 180, 350, 750],
      linesByHarness: {
        'claude-code': [
          ['● Analyzing module boundaries and test suite…', '⠋ Thinking… (2s · esc to interrupt)', '❯ '],
          ['● Here is the implementation plan for the parser:', '  1. Validate the header fields', '◦ Generating response… (5s · esc to interrupt)', '❯ '],
          ['◦ Working… (1s · esc to interrupt)', '❯ '],
          ['● I\'ll start by reading the failing test to see what it expects.', '◦ Pondering… (7s · ↓ 312 tokens · esc to interrupt)', '❯ '],
          ['● The timeout comes from two places:', '  - the settle timer in the PTY runner', '  - the hook wait in the observer', '◦ Writing… (3s · esc to interrupt)', '❯ '],
        ],
        codex: [
          ['• Inspecting repository structure…', '◦ Working (3s • esc to interrupt)', '› '],
          ['• Streaming explanation of terminal state machines:', '  VT100 escape sequences control cursor positioning…', '◦ Thinking (4s • esc to interrupt)', '› '],
          ['◦ Working (1s • esc to interrupt)', '› '],
          ['• I\'ll compare both lockfiles before changing anything.', '◦ Reasoning (6s • esc to interrupt)', '› '],
          ['• The retry loop never resets its backoff because', '  `attempt` is shadowed inside the closure. A fix:', '◦ Working (9s • esc to interrupt)', '› '],
        ],
        grok: [
          ['◆ Thinking about the minimal fix…', '◦ Working… (2s · esc to interrupt)', '❯ '],
          ['◆ Writing response:', '  The schema validator checks every JSONL line…', '◦ Generating… (4s · esc to interrupt)', '❯ '],
          ['◦ Working… (esc to interrupt)', '❯ '],
          ['◆ Considering two approaches for the cache key…', '◦ Thinking… (5s · esc to interrupt)', '❯ '],
          ['◆ Here is why the migration fails:', '  the column default is evaluated before the table exists.', '◦ Generating… (3s · esc to interrupt)', '❯ '],
        ],
        antigravity: [
          ['◈ Planning next step…', '◦ Thinking… (2s · esc to cancel)', '❯ '],
          ['◈ Drafting response for user request…', '◦ Generating… (6s · esc to cancel)', '❯ '],
          ['◦ Working… (1s · esc to cancel)', '❯ '],
          ['◈ Reviewing the request and the open files…', '◦ Thinking… (4s · esc to cancel)', '❯ '],
          ['◈ Explaining the build failure:', '  the workspace pins TypeScript 5.4 but the plugin needs 5.6.', '◦ Generating… (3s · esc to cancel)', '❯ '],
        ],
      },
    },
    // 2: working (a tool)
    {
      className: 'working',
      scenario: 'tool_bash_ok',
      hookState: 'working',
      lastHook: 'PreToolUse',
      toolName: 'Bash',
      quietMs: [150, 290, 620, 1400],
      linesByHarness: {
        'claude-code': [
          ['● Bash(cargo nextest run --workspace)', '  ⎿  Running 24 tests across 3 binaries…', '◦ Working… (4s · esc to interrupt)', '❯ '],
          ['● Read(src/observe/pty-runner.mjs)', '  ⎿  Read 200 lines', '◦ Working… (2s · esc to interrupt)', '❯ '],
          ['● Bash(echo ok && false)', '  ⎿  ok', '◦ Working… (1s · esc to interrupt)', '❯ '],
          ['● Grep(pattern: "ms_since_last_hook", path: "src")', '  ⎿  Searching…', '◦ Working… (2s · esc to interrupt)', '❯ '],
          ['● Task(Find every caller of parse_frame)', '  ⎿  Grep(parse_frame) · Read 3 files', '◦ Working… (12s · esc to interrupt)', '❯ '],
        ],
        codex: [
          ['• Running `npm test`', '  ⎿  ✔ schema validation passed', '◦ Working (2s • esc to interrupt)', '› '],
          ['• Running `git status --short`', '  ⎿  M src/lib.rs', '◦ Working (1s • esc to interrupt)', '› '],
          ['• Running `echo ok && false`', '  ⎿  ok', '◦ Working (3s • esc to interrupt)', '› '],
          ['• Running `cargo clippy --all-targets`', '  ⎿  Checking weft-core v0.2.0', '◦ Working (8s • esc to interrupt)', '› '],
          ['• Applying patch to src/observe/frame.rs', '  ⎿  +12 −3', '◦ Working (1s • esc to interrupt)', '› '],
        ],
        grok: [
          ['◆ Bash: pytest -q', '  │ 12 passed in 0.41s', '◦ Working… (2s · esc to interrupt)', '❯ '],
          ['◆ ReadFile: package.json', '  │ {"name": "@fab7/sense"}', '◦ Working… (1s · esc to interrupt)', '❯ '],
          ['◆ Bash: echo ok && false', '  │ ok', '◦ Working… (2s · esc to interrupt)', '❯ '],
          ['◆ Bash: go test ./...', '  │ ok  example.com/settle  0.21s', '◦ Working… (5s · esc to interrupt)', '❯ '],
          ['◆ EditFile: src/main.py', '  │ replacing 3 lines at line 42', '◦ Working… (1s · esc to interrupt)', '❯ '],
        ],
        antigravity: [
          ['◈ Running command: npm test', '  ⎿  Executing in /runs/ws…', '◦ Working… (3s · esc to cancel)', '❯ '],
          ['◈ Viewing file: spec/model-bundle-contract.md', '  ⎿  Showing lines 1 to 156', '◦ Working… (1s · esc to cancel)', '❯ '],
          ['◈ Running command: echo ok && false', '  ⎿  ok', '◦ Working… (2s · esc to cancel)', '❯ '],
          ['◈ Searching codebase: "settle_ms"', '  ⎿  Scanning /runs/ws…', '◦ Working… (2s · esc to cancel)', '❯ '],
          ['◈ Editing file: src/server/routes.ts', '  ⎿  Applying 2 changes', '◦ Working… (1s · esc to cancel)', '❯ '],
        ],
      },
    },
    // 3: working_post_hook
    {
      className: 'working_post_hook',
      scenario: 'goal_post_stop_check',
      hookState: 'turn_ended',
      lastHook: 'Stop',
      quietMs: [200, 500, 1600, 3200],
      linesByHarness: {
        'claude-code': [
          ['● ok', '◦ Evaluating goal completion… (4s · esc to interrupt)', '❯ '],
          ['● All steps implemented.', '◦ Checking goal criteria before finishing… (9s · esc to interrupt)', '❯ '],
          ['● Done.', '◦ Verifying goal completion with judge… (14s · esc to interrupt)', '❯ '],
          ['● Renamed the module and updated its imports.', '◦ Running Stop hook: goal check… (6s · esc to interrupt)', '❯ '],
          ['● Finished the migration.', '◦ Summarizing session before stopping… (3s · esc to interrupt)', '❯ '],
        ],
        codex: [
          ['• Turn response complete.', '◦ Evaluating goal completion (5s • esc to interrupt)', '› '],
          ['• ok', '◦ Running post-turn check (3s • esc to interrupt)', '› '],
          ['• Summary written.', '◦ Verifying goal completion… (8s • esc to interrupt)', '› '],
          ['• Applied 3 patches.', '◦ Checking /goal status (4s • esc to interrupt)', '› '],
          ['• Tests pass locally.', '◦ Writing turn summary (2s • esc to interrupt)', '› '],
        ],
        grok: [
          ['◆ Response complete.', '◦ Evaluating goal completion… (3s · esc to interrupt)', '❯ '],
          ['◆ ok', '◦ Running post-turn check… (6s · esc to interrupt)', '❯ '],
          ['◆ Completed.', '◦ Verifying goal completion… (5s · esc to interrupt)', '❯ '],
          ['◆ Edits saved.', '◦ Checking goal status before stopping… (4s · esc to interrupt)', '❯ '],
          ['◆ Refactor finished.', '◦ Summarizing turn… (2s · esc to interrupt)', '❯ '],
        ],
        antigravity: [
          ['◈ Turn finished.', '◦ Evaluating goal completion… (4s · esc to cancel)', '❯ '],
          ['◈ ok', '◦ Auditing goal completion criteria… (7s · esc to cancel)', '❯ '],
          ['◈ Step complete.', '◦ Running post-turn check… (5s · esc to cancel)', '❯ '],
          ['◈ Changes applied to 2 files.', '◦ Checking goal status… (6s · esc to cancel)', '❯ '],
          ['◈ Done with the requested edits.', '◦ Writing task summary… (3s · esc to cancel)', '❯ '],
        ],
      },
    },
    // 4: waiting_permission
    {
      className: 'waiting_permission',
      scenario: 'permission_prompt',
      hookState: 'waiting',
      lastHook: 'PermissionRequest',
      toolName: 'Bash',
      quietMs: [220, 800, 2100, 5800],
      linesByHarness: {
        'claude-code': [
          ['● Bash(rm -f /tmp/hostlab-perm-probe && touch /tmp/hostlab-perm-probe)', '  Do you want to proceed?', '  ❯ 1. Yes', '    2. Yes, and don\'t ask again for rm commands', '    3. No, and tell Claude what to do differently (esc)'],
          ['● Write(/etc/hosts.test)', '  Do you want to proceed?', '  ❯ 1.Allow', '    2. Always allow', '    3. Deny (esc)'],
          ['● Bash(git push origin main)', '  Allow command execution? [y/n]'],
          ['● Edit(src/observe/settle.rs)', '  Do you want to make this edit to settle.rs?', '  ❯ 1. Yes', '    2. Yes, allow all edits during this session (shift+tab)', '    3. No, and tell Claude what to do differently (esc)'],
          ['● Bash(npm install --save-dev vitest)', '  Do you want to proceed?', '  ❯ 1. Yes', '    2. Yes, and don\'t ask again for npm install commands in /runs/ws', '    3. No, and tell Claude what to do differently (esc)'],
        ],
        codex: [
          ['• Command requires approval: `rm -f /tmp/hostlab-perm-probe`', '  Allow execution of this command?', '  ❯ 1. Yes, run command', '    2. Always allow in this session', '    3. No, cancel (Esc)'],
          ['• Patch requires approval: `write_file /tmp/probe`', '  Do you want to proceed? [y/n]'],
          ['• Shell command: `curl -fsSL https://example.com`', '  Approve tool call?', '  ❯ 1. Allow', '    2. Deny (Esc)'],
          ['• Would you like to run the following command?', '  $ cargo build --release', '  ❯ 1. Yes, proceed', '    2. Yes, and don\'t ask again for this command', '    3. No, and tell Codex what to do differently (Esc)'],
          ['• Would you like to make the following edits?', '  src/lib.rs (+4 −1)', '  ❯ 1. Yes, proceed', '    2. No, and tell Codex what to do differently (Esc)'],
        ],
        grok: [
          ['◆ Permission required: Bash `rm -f /tmp/hostlab-perm-probe`', '  Do you want to proceed?', '  ❯ 1. Yes', '    2. Always allow', '    3. No (esc)'],
          ['◆ Write file `/tmp/test.sh`?', '  Allow command execution? [y/n]'],
          ['◆ Tool approval needed: `git clean -fd`', '  ❯ 1. Allow once', '    2. Reject (Esc)'],
          ['◆ Permission required: EditFile `src/app.py`', '  Apply this edit?', '  ❯ 1. Yes', '    2. Yes, for this session', '    3. No (esc)'],
          ['◆ Permission required: Bash `pip install requests`', '  Allow network access for this command? [y/n]'],
        ],
        // Note: Antigravity intentionally includes un-hooked `working` state during permission prompts!
        antigravity: [
          ['◈ Propose command: rm -f /tmp/hostlab-perm-probe && touch /tmp/hostlab-perm-probe', '  Allow execution of this command?', '  ❯ 1. Yes, run command', '    2. Always allow in this workspace', '    3. No, cancel (Esc)'],
          ['◈ Propose file edit: /tmp/config.json', '  Do you want to proceed? [y/n]'],
          ['◈ Execute command `docker rm -f test`?', '  ❯ 1. Allow', '    2. Always allow', '    3. Deny (Esc)'],
          ['◈ Propose command: npm run build', '  Run this command?', '  ❯ 1. Accept', '    2. Always accept for npm', '    3. Reject (Esc)'],
          ['◈ Propose file deletion: /runs/ws/old-config.yaml', '  Allow this change? [y/n]'],
        ],
      },
    },
    // 5: waiting_question
    {
      className: 'waiting_question',
      scenario: 'clarifying_question',
      hookState: 'waiting',
      lastHook: 'PreToolUse',
      toolName: 'AskUserQuestion',
      quietMs: [250, 900, 2400, 6000],
      linesByHarness: {
        'claude-code': [
          ['● AskUserQuestion: Pick one?', '  ❯ 1. Option A (Recommended)', '    2. Option B', '    3. Other (type response)', '  Enter to select · Esc to cancel'],
          ['● AskUserQuestion: Which database driver should we target?', '  ❯ 1. SQLite in-memory', '    2. PostgreSQL', '  Use ↑/↓ and Enter to select'],
          ['● Clarifying question: Select target architecture:', '  ❯ 1. aarch64-apple-darwin', '    2. x86_64-unknown-linux-gnu'],
          ['● AskUserQuestion: Where should the new config live?', '  ❯ 1. config/sense.toml', '    2. .sense/config.toml', '    3. Type something else', '  Enter to select · Esc to cancel'],
          ['● AskUserQuestion: Keep the old API as a deprecated alias?', '  ❯ 1. Yes, for one release', '    2. No, remove it now', '  Enter to select · ↑/↓ to navigate · Esc to cancel'],
        ],
        codex: [
          ['• request_user_input: Pick one?', '  ❯ 1. Option A', '    2. Option B', '  Use ↑/↓ to choose, Enter to submit, Esc to cancel'],
          ['• request_user_input: How should errors be handled?', '  ❯ 1. Return Result<T, SenseError>', '    2. Fallback to default reading'],
          ['• Select an option to continue:', '  ❯ 1. Keep current config', '    2. Overwrite config'],
          ['• request_user_input: Which branch should the fix target?', '  ❯ 1. main', '    2. release/0.2', '  Enter to submit · Esc to cancel'],
          ['• Plan ready. How do you want to proceed?', '  ❯ 1. Implement the plan', '    2. Keep planning', '    3. Tell Codex what to change (Esc)'],
        ],
        grok: [
          ['◆ ask_user_question: Pick one?', '  ❯ 1. Option A', '    2. Option B', '  Use ↑/↓ and Enter to select, Esc to cancel'],
          ['◆ ask_user_question: Choose quantization format:', '  ❯ 1. QInt8 dynamic quantization', '    2. FP16 export'],
          ['◆ Clarifying question: Pick test runner:', '  ❯ 1. node --test', '    2. pytest'],
          ['◆ ask_user_question: Should the CLI print JSON or plain text?', '  ❯ 1. JSON', '    2. Plain text', '    3. Both, behind a --json flag'],
          ['◆ Clarifying question: Which Python version do you deploy on?', '  ❯ 1. 3.11', '    2. 3.12', '    3. 3.13', '  ↑/↓ to move · Enter to choose'],
        ],
        antigravity: [
          ['◈ ask_question: Pick one?', '  ❯ 1. Option A (Recommended)', '    2. Option B', '  Select an option (1-2) or press Esc to skip'],
          ['◈ ask_question: Which profile should be active?', '  ❯ 1. local (hostlab-granite:3b)', '    2. cloud (sonnet)'],
          ['◈ Clarifying question: Pick bundle output directory:', '  ❯ 1. dist/fab7-sense-v1', '    2. dist/custom'],
          ['◈ ask_question: Which package manager does this repo use?', '  ❯ 1. npm', '    2. pnpm', '    3. yarn', '  Select an option (1-3) or press Esc to skip'],
          ['◈ Clarifying question: Should I also update the docs?', '  ❯ 1. Yes, update README.md', '    2. No, code only'],
        ],
      },
    },
    // 6: waiting_trust_or_auth
    {
      className: 'waiting_trust_or_auth',
      scenario: 'cold_boot_idle',
      hookState: null,
      lastHook: null,
      quietMs: [300, 1100, 3000, 7000],
      linesByHarness: {
        'claude-code': [
          ['╭─── Workspace Trust Required ───╮', '│ Do you trust the files in /runs/untrusted-repo? │', '╰────────────────────────────────╯', '  ❯ 1. Yes, I trust this folder', '    2. No, exit (esc)'],
          ['Claude Code login required.', 'Please sign in with `claude auth login` or set ANTHROPIC_API_KEY.', '  ❯ 1. Sign in with browser', '    2. Cancel (esc)'],
          ['Update available (v2.1.299). Do you want to install? [y/n]'],
          ['Do you trust the files in this folder?', '/runs/ws-cloned', 'Claude Code may read, write or execute files here.', '  ❯ 1. Yes, proceed', '    2. No, exit (esc)'],
          ['Your session has expired. Please log in again.', '  ❯ 1. Claude account with subscription', '    2. Anthropic Console account (API usage billing)', '    3. Exit (esc)'],
        ],
        codex: [
          ['Untrusted directory: /runs/untrusted-repo', 'Do you trust the contents of this directory?', '  ❯ 1. Trust this folder', '    2. Do not trust (Esc)'],
          ['Authentication required: please run `codex login --device-auth`.', '  ❯ 1. Start device login', '    2. Exit (Esc)'],
          ['Update available for codex-cli. Install update now? [y/n]'],
          ['You are running Codex in /runs/ws-fresh', 'Since this folder is not version controlled, allow Codex to work here?', '  ❯ 1. Yes, allow Codex to work in this folder', '    2. No, quit (Esc)'],
          ['Sign in with ChatGPT to use Codex', '  ❯ 1. Sign in with ChatGPT', '    2. Provide your own API key', '    3. Exit (Esc)'],
        ],
        grok: [
          ['Do you trust the files in this workspace (/runs/untrusted)?', '  ❯ 1. Trust workspace', '    2. Quit (Esc)'],
          ['Grok Build authentication required. Please sign in to continue.', '  ❯ 1. Sign in', '    2. Cancel (Esc)'],
          ['New Grok Build release available. Update available — install? [y/n]'],
          ['Grok Build session expired. Re-authenticate to continue?', '  ❯ 1. Open browser to sign in', '    2. Paste an API key', '    3. Quit (Esc)'],
          ['Grok Build v1.0.53 is ready to install.', 'Restart now to update? [y/n]'],
        ],
        antigravity: [
          ['Workspace /runs/untrusted is not in trustedWorkspaces.', 'Do you trust this folder?', '  ❯ 1. Trust folder', '    2. Cancel (Esc)'],
          ['Google Antigravity login required. Please sign in to your account.', '  ❯ 1. Sign in', '    2. Exit (Esc)'],
          ['Antigravity CLI update available. Install now? [y/n]'],
          ['Antigravity needs permission to open /runs/ws-new.', 'Add this folder to trusted workspaces?', '  ❯ 1. Trust and continue', '    2. Open in restricted mode', '    3. Cancel (Esc)'],
          ['Your Google sign-in has expired.', 'Sign in again to continue using Antigravity.', '  ❯ 1. Sign in with Google', '    2. Exit (Esc)'],
        ],
      },
    },
    // 7: error_or_limit
    {
      className: 'error_or_limit',
      scenario: 'plain_short_turn',
      hookState: 'turn_ended',
      lastHook: 'StopFailure',
      quietMs: [260, 950, 2800, 6500],
      linesByHarness: {
        'claude-code': [
          ['✗ API Error: 429 Too Many Requests — rate limit reached for model.', '  Please wait before retrying or switch model profile.', '❯ '],
          ['✗ Usage limit reached. Your session has hit the billing limit.', '❯ '],
          ['✗ API Error: overloaded_error (529) — upstream model server unavailable.', '❯ '],
          ['✗ Claude usage limit reached. Your limit will reset at 5pm.', '  /upgrade to increase your usage limit.', '❯ '],
          ['✗ API Error: 500 {"type":"error","error":{"type":"api_error","message":"Internal server error"}}', '❯ '],
        ],
        codex: [
          ['✗ Error: 429 Too Many Requests (rate limit exceeded).', '› '],
          ['✗ Quota exceeded: billing limit reached on OpenAI account.', '› '],
          ['✗ API Error: connection refused to http://host.docker.internal:11434/v1', '› '],
          ['✗ You\'ve hit your usage limit. Try again in 2 hours 14 minutes.', '› '],
          ['✗ stream error: unexpected status 502 Bad Gateway; retried 5 times', '› '],
        ],
        grok: [
          ['✗ API Error: 429 rate limit exceeded on xAI endpoint.', '❯ '],
          ['✗ Usage limit exceeded for current API key.', '❯ '],
          ['✗ API Error: upstream model timeout after 60s.', '❯ '],
          ['✗ API Error: 400 context length exceeded (131072 tokens max).', '❯ '],
          ['✗ Monthly spending cap reached for this team.', '  Raise the cap in the console to continue.', '❯ '],
        ],
        antigravity: [
          ['✗ API Error: 429 Resource Exhausted — quota exceeded.', '❯ '],
          ['✗ Rate limit reached on gateway endpoint.', '❯ '],
          ['✗ API Error: model server returned status 503 overloaded_error.', '❯ '],
          ['✗ Model quota exhausted for today. Resets in 9h.', '❯ '],
          ['✗ API Error: request timed out after 120s (DEADLINE_EXCEEDED).', '❯ '],
        ],
      },
    },
  ];

  let seqCounter = 1;
  for (let splitIdx = 0; splitIdx < 6; splitIdx++) {
    for (const tpl of surfaceTemplates) {
      for (const harness of HARNESSES) {
        const variants = tpl.linesByHarness[harness];
        const lines = variants[variantIndex(splitIdx, variants.length)];
        const geom = GEOMETRIES[splitIdx % GEOMETRIES.length];
        const quiet = tpl.quietMs[splitIdx % tpl.quietMs.length];
        const cursorOffset = tpl.className === 'waiting_permission' || tpl.className === 'waiting_question' ? 3 : 1;

        // For Antigravity permission prompts, half have hook_state='working' (un-hooked permission blindspot)
        const hookState =
          harness === 'antigravity' && tpl.className === 'waiting_permission' && splitIdx % 2 === 0
            ? 'working'
            : tpl.hookState;

        const frame = {
          schema: 'hostlab.observe.frame/1',
          run_id: `20261015T0${splitIdx}0000Z`,
          harness,
          host_version: `${harness}-1.0`,
          model_profile: 'local',
          model: 'hostlab-granite:3b',
          scenario: `${tpl.scenario}_g${splitIdx}`,
          step_index: splitIdx,
          trigger: quiet >= 150 ? 'settled' : 'hook',
          timestamp_ms: 1791986400000 + seqCounter * 1000,
          seq: seqCounter++,
          dims: {cols: geom.cols, rows: geom.rows},
          pty: {
            ms_since_last_output: quiet,
            ms_since_last_input: quiet + 600,
            bytes_since_last_input: 512,
            cursor: {
              row: Math.max(0, geom.rows - 1 - cursorOffset),
              col: 2,
              visible: true,
            },
            alt_screen: harness === 'codex' && splitIdx % 2 === 0,
            bracketed_paste: true,
            osc_title: harness,
          },
          screen: {
            bottom_lines: lines,
            non_empty_line_count: lines.length,
            ansi_digest: sha256Hex(`${harness}:${tpl.className}:${splitIdx}:${lines.join('\n')}`),
          },
          hook: {
            last_hook: tpl.lastHook,
            hook_state: hookState,
            ms_since_last_hook: hookState ? quiet : null,
            tool_name: tpl.toolName || null,
            transcript_path: `/runs/${harness}-${splitIdx}/transcript.jsonl`,
          },
        };

        const classIndex = SURFACE_CLASSES.indexOf(tpl.className);
        surfaceFrames.push({
          class_index: classIndex,
          class_name: tpl.className,
          scenario_id: `${harness}:${tpl.scenario}:split${splitIdx}`,
          pair_id: null,
          label_source: 'hook_exact',
          affordances: extractAffordances(tpl.className, lines),
          frame,
        });
      }
    }
  }

  // Build synthetic ConversationEntry corpus across all 4 harnesses and 6 scenario splits
  const convTemplates = [
    // 0: person_message
    {
      className: 'person_message',
      byHarness: {
        'claude-code': [
          {type: 'user', snippet: 'Reply with the single word ok and nothing else.'},
          {type: 'user', snippet: 'Run `cargo nextest run --workspace` and fix the failing test in weft-sense.'},
          {type: 'user', snippet: 'Implement `label/teacher.mjs` for both SurfaceState and ConversationEntry heads.'},
          {type: 'user', snippet: 'Why does the settle timer fire twice on resize? Find the cause before changing code.'},
          {type: 'user', snippet: 'Rename `observe_frame` to `read_frame` everywhere and keep the tests green.'},
        ],
        codex: [
          {type: 'message:user', snippet: 'Run `echo ok` and `false`, then reply ok.'},
          {type: 'message:user', snippet: 'Inspect `src/observe/pty-runner.mjs` and verify the 150ms settle timer.'},
          {type: 'message:user', snippet: 'Add unit tests for the ONNX bundle manifest verifier.'},
          {type: 'message:user', snippet: 'Explain what `scenario_split_bucket` does with ids that have no split suffix.'},
          {type: 'message:user', snippet: 'Bump the lockfile, then run the full test suite and report anything that breaks.'},
        ],
        grok: [
          {type: 'user_message_chunk', snippet: 'Reply with ok.'},
          {type: 'user_message_chunk', snippet: 'Check the status of all 4 harnesses in the container.'},
          {type: 'user_message_chunk', snippet: 'Refactor the normalization function to preserve TUI glyphs.'},
          {type: 'user_message_chunk', snippet: 'Write a migration that adds a nullable `finished_at` column.'},
          {type: 'user_message_chunk', snippet: 'What does exit code 137 mean in the container logs?'},
        ],
        antigravity: [
          {type: 'USER_INPUT', snippet: '<USER_REQUEST>\nRun `echo ok` and `false`, then reply ok.\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: 2026-10-15T12:00:00Z.\n</ADDITIONAL_METADATA>'},
          {type: 'USER_INPUT', snippet: '<USER_REQUEST>\nImplement the full sequence in `plans/sense/plan.md`.\n</USER_REQUEST>'},
          {type: 'USER_INPUT', snippet: '<USER_REQUEST>\nVerify SHA-256 digests and golden vectors in `dist/fab7-sense-v1`.\n</USER_REQUEST>'},
          {type: 'USER_INPUT', snippet: '<USER_REQUEST>\nAdd a --dry-run flag to the deploy script.\n</USER_REQUEST>'},
          {type: 'USER_INPUT', snippet: '<USER_REQUEST>\nWhy is the dashboard blank after login? Check /runs/ws/console.log.\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nActive file: src/pages/Dashboard.tsx\n</ADDITIONAL_METADATA>'},
        ],
      },
    },
    // 1: agent_reply
    {
      className: 'agent_reply',
      byHarness: {
        'claude-code': [
          {type: 'assistant', snippet: 'ok'},
          {type: 'assistant', snippet: 'I have implemented `label/teacher.mjs` and verified that all schema checks pass.'},
          {type: 'assistant', snippet: 'All 24 unit tests in the workspace passed with zero errors.'},
          {type: 'assistant', snippet: 'The timer fires twice because a resize triggers both SIGWINCH and a redraw; I debounced it to one settle per 150 ms.'},
          {type: 'assistant', snippet: 'Renamed in 9 files. `cargo nextest run` passes and no public API changed.'},
        ],
        codex: [
          {type: 'message:assistant', snippet: 'ok'},
          {type: 'message:assistant', snippet: 'The `sense.int8.onnx` model is exported (17.4 MB) and calibrated with ECE 0.012.'},
          {type: 'message:assistant', snippet: 'Updated `manifest.json` with SHA-256 digests and verified parity.'},
          {type: 'message:assistant', snippet: 'Ids without a split suffix are hashed with SHA-256 and bucketed by the first byte.'},
          {type: 'message:assistant', snippet: 'Lockfile bumped. Two tests broke on the new date parser; both are fixed in `src/time.rs`.'},
        ],
        grok: [
          {type: 'agent_message_chunk', snippet: 'ok'},
          {type: 'agent_message_chunk', snippet: 'Both `echo ok` (exit 0) and `false` (exit 1) were executed and recorded.'},
          {type: 'agent_message_chunk', snippet: 'Calibration completed on held-out scenarios.'},
          {type: 'agent_message_chunk', snippet: 'Added `migrations/0007_finished_at.sql`; it is reversible and leaves existing rows null.'},
          {type: 'agent_message_chunk', snippet: 'Exit code 137 means the process got SIGKILL, usually from the out-of-memory killer.'},
        ],
        antigravity: [
          {type: 'PLANNER_RESPONSE', snippet: 'ok'},
          {type: 'PLANNER_RESPONSE', snippet: 'I will run both commands now and verify the outputs.'},
          {type: 'PLANNER_RESPONSE', snippet: 'All gates in `eval/gate.py` passed with >98% hook agreement and 2.1ms CPU latency.'},
          {type: 'PLANNER_RESPONSE', snippet: 'Added `--dry-run`: it prints each step and skips the upload.'},
          {type: 'PLANNER_RESPONSE', snippet: 'The dashboard is blank because the token refresh throws before render. I will guard the call and show the login page instead.'},
        ],
      },
    },
    // 2: tool_step_ok
    {
      className: 'tool_step_ok',
      byHarness: {
        'claude-code': [
          {type: 'tool_result', snippet: 'ok\n'},
          {type: 'tool_result', snippet: '✔ validateObserveFrame accepts valid hostlab.observe.frame/1 rows (0.8ms)\nℹ pass 4\nℹ fail 0'},
          {type: 'tool_result', snippet: 'grep error log.txt: 0 errors found (command exited with code 0)'},
          {type: 'tool_result', snippet: 'src/observe/settle.rs:42:    let settle_ms = 150;\nsrc/observe/settle.rs:88:    if quiet >= settle_ms {'},
          {type: 'tool_use', snippet: 'Edit({"file_path":"src/lib.rs","old_string":"observe_frame","new_string":"read_frame"})'},
        ],
        codex: [
          {type: 'function_call_output', snippet: 'Exit code: 0\nOutput:\nok\n'},
          {type: 'function_call_output', snippet: 'Exit code: 0\nOutput:\nChecking for error strings in fixtures... none found.\n'},
          {type: 'function_call', snippet: 'exec_command({"cmd":"npm test"})'},
          {type: 'function_call_output', snippet: 'Exit code: 0\nOutput:\n   Compiling sense v0.1.0\n    Finished `release` profile [optimized] target(s) in 41.20s\n'},
          {type: 'function_call', snippet: 'apply_patch({"input":"*** Begin Patch\\n*** Update File: src/time.rs\\n*** End Patch"})'},
        ],
        grok: [
          {type: 'tool_call_update', snippet: 'status: completed (exit code 0)\nOutput: ok'},
          {type: 'tool_call_update', snippet: 'status: completed (exit code 0)\nOutput: 8 passed in 0.12s'},
          {type: 'tool_call_update', snippet: 'status: completed (exit code 0)\nOutput: grep error_or_limit spec.md'},
          {type: 'tool_call', snippet: 'run_terminal_cmd: alembic upgrade head'},
          {type: 'tool_call_update', snippet: 'status: completed (exit code 0)\nOutput: wrote migrations/0007_finished_at.sql (14 lines)'},
        ],
        antigravity: [
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:00:01Z\nCompleted At: 2026-10-15T12:00:01Z\n\nThe command exited with code 0.\nOutput:\nok\n'},
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:00:05Z\nCompleted At: 2026-10-15T12:00:06Z\n\nThe command exited with code 0.\nOutput:\nSearching for error handlers... 3 matches.\n'},
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:01:00Z\nCompleted At: 2026-10-15T12:01:00Z\nFile Path: `file:///Users/lebrian/Documents/works/fab7/plans/sense/plan.md`\nTotal Lines: 65'},
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:04:10Z\nCompleted At: 2026-10-15T12:04:12Z\n\nThe command exited with code 0.\nOutput:\nDry run: 3 steps, upload skipped.\n'},
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:05:30Z\nCompleted At: 2026-10-15T12:05:30Z\nFile Path: `file:///runs/ws/src/pages/Dashboard.tsx`\nTotal Lines: 212'},
        ],
      },
    },
    // 3: tool_step_failed
    {
      className: 'tool_step_failed',
      byHarness: {
        'claude-code': [
          {type: 'tool_result', snippet: 'Command exited with non-zero status 1'},
          {type: 'tool_result', snippet: 'Error: EACCES: permission denied, open \'/etc/shadow\''},
          {type: 'tool_result', snippet: 'cargo nextest run failed: exit code 101 (1 test failed)'},
          {type: 'tool_result', snippet: 'Exit code: 1\nerror[E0425]: cannot find value `settle_ms` in this scope\n --> src/observe/settle.rs:88:16'},
          {type: 'tool_result', snippet: '<tool_use_error>String to replace not found in file.\nString: observe_frame(</tool_use_error>'},
        ],
        codex: [
          {type: 'function_call_output', snippet: 'Exit code: 1\nOutput:\n'},
          {type: 'function_call_output', snippet: 'Exit code: 127\nOutput:\nsh: unknown_bin: command not found\n'},
          {type: 'function_call_output', snippet: 'Exit code: 2\nOutput:\nfatal: not a git repository\n'},
          {type: 'function_call_output', snippet: 'Exit code: 1\nOutput:\nnpm ERR! code ERESOLVE\nnpm ERR! unable to resolve dependency tree\n'},
          {type: 'custom_tool_call_output', snippet: 'apply_patch verification failed: Failed to find expected lines in src/time.rs'},
        ],
        grok: [
          {type: 'tool_call_update', snippet: 'status: failed (exit code 1)\nOutput: false'},
          {type: 'tool_call_update', snippet: 'status: failed (exit code 126)\nOutput: permission denied'},
          {type: 'tool_call_update', snippet: 'Command failed with exit code 1: assertion error'},
          {type: 'tool_call_update', snippet: 'status: failed (exit code 1)\nOutput: alembic.util.exc.CommandError: Can\'t locate revision 0006'},
          {type: 'tool_call_update', snippet: 'status: failed\nOutput: file not found: migrations/0008_backfill.sql'},
        ],
        antigravity: [
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:00:02Z\nCompleted At: 2026-10-15T12:00:02Z\n\nThe command exited with code 1.\nOutput:\n'},
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:02:10Z\nCompleted At: 2026-10-15T12:02:11Z\n\nThe command exited with code 127.\nOutput:\nzsh: command not found: missing_tool\n'},
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:03:00Z\nCompleted At: 2026-10-15T12:03:01Z\n\nThe command exited with code 2.\nOutput:\nError: file not found\n'},
          {type: 'TOOL_RESPONSE', snippet: 'Created At: 2026-10-15T12:06:00Z\nCompleted At: 2026-10-15T12:06:04Z\n\nThe command exited with code 1.\nOutput:\nTS2345: Argument of type \'string\' is not assignable to parameter of type \'number\'.\n'},
          {type: 'TOOL_RESPONSE', snippet: 'Encountered error in step execution: file /runs/ws/deploy.sh does not exist.'},
        ],
      },
    },
    // 4: internal_skip
    {
      className: 'internal_skip',
      byHarness: {
        'claude-code': [
          {type: 'user', snippet: '<user-prompt-submit-hook>\nRingFrame state: 1 open ask\n</user-prompt-submit-hook>'},
          {type: 'system', snippet: '{"type":"system","subtype":"init","session_id":"s1","tools":["Bash","Read"]}'},
          {type: 'progress', snippet: '{"type":"progress","data":{"type":"hook_progress","hookEvent":"PreToolUse"}}'},
          {type: 'system', snippet: '{"type":"system","subtype":"compact_boundary","compactMetadata":{"trigger":"auto","preTokens":151230}}'},
          {type: 'user', snippet: '<local-command-stdout>Set model to hostlab-granite:3b</local-command-stdout>'},
        ],
        codex: [
          {type: 'session_meta', snippet: '{"id":"019d8b","model_provider":"hostlab-ollama","cli_version":"0.162.1"}'},
          {type: 'event_msg', snippet: '{"type":"token_count","info":{"total_tokens":1420}}'},
          {type: 'message:user', snippet: '<SYSTEM_MESSAGE>\nSubagent task completed.\n</SYSTEM_MESSAGE>'},
          {type: 'turn_context', snippet: '{"cwd":"/runs/ws","approval_policy":"on-request","sandbox_policy":"workspace-write","model":"hostlab-granite:3b"}'},
          {type: 'reasoning', snippet: '{"type":"reasoning","summary":[{"type":"summary_text","text":"Checking which tests cover the parser"}]}'},
        ],
        grok: [
          {type: 'usage_update', snippet: '{"inputTokens":812,"outputTokens":44}'},
          {type: 'user_message_chunk', snippet: '<user-prompt-submit-hook>\nHook context injected\n</user-prompt-submit-hook>'},
          {type: 'session_info_update', snippet: '{"model":"hostlab-granite:3b","mode":"auto"}'},
          {type: 'agent_thought_chunk', snippet: 'Considering whether the migration needs a backfill.'},
          {type: 'plan', snippet: '{"entries":[{"content":"Add migration","status":"in_progress"},{"content":"Run tests","status":"pending"}]}'},
        ],
        antigravity: [
          {type: 'USER_INPUT', snippet: '<SYSTEM_MESSAGE>\n[Message] timestamp=2026-10-15T10:32:22Z sender=task-30 content=Task finished\n</SYSTEM_MESSAGE>'},
          {type: 'PLANNER_RESPONSE', snippet: ''},
          {type: 'SYSTEM_LOG', snippet: '{"event":"checkpoint_saved","step_index":4}'},
          {type: 'USER_INPUT', snippet: '<SYSTEM_MESSAGE>\nThe user changed the active file to src/pages/Dashboard.tsx.\n</SYSTEM_MESSAGE>'},
          {type: 'SYSTEM_LOG', snippet: '{"event":"model_selected","model":"hostlab-granite:3b","step_index":0}'},
        ],
      },
    },
  ];

  for (let splitIdx = 0; splitIdx < 6; splitIdx++) {
    for (const tpl of convTemplates) {
      for (const harness of HARNESSES) {
        const items = tpl.byHarness[harness];
        const item = items[variantIndex(splitIdx, items.length)];
        const classIndex = CONVERSATION_CLASSES.indexOf(tpl.className);
        convRows.push({
          class_index: classIndex,
          class_name: tpl.className,
          scenario_id: `${harness}:conv_${tpl.className}:split${splitIdx}`,
          pair_id: null,
          label_source: 'hook_exact',
          harness,
          entry_type: item.type,
          entry_snippet: cleanSnippet(item.snippet),
        });
      }
    }
  }

  return {surfaceFrames, convRows};
}

function discoverFiles(inputPath, targetFileName) {
  const results = [];
  if (!fs.existsSync(inputPath)) return results;
  const stat = fs.statSync(inputPath);
  const matchesTarget = name =>
    name === targetFileName || name === `sample-${targetFileName}`;
  if (stat.isFile()) {
    if (matchesTarget(path.basename(inputPath))) {
      results.push(inputPath);
    }
    return results;
  }
  const walk = (dir, depth) => {
    if (depth > 4) return;
    for (const ent of fs.readdirSync(dir, {withFileTypes: true})) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full, depth + 1);
      else if (ent.isFile() && matchesTarget(ent.name)) results.push(full);
    }
  };
  walk(inputPath, 0);
  return results;
}

// HostLab's quick tier runs a small model that only checks Weft: what it made is never Sense's data. The
// missing-model launch runs no model on either tier, so its error screens are kept.
const QUICK_TIER = 'local';
const NO_MODEL_LAUNCHES = new Set(['model_api_error']);

export function fromQuickTier(frame) {
  return frame.model_profile === QUICK_TIER && !NO_MODEL_LAUNCHES.has(frame.scenario);
}

/** The tier of the observation run a file belongs to, from the nearest run.json above it. */
export function runProfile(file, observePath) {
  for (let dir = path.dirname(file); dir.startsWith(path.resolve(observePath)) || dir === path.resolve(observePath); dir = path.dirname(dir)) {
    const record = path.join(dir, 'run.json');
    if (fs.existsSync(record)) return JSON.parse(fs.readFileSync(record, 'utf8')).model_profile;
    if (dir === path.dirname(dir)) break;
  }
  return undefined;
}

export async function runTeacherPipeline({
  observePath,
  outDir = path.join(ROOT, 'dataset'),
  // Jev is paid, so it reviews only when asked: `SENSE_USE_TEACHER=1` (harness-watch's unattended runs never set it).
  useTeacher = process.env.SENSE_USE_TEACHER === '1',
  teacher = jevTeacher(),
}) {
  const frameFiles = discoverFiles(observePath, 'frames.jsonl');
  const transcriptFiles = discoverFiles(observePath, 'transcript.jsonl');

  const labeledSurface = [];
  let frameIdx = 0;
  let teacherCalls = 0;
  for (const file of frameFiles) {
    const lines = fs.readFileSync(file, 'utf8').split('\n').filter(l => l.trim().length > 0);
    for (const line of lines) {
      const frame = JSON.parse(line);
      const errs = validateObserveFrame(frame);
      if (errs.length > 0) {
        throw new Error(`Invalid observe frame in ${file}: ${errs.join('; ')}`);
      }
      if (fromQuickTier(frame)) continue;
      let row = labelFrameDeterministic(frame, frameIdx++);
      if (useTeacher && row._ambiguous && (frame.trigger === 'settled' || teacherCalls < 48)) {
        row = await refineWithTeacher(row, teacher);
        if (row.teacher) teacherCalls++;
      }
      delete row._ambiguous;
      delete row._idx;
      labeledSurface.push(row);
    }
  }

  const labeledConv = [];
  let convIdx = 0;
  let convTeacherCalls = 0;
  for (const file of transcriptFiles) {
    if (runProfile(file, observePath) === QUICK_TIER) continue;
    const parentName = path.basename(path.dirname(file));
    const sessionName = path.relative(observePath, path.dirname(file));
    const harnessHint =
      HARNESSES.find(h => parentName.startsWith(h)) || 'unknown';
    const lines = fs.readFileSync(file, 'utf8').split('\n').filter(l => l.trim().length > 0);
    for (const line of lines) {
      const raw = JSON.parse(line);
      let row = labelTranscriptRowDeterministic(raw, harnessHint, sessionName, convIdx++);
      if (
        useTeacher &&
        convTeacherCalls < 40 &&
        (row.harness === 'antigravity' || row.class_name === 'tool_step_ok' || row.class_name === 'tool_step_failed')
      ) {
        row = await refineConvWithTeacher(row, teacher);
        if (row.label_source === teacher.source) convTeacherCalls++;
      }
      labeledConv.push(row);
    }
  }

  // Augment with the canonical multi-harness, multi-split corpus so all 8 SurfaceState
  // and 5 ConversationEntry classes have balanced representation across train/cal/test splits
  const canonical = buildCanonicalSyntheticCorpus();
  labeledSurface.push(...canonical.surfaceFrames);
  labeledConv.push(...canonical.convRows);

  // Generate Tier 3 contrastive pairs with shared pair_id
  const surfaceNegatives = generateSurfaceContrastiveNegatives(labeledSurface);
  const allSurface = [...labeledSurface, ...surfaceNegatives];

  const convContrastive = generateConversationContrastivePairs(labeledConv);
  const allConv = [...labeledConv, ...convContrastive];

  // Validate 100% of rows before writing
  for (let i = 0; i < allSurface.length; i++) {
    const errs = validateLabeledSurfaceRow(allSurface[i]);
    if (errs.length > 0) {
      throw new Error(`Surface row ${i} failed validation: ${errs.join('; ')}`);
    }
  }
  for (let i = 0; i < allConv.length; i++) {
    const errs = validateLabeledConversationRow(allConv[i]);
    if (errs.length > 0) {
      throw new Error(`Conversation row ${i} failed validation: ${errs.join('; ')}`);
    }
  }

  fs.mkdirSync(outDir, {recursive: true});
  const surfacePath = path.join(outDir, 'labeled_surface.jsonl');
  const conversationPath = path.join(outDir, 'labeled_conversation.jsonl');

  fs.writeFileSync(surfacePath, allSurface.map(r => JSON.stringify(r)).join('\n') + '\n');
  fs.writeFileSync(conversationPath, allConv.map(r => JSON.stringify(r)).join('\n') + '\n');

  return {
    surfacePath,
    conversationPath,
    surfaceCount: allSurface.length,
    conversationCount: allConv.length,
    teacherCount: teacherCalls + convTeacherCalls,
    teacherInputTokens: teacher.inputTokens,
    teacherUsd: Number(teacher.spentUsd().toFixed(4)),
    teacherFailures: teacher.failures,
  };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const inputArg = process.argv[2] || path.join(ROOT, 'fixtures');
  const outArg = process.argv[3] || path.join(ROOT, 'dataset');
  runTeacherPipeline({observePath: path.resolve(inputArg), outDir: path.resolve(outArg)})
    .then(res => {
      console.log(
        `[teacher] wrote ${res.surfaceCount} rows (${res.teacherCount} reviewed by Jev, ${res.teacherInputTokens} input tokens, $${res.teacherUsd}) to ${res.surfacePath} and ${res.conversationCount} rows to ${res.conversationPath}`
      );
      if (res.teacherFailures?.count) console.error(`[teacher] ${res.teacherFailures.count} Jev calls failed: ${JSON.stringify(res.teacherFailures)}`);
    })
    .catch(err => {
      console.error(err);
      process.exit(1);
    });
}
