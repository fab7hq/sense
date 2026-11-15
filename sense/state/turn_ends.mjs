/** The last agent reply of every turn, the `turn_end` head's text (plans/sense-harden/spec/turn-end.md §1), one row
 *  per distinct reply, waiting for its `asks` label: every reply in HostLab's observe transcripts, and a sample of the
 *  person's own Claude Code, Codex and Antigravity sessions changed since a day.
 *
 *    node sense/state/turn_ends.mjs <out.jsonl> <observe-runs-dir> [--claude <projects-dir>] [--codex <sessions-dir>]
 *         [--agy <~/.gemini/antigravity-cli/brain>] [--since 2026-10-27] [--per-harness 60]
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {labelTranscriptRowDeterministic, runProfile} from './teacher.mjs';

const REPLY_CHARS = 1200;
// Codex appends the memory notes it used to a reply; its TUI shows them apart from the reply's words.
const MEMORY_CITATION = /<oai-mem-citation>[\s\S]*?<\/oai-mem-citation>/g;
const HARNESSES = ['claude-code', 'codex', 'grok', 'antigravity'];

/** Each turn's last agent reply, cut to its last 1,200 characters. A turn ends where the person speaks next. */
export function lastReplies(rawRows, harness) {
  const replies = [];
  let last = null;
  for (const raw of rawRows) {
    const row = labelTranscriptRowDeterministic(raw, harness, 'transcript:0', 0, Infinity);
    if (row.class_name === 'person_message') {
      if (last) replies.push(last);
      last = null;
    } else if (row.class_name === 'agent_reply') {
      last = row.entry_snippet.replace(MEMORY_CITATION, '').trim().slice(-REPLY_CHARS);
    }
  }
  if (last) replies.push(last);
  return replies;
}

/** A session a person ran: Codex from its TUI, Claude Code from its CLI (not a judge or a script), Antigravity with the
 *  person's own input. */
export function personSession(rawRows, harness) {
  if (harness === 'codex') return rawRows[0]?.payload?.originator === 'codex-tui';
  if (harness === 'antigravity') return rawRows.some(r => r.source === 'USER_EXPLICIT');
  return rawRows.some(r => r.type === 'user' && r.entrypoint === 'cli');
}

function files(dir, wanted, found = []) {
  for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) files(full, wanted, found);
    else if (wanted(entry.name, full)) found.push(full);
  }
  return found;
}

/** The observation runs' transcripts, less those the quick tier's small model made: it only checks Weft. */
export function observedTranscripts(runsDir) {
  return files(runsDir, name => name === 'transcript.jsonl').sort().filter(file => runProfile(file, runsDir) !== 'local');
}

const readRows = file => fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).flatMap(l => { try { return [JSON.parse(l)]; } catch { return []; } });

/** A seeded shuffle, so a sample can be drawn again. */
function sample(items, n, seed = 20261110) {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    const j = seed % (i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out.slice(0, n);
}

const arg = (name, fallback) => {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 ? process.argv[at + 1] : fallback;
};

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [out, runsDir] = process.argv.slice(2);
  if (!out || !runsDir || runsDir.startsWith('--')) {
    console.error('usage: turn_ends.mjs <out.jsonl> <observe-runs-dir> [--claude <dir>] [--codex <dir>] [--agy <dir>] [--since YYYY-MM-DD] [--per-harness N]');
    process.exit(2);
  }
  const since = Date.parse(`${arg('since', '2026-10-27')}T00:00:00Z`);
  const perHarness = Number(arg('per-harness', '60'));
  const seen = new Set();
  const rows = [];
  const add = (texts, harness, from) => {
    for (const text of texts) {
      if (seen.has(text)) continue;
      seen.add(text);
      rows.push({kind: 'turn_end', id: `t_${crypto.createHash('sha256').update(text).digest('hex').slice(0, 16)}`, harness, text, from});
    }
  };
  for (const file of observedTranscripts(runsDir)) {
    const cell = path.basename(path.dirname(file));
    const harness = HARNESSES.find(h => cell.startsWith(h)) ?? 'unknown';
    add(lastReplies(readRows(file), harness), harness, `observe:${path.relative(runsDir, file)}`);
  }
  // Each harness's own session files: Antigravity keeps one transcript per conversation, named by its folder.
  const sessions = [
    ['claude', 'claude-code', (name, full) => name.endsWith('.jsonl') && !full.includes('/subagents/'), file => path.basename(file)],
    ['codex', 'codex', name => name.endsWith('.jsonl'), file => path.basename(file)],
    ['agy', 'antigravity', (name, full) => name === 'transcript.jsonl' && full.includes('/.system_generated/'),
      file => path.basename(path.resolve(file, '../../..'))],
  ];
  for (const [flag, harness, wanted, name] of sessions) {
    const dir = arg(flag);
    if (!dir) continue;
    const recent = files(dir, (n, full) => wanted(n, full) && fs.statSync(full).mtimeMs >= since);
    const replies = [];
    for (const file of recent.sort()) {
      const raw = readRows(file);
      if (personSession(raw, harness)) replies.push(...lastReplies(raw, harness).map(text => [text, `${flag}:${name(file)}`]));
    }
    for (const [text, from] of sample(replies, perHarness)) add([text], harness, from);
  }
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r)).join('\n') + '\n', {mode: 0o600});
  const per = rows.reduce((n, r) => ({...n, [r.harness]: (n[r.harness] ?? 0) + 1}), {});
  console.log(`${rows.length} distinct last replies -> ${out}: ${JSON.stringify(per)}`);
}
