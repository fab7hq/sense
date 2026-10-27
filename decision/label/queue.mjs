/** Builds the labelling page's intent queue from RingFrame Ask records and from what the person
 *  typed in Claude Code, kept only when the decision model reads it as a request.
 *
 *    node decision/label/queue.mjs <private-dir> [--asks <dir>]... [--transcripts <claude-projects-dir>] [--codex <codex-sessions-dir>]
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import {fileURLToPath} from 'node:url';
import {isRequest, isRequestFromLlm} from './prefill.mjs';
import {openPrivateDir} from './private.mjs';

export const intentId = text => `a_${crypto.createHash('sha256').update(text).digest('hex').slice(0, 16)}`;

/** One intent per distinct non-empty `source.txt` under an `.fab7/rf/asks` folder. */
export function intentsFromAsks(asksDir) {
  const seen = new Set();
  const intents = [];
  for (const ask of fs.readdirSync(asksDir).sort()) {
    const file = path.join(asksDir, ask, 'source.txt');
    if (!fs.existsSync(file)) continue;
    const text = fs.readFileSync(file, 'utf8').trim();
    if (!text || seen.has(text)) continue;
    seen.add(text);
    intents.push({id: intentId(text), text, from: ask});
  }
  return intents;
}

/** The text a person typed in a Claude Code transcript row, or null for anything else. */
function typedText(line) {
  let row;
  try {
    row = JSON.parse(line);
  } catch {
    return null;
  }
  if (row.type !== 'user' || row.isMeta || row.isSidechain || row.entrypoint !== 'cli') return null;
  const content = row.message?.content;
  const text = typeof content === 'string' ? content : Array.isArray(content) ? content.filter(c => c.type === 'text').map(c => c.text).join(' ') : '';
  const trimmed = text.trim();
  // Commands, their output and pasted tool output start with a tag; a request has a few words at least.
  if (!trimmed || trimmed.startsWith('<') || trimmed.startsWith('[Request interrupted') || trimmed.split(/\s+/).length < 3) return null;
  return trimmed;
}

/** One intent per distinct message typed in the session files directly under each project folder.
 *  Files are read line by line: a long session's file can pass Node's largest string. */
export async function intentsFromTranscripts(projectsDir) {
  const seen = new Set();
  const intents = [];
  for (const project of fs.readdirSync(projectsDir).sort()) {
    const dir = path.join(projectsDir, project);
    if (!fs.statSync(dir).isDirectory()) continue;
    for (const file of fs.readdirSync(dir).filter(f => f.endsWith('.jsonl')).sort()) {
      const lines = readline.createInterface({input: fs.createReadStream(path.join(dir, file)), crlfDelay: Infinity});
      for await (const line of lines) {
        const text = typedText(line);
        if (!text || seen.has(text)) continue;
        seen.add(text);
        intents.push({id: intentId(text), text, from: `claude:${project}/${file.replace(/\.jsonl$/, '')}`});
      }
    }
  }
  return intents;
}

/** What a person typed in a Codex session row, or null for internal context, other roles and anything else. */
function codexTypedText(line) {
  let row;
  try {
    row = JSON.parse(line);
  } catch {
    return null;
  }
  const payload = row.payload ?? {};
  let text = '';
  if (row.type === 'response_item' && payload.type === 'message' && payload.role === 'user') {
    text = (payload.content ?? []).filter(c => c.type === 'input_text').map(c => c.text).join(' ');
  } else if (row.type === 'event_msg' && payload.type === 'user_message') {
    text = payload.message ?? '';
  }
  const trimmed = text.trim();
  if (!trimmed || trimmed.startsWith('<') || trimmed.split(/\s+/).length < 3) return null;
  return trimmed;
}

function sessionFiles(dir) {
  return fs.readdirSync(dir, {withFileTypes: true}).sort((a, b) => a.name.localeCompare(b.name)).flatMap(entry => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return sessionFiles(full);
    return entry.name.endsWith('.jsonl') ? [full] : [];
  });
}

/** One intent per distinct message typed in the Codex session files under `sessionsDir`. */
export async function intentsFromCodex(sessionsDir) {
  const seen = new Set();
  const intents = [];
  for (const file of sessionFiles(sessionsDir)) {
    const lines = readline.createInterface({input: fs.createReadStream(file), crlfDelay: Infinity});
    const from = `codex:${path.relative(sessionsDir, file).replace(/\.jsonl$/, '')}`;
    for await (const line of lines) {
      const text = codexTypedText(line);
      if (!text || seen.has(text)) continue;
      seen.add(text);
      intents.push({id: intentId(text), text, from});
    }
  }
  return intents;
}

export async function onlyRequests(intents, options = {}, judge = isRequest) {
  const kept = [];
  for (const intent of intents) if (await judge(intent.text, options).catch(() => false)) kept.push(intent);
  return kept;
}

/** Appends the intents whose id is not queued yet; returns how many were added. */
export function addIntents(queueFile, intents) {
  const queued = fs.existsSync(queueFile)
    ? new Set(fs.readFileSync(queueFile, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line).id))
    : new Set();
  const fresh = intents.filter(intent => !queued.has(intent.id) && queued.add(intent.id));
  fs.mkdirSync(path.dirname(queueFile), {recursive: true, mode: 0o700});
  fs.appendFileSync(queueFile, fresh.map(intent => JSON.stringify(intent) + '\n').join(''));
  return fresh.length;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [privateDir, ...args] = process.argv.slice(2);
  if (!privateDir || args.length === 0) {
    console.error('usage: node decision/label/queue.mjs <private-dir> [--asks <dir>]... [--transcripts <claude-projects-dir>] [--codex <codex-sessions-dir>]');
    process.exit(2);
  }
  const queueFile = path.join(openPrivateDir(privateDir), 'queue', 'intents.jsonl');
  for (let i = 0; i < args.length; i += 2) {
    const [flag, dir] = [args[i], args[i + 1]];
    if (flag === '--asks') {
      console.log(`${dir}: ${addIntents(queueFile, intentsFromAsks(dir))} new intents`);
    } else if (flag === '--transcripts') {
      const typed = await intentsFromTranscripts(dir);
      const requests = await onlyRequests(typed);
      console.log(`${dir}: ${typed.length} typed, ${requests.length} requests, ${addIntents(queueFile, requests)} new intents`);
    } else if (flag === '--codex') {
      const typed = await intentsFromCodex(dir);
      const requests = await onlyRequests(typed, {}, isRequestFromLlm);
      console.log(`${dir}: ${typed.length} typed, ${requests.length} requests, ${addIntents(queueFile, requests)} new intents`);
    }
  }
}
