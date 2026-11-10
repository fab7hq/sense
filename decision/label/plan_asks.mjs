/** The owner's Asks since a day, from RingFrame's Ask records, each with the plans its workspace held when it was
 *  asked (from git and the plans on disk), as the plan head's candidates (plans/sense-harden/spec/plan-pick.md §1).
 *
 *    node decision/label/plan_asks.mjs <private-dir> --since 2026-10-27 <workspace>...
 *    node decision/label/plan_asks.mjs <private-dir> --typed <intents.jsonl> <claude-projects-dir> <workspace>
 *
 *  Writes <private-dir>/queue/plan_asks.jsonl, or for `--typed` (the requests typed in the workspace's Claude Code
 *  sessions, as the labelling queue holds them) <private-dir>/queue/plan_typed.jsonl.
 */
import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {intentId} from './queue.mjs';
import {openPrivateDir} from './private.mjs';

const CROCKFORD = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
const PARAGRAPH_CHARS = 300;

/** When an Ask was made: its ULID's first ten characters, in ms since the epoch. */
export function askTime(askId) {
  return [...askId.replace(/^ask_/, '').slice(0, 10).toUpperCase()].reduce((ms, c) => ms * 32 + CROCKFORD.indexOf(c), 0);
}

/** `<slug>: <title>: <first paragraph after the title>`, the paragraph cut to 300 characters. */
export function candidateText(slug, markdown) {
  const lines = markdown.split('\n');
  const at = lines.findIndex(line => line.startsWith('# '));
  const title = at >= 0 ? lines[at].slice(2).trim() : slug;
  const rest = lines.slice(at + 1);
  const start = rest.findIndex(line => line.trim() !== '');
  const end = start < 0 ? 0 : rest.slice(start).findIndex(line => line.trim() === '');
  const paragraph = start < 0 ? '' : rest.slice(start, end < 0 ? undefined : start + end).map(l => l.trim()).join(' ');
  return `${slug}: ${title}: ${paragraph.slice(0, PARAGRAPH_CHARS)}`;
}

const git = (ws, ...args) => {
  try {
    return execFileSync('git', ['-C', ws, ...args], {encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore']});
  } catch {
    return ''; // no commit yet
  }
};

/** The plans the workspace held at `ms`: each `plans/<slug>/plan.md` of its last commit before then, and each on disk
 *  whose plan.md was made by then (a plan is often asked about before it is committed). By slug. */
export function plansAt(ws, ms) {
  const plans = new Map();
  const commit = git(ws, 'rev-list', '-1', `--before=${new Date(ms).toISOString()}`, 'HEAD').trim();
  if (commit) {
    for (const file of git(ws, 'ls-tree', '-r', '--name-only', commit, 'plans/').split('\n')) {
      const slug = /^plans\/([^/]+)\/plan\.md$/.exec(file)?.[1];
      if (slug) plans.set(slug, git(ws, 'show', `${commit}:plans/${slug}/plan.md`));
    }
  }
  const dir = path.join(ws, 'plans');
  for (const slug of fs.existsSync(dir) ? fs.readdirSync(dir) : []) {
    const file = path.join(dir, slug, 'plan.md');
    if (!plans.has(slug) && fs.existsSync(file) && fs.statSync(file).birthtimeMs <= ms) plans.set(slug, fs.readFileSync(file, 'utf8'));
  }
  return [...plans.keys()].sort().map(slug => {
    const candidate = candidateText(slug, plans.get(slug));
    return {slug, title: candidate.split(': ')[1], candidate};
  });
}

const typedText = content =>
  (typeof content === 'string' ? content : Array.isArray(content) ? content.filter(c => c.type === 'text').map(c => c.text).join(' ') : '').trim();

/** When words were typed in a Claude Code session: the first user row with them, in ms; null if none. */
export function typedAt(rows, text) {
  const row = rows.find(r => r.type === 'user' && typedText(r.message?.content) === text.trim());
  return row ? Date.parse(row.timestamp) : null;
}

/** The workspace's Asks made at or after `sinceMs`, with their plans then. */
export function planAsks(ws, sinceMs) {
  const asks = path.join(ws, '.fab7', 'rf', 'asks');
  if (!fs.existsSync(asks)) return [];
  return fs.readdirSync(asks).sort()
    .filter(id => askTime(id) >= sinceMs && fs.existsSync(path.join(asks, id, 'source.txt')))
    .map(id => {
      const text = fs.readFileSync(path.join(asks, id, 'source.txt'), 'utf8').trim();
      return {id: intentId(text), text, from: id, workspace: path.basename(ws), time: new Date(askTime(id)).toISOString(), plans: plansAt(ws, askTime(id))};
    })
    .filter(a => a.text);
}

/** A session file's user rows, read in chunks: a long session's file can pass Node's largest string. */
function userRows(file) {
  if (!fs.existsSync(file)) return [];
  const rows = [];
  const fd = fs.openSync(file, 'r');
  const buf = Buffer.alloc(1 << 24);
  let rest = '';
  for (let n; (n = fs.readSync(fd, buf, 0, buf.length, null)) > 0;) {
    const lines = (rest + buf.toString('utf8', 0, n)).split('\n');
    rest = lines.pop();
    for (const line of lines) {
      if (!line.includes('"type":"user"')) continue;
      try { rows.push(JSON.parse(line)); } catch { /* a torn line */ }
    }
  }
  fs.closeSync(fd);
  return rows;
}

/** The requests typed in the workspace's Claude Code sessions, each with its time and the plans held then. */
export function typedAsks(intents, projectsDir, ws) {
  const folder = ws.replaceAll('/', '-');
  const sessions = new Map();
  return intents
    .filter(i => i.from.startsWith(`claude:${folder}/`))
    .map(i => {
      const file = path.join(projectsDir, `${i.from.slice('claude:'.length)}.jsonl`);
      if (!sessions.has(file)) sessions.set(file, userRows(file));
      const at = typedAt(sessions.get(file), i.text);
      return at && {id: i.id, text: i.text, from: i.from, workspace: path.basename(ws), time: new Date(at).toISOString(), plans: plansAt(ws, at)};
    })
    .filter(Boolean);
}

if (process.argv[1] === fileURLToPath(import.meta.url) && process.argv[3] === '--typed') {
  const [privateDir, , intentsFile, projectsDir, ws] = process.argv.slice(2);
  const intents = fs.readFileSync(intentsFile, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l));
  const rows = typedAsks(intents, projectsDir, path.resolve(ws));
  const out = path.join(openPrivateDir(privateDir), 'queue', 'plan_typed.jsonl');
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r)).join('\n') + '\n', {mode: 0o600});
  const sizes = rows.map(r => r.plans.length);
  console.log(`${rows.length} typed requests -> ${out}; plans per request ${Math.min(...sizes)}–${Math.max(...sizes)}, ${sizes.filter(n => n >= 20).length} with 20+`);
} else if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [privateDir, flag, since, ...workspaces] = process.argv.slice(2);
  if (!privateDir || flag !== '--since' || !since || workspaces.length === 0) {
    console.error('usage: plan_asks.mjs <private-dir> --since <YYYY-MM-DD> <workspace>...');
    process.exit(2);
  }
  const out = path.join(openPrivateDir(privateDir), 'queue', 'plan_asks.jsonl');
  const rows = workspaces.flatMap(ws => planAsks(path.resolve(ws), Date.parse(`${since}T00:00:00Z`)));
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r)).join('\n') + '\n', {mode: 0o600});
  const per = rows.reduce((n, r) => ({...n, [r.workspace]: (n[r.workspace] ?? 0) + 1}), {});
  console.log(`${rows.length} Asks -> ${out}: ${JSON.stringify(per)}; plans per Ask: ${rows.map(r => r.plans.length).join(' ')}`);
}
