/** The labelling page: a local server on 127.0.0.1 with an intent view and a window view.
 *  It reads its queues from, and writes its rows to, the private folder given on the command line.
 *
 *    node sense/ask/page.mjs --private ~/.fab7/sense-private [--practices <dir>] [--port 4610]
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {appendJsonl, readJsonl} from '../core/jsonl.mjs';
import {loadRules} from './practices.mjs';
import {cachedPrefill, prefillBoth} from './prefill.mjs';
import {openPrivateDir} from '../core/private.mjs';
import {askRows, windowRow} from './rows.mjs';
import {validateLabelRow} from '../core/schema.mjs';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_PRACTICES = path.resolve(DIR, '..', '..', '..', 'fab7', 'products', 'ringframe', 'config', 'deltas', 'practices');

function unlabelled(queueFile, labelFile) {
  const done = new Set(readJsonl(labelFile).map(row => row.id));
  return readJsonl(queueFile).filter(item => !done.has(item.id));
}

async function readBody(req) {
  let raw = '';
  for await (const chunk of req) raw += chunk;
  return JSON.parse(raw || '{}');
}

/** Only this machine's own page may talk to the server: a page elsewhere, or a DNS name rebound to
 *  127.0.0.1, must not read the queue or write labels. */
function fromThisPage(req, port) {
  const hosts = [`127.0.0.1:${port}`, `localhost:${port}`];
  if (!hosts.includes(req.headers.host)) return false;
  if (req.method !== 'POST') return true;
  const origin = req.headers.origin;
  return String(req.headers['content-type']).startsWith('application/json') && (!origin || hosts.some(h => origin === `http://${h}`));
}

function send(res, status, body, type = 'application/json') {
  res.writeHead(status, {'Content-Type': type});
  res.end(type === 'application/json' ? JSON.stringify(body) : body);
}

/** Refuses a write the person has not confirmed, or a row the schema rejects; otherwise appends. */
function writeConfirmed(res, body, buildRows) {
  if (body.confirmed !== true) return send(res, 409, {error: 'not confirmed'});
  const rowsByFile = buildRows();
  const errors = Object.values(rowsByFile).flat().flatMap(validateLabelRow);
  if (errors.length > 0) return send(res, 400, {errors});
  for (const [file, rows] of Object.entries(rowsByFile)) appendJsonl(file, rows);
  send(res, 200, {written: Object.values(rowsByFile).flat().length});
}

export async function startLabelServer({privateDir, practicesDir = DEFAULT_PRACTICES, port = 4610, prefill = prefillBoth}) {
  privateDir = openPrivateDir(privateDir);
  const file = name => path.join(privateDir, name);
  const rules = loadRules(practicesDir);
  const pageHtml = fs.readFileSync(path.join(DIR, 'page.html'), 'utf8');

  const server = http.createServer(async (req, res) => {
    try {
      if (!fromThisPage(req, server.address().port)) return send(res, 403, {error: 'not from this page'});
      const route = `${req.method} ${new URL(req.url, 'http://127.0.0.1').pathname}`;
      if (route === 'GET /') return send(res, 200, pageHtml, 'text/html; charset=utf-8');
      if (route === 'GET /api/intents') {
        return send(res, 200, {items: unlabelled(file('queue/intents.jsonl'), file('labels/ask.jsonl')), rules});
      }
      if (route === 'GET /api/windows') {
        return send(res, 200, {items: unlabelled(file('queue/windows.jsonl'), file('labels/window.jsonl'))});
      }
      if (route === 'POST /api/prefill') {
        const {id, text} = await readBody(req);
        const shown = (id && cachedPrefill(privateDir, id)) ?? (await prefill(text));
        return send(res, 200, {...shown, confirmed: false});
      }
      if (route === 'POST /api/ask') {
        const body = await readBody(req);
        return writeConfirmed(res, body, () => {
          const {ask, rules: ruleRows} = askRows(body.item, body.labels, body.ticks ?? {});
          return {[file('labels/ask.jsonl')]: [ask], [file('labels/rule.jsonl')]: ruleRows};
        });
      }
      if (route === 'POST /api/window') {
        const body = await readBody(req);
        return writeConfirmed(res, body, () => ({[file('labels/window.jsonl')]: [windowRow(body.item, body.explained)]}));
      }
      send(res, 404, {error: 'not found'});
    } catch (e) {
      send(res, 500, {error: e.message});
    }
  });
  return new Promise(resolve => server.listen(port, '127.0.0.1', () => resolve(server)));
}

function argValue(args, name) {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const privateDir = argValue(args, '--private');
  if (!privateDir) {
    console.error('usage: node sense/ask/page.mjs --private <dir> [--practices <dir>] [--port 4610]');
    process.exit(2);
  }
  const server = await startLabelServer({
    privateDir,
    practicesDir: argValue(args, '--practices') ?? DEFAULT_PRACTICES,
    port: Number(argValue(args, '--port') ?? 4610),
  });
  console.log(`labelling page on http://127.0.0.1:${server.address().port}, writing to ${path.resolve(privateDir)}/labels`);
}
