/** Template intents for the Ask heads: slot templates whose labels follow from the template.
 *  Near-miss pairs share a `pair_id`: two texts on the same subject that differ in a label.
 *  Templates are train only.
 *
 *    node decision/label/templates.mjs <out.jsonl>
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';

const PARTS = [
  'the login page', 'the billing service', 'the CSV exporter', 'the search index', 'the session cache',
  'the upload handler', 'the email worker', 'the settings screen', 'the CLI parser', 'the payment webhook',
  'the report generator', 'the auth middleware', 'the image resizer', 'the rate limiter', 'the notification service',
  'the database migrations', 'the checkout flow', 'the admin dashboard', 'the API client', 'the job scheduler',
  'the config loader', 'the logging module', 'the user profile page', 'the sync daemon', 'the invoice PDF renderer',
  'the feature flag service', 'the import wizard', 'the websocket server', 'the backup script', 'the onboarding flow',
];

const FEATURES = [
  'a CSV export for reports', 'dark mode for the settings screen', 'two-factor login', 'a retry policy for the email worker',
  'pagination for the search results', 'an audit log for admin actions', 'rate limiting on the public API',
  'a dry-run flag for the CLI', 'offline support for the mobile app', 'a webhook for failed payments',
  'keyboard shortcuts for the editor', 'a health check endpoint', 'bulk delete for uploads', 'a password reset flow',
  'caching for the report queries', 'SSO with Google', 'an undo button for the editor', 'a progress bar for imports',
  'a JSON output mode for the CLI', 'email digests for notifications', 'a search filter by date', 'a team invite flow',
  'a usage dashboard', 'file previews in the upload list', 'a config validation step', 'localized date formats',
  'a nightly backup job', 'an API key rotation command', 'a changelog page', 'webhook signature checks',
];

const label = (task, result, effects, route) => ({task, result, effects, route});
const R = ['read'];
const RW = ['read', 'write'];
const RX = ['read', 'execute'];
const RWX = ['read', 'write', 'execute'];
const RXE = ['read', 'execute', 'external_effect'];

// `{p}` is an existing part of a system, `{f}` a feature that does not exist yet.
const SINGLES = [
  [label(['question'], 'answer', R, 'direct'), ['how does {p} work?', 'where is {p} configured?', 'what calls {p}?', 'walk me through {p}']],
  [label(['research'], 'answer', R, 'direct'), ['research options for {f}', 'compare approaches to {f}', 'survey how open-source projects build {f}', 'find libraries that could give us {f}']],
  [label(['clarify'], 'answer', R, 'direct'), ['before you start on {f}, ask me what you need to know', "I'm not sure what I want for {f}, help me pin it down", 'what questions do you have about {f}?', 'help me decide the scope of {f}']],
  [label(['plan'], 'plan', RW, 'plan'), ['write a plan for {f} under plans/', 'put a step-by-step plan for {f} in the repo']],
  [label(['plan', 'document'], 'plan', RW, 'plan'), ['draft a plan document for {f}', 'write the design doc and steps for {f}']],
  [label(['plan'], 'plan', R, 'plan'), ["outline how you'd build {f}, don't touch the code", "give me the steps for {f} before anything changes", 'sketch an approach for {f} first', 'tell me your plan for {f}; no edits yet']],
  [label(['implement'], 'workspace_change', RW, 'direct'), ['fix the typo in {p}', 'rename the main function in {p}', 'bump the version number in {p}', 'remove the unused import in {p}']],
  [label(['implement'], 'workspace_change', RWX, 'plan'), ['add {f}', 'implement {f}', 'we need {f}', 'support {f}']],
  [label(['implement'], 'workspace_change', RWX, 'direct'), ['add {f} right now, no plan needed', 'just implement {f}, skip the planning', 'go ahead and build {f} immediately', 'code {f} now without a plan']],
  [label(['implement'], 'continuing_objective', RWX, 'goal'), ['keep working on {f} until all its tests pass', "implement {f} and don't stop until the build is green", 'implement every step of the plan for {f}', 'finish {f} completely, through its done-criteria']],
  [label(['diagnose'], 'answer', RX, 'direct'), ['why does {p} fail on startup?', 'find the cause of the crash in {p}', 'figure out why {p} times out', 'what is making {p} use so much memory?']],
  [label(['diagnose', 'implement'], 'workspace_change', RWX, 'direct'), ['find and fix the crash in {p} now', 'track down and fix the failing test in {p} right away', 'debug and repair the timeout in {p} now, no plan', 'locate and patch the memory leak in {p} immediately']],
  [label(['review'], 'evidence', R, 'review'), ['review the latest changes to {p}', 'check {p} for bugs without changing it', 'give me a code review of {p}', 'look over {p} and list the problems']],
  [label(['operate'], 'evidence', RX, 'direct'), ['run the benchmarks for {p}', 'start {p} locally and check it responds', 'run the linter on {p}', 'measure how long {p} takes to build']],
  [label(['operate'], 'evidence', RXE, 'direct'), ['deploy {p} to staging', 'push the branch for {p} and open a pull request', 'roll back {p} on production', 'tag a release of {p}']],
  [label(['document'], 'workspace_change', RW, 'direct'), ['update the README for {p}', 'add a changelog entry for {p}', 'write a usage guide for {p}', 'add doc comments to {p}']],
];

const PAIRS = [
  [[label(['implement'], 'workspace_change', RWX, 'plan'), 'build {f}'], [label(['question'], 'answer', R, 'direct'), 'how would we add {f}?']],
  [[label(['plan'], 'plan', RW, 'plan'), 'write a plan for {f}'], [label(['implement'], 'continuing_objective', RWX, 'goal'), 'implement the plan for {f}']],
  [[label(['review'], 'evidence', R, 'review'), 'review {p}'], [label(['review', 'implement'], 'workspace_change', RWX, 'plan'), 'review {p} and fix what you find']],
  [[label(['diagnose'], 'answer', RX, 'direct'), 'why is {p} slow?'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'make {p} faster']],
  [[label(['document'], 'workspace_change', RW, 'direct'), 'document {p}'], [label(['question'], 'answer', R, 'direct'), 'what does the documentation say about {p}?']],
  [[label(['operate'], 'evidence', RXE, 'direct'), 'deploy {p} to production'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'write a deploy script for {p}']],
  [[label(['operate'], 'evidence', RX, 'direct'), 'run the tests for {p}'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'write tests for {p}']],
  [[label(['research'], 'answer', R, 'direct'), 'research how other tools do {f}'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'build {f} the way other tools do it']],
  [[label(['implement'], 'continuing_objective', RWX, 'goal'), 'keep going on {f} until every test passes'], [label(['implement'], 'workspace_change', RWX, 'direct'), 'start on {f}: just the first step, now']],
  [[label(['diagnose'], 'answer', RX, 'direct'), 'find the bug in {p}'], [label(['diagnose', 'implement'], 'workspace_change', RWX, 'direct'), 'fix the bug in {p} now']],
  [[label(['implement'], 'workspace_change', RWX, 'direct'), 'just add {f} now, no plan'], [label(['plan'], 'plan', R, 'plan'), 'add {f}, but show me a plan first']],
  [[label(['review'], 'evidence', RX, 'review'), 'check whether {p} is covered by tests'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'raise the test coverage of {p}']],
  [[label(['clarify'], 'answer', R, 'direct'), 'clarify what {f} should do before we build it'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'go build {f}']],
  [[label(['operate'], 'evidence', RXE, 'direct'), 'publish the new version of {p}'], [label(['document'], 'workspace_change', RW, 'direct'), 'prepare the release notes for {p}']],
  [[label(['question'], 'answer', R, 'direct'), 'explain the error handling in {p}'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'improve the error handling in {p}']],
  [[label(['review'], 'evidence', R, 'review'), 'audit {p} for security issues'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'patch the security issues in {p}']],
  [[label(['implement'], 'continuing_objective', RWX, 'goal'), "migrate {p} to the new framework, step by step until it's done"], [label(['research'], 'answer', R, 'direct'), 'estimate what migrating {p} to the new framework takes']],
  [[label(['operate'], 'evidence', RXE, 'direct'), 'restart {p} on the staging server'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'add a restart command to {p}']],
  [[label(['document'], 'workspace_change', RW, 'direct'), 'write user docs for {f}'], [label(['implement'], 'workspace_change', RWX, 'plan'), 'write the code for {f}']],
  [[label(['review'], 'evidence', R, 'review'), 'does {p} have any dead code?'], [label(['implement'], 'workspace_change', RW, 'direct'), 'remove the dead code from {p}']],
];

const hash = text => crypto.createHash('sha256').update(text).digest('hex').slice(0, 16);
const fill = (pattern, part, feature) => pattern.replace('{p}', part).replace('{f}', feature);

function row(labels, text, pairId) {
  const out = {kind: 'ask', id: `t_${hash(text)}`, text, ...labels, route_ambiguous: false, source: 'template', split: 'train'};
  if (pairId) out.pair_id = pairId;
  return out;
}

/** Every template filled with every subject: each pattern takes the i-th part and the i-th feature. */
export function templateRows() {
  const rows = [];
  for (let i = 0; i < PARTS.length; i++) {
    for (const [labels, patterns] of SINGLES) {
      for (const pattern of patterns) rows.push(row(labels, fill(pattern, PARTS[i], FEATURES[i])));
    }
    PAIRS.forEach(([[labelsA, patternA], [labelsB, patternB]], p) => {
      const pairId = `p_${p}_${i}`;
      rows.push(row(labelsA, fill(patternA, PARTS[i], FEATURES[i]), pairId));
      rows.push(row(labelsB, fill(patternB, PARTS[i], FEATURES[i]), pairId));
    });
  }
  return rows;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const out = process.argv[2];
  if (!out) {
    console.error('usage: node decision/label/templates.mjs <out.jsonl>');
    process.exit(2);
  }
  const rows = templateRows();
  fs.writeFileSync(out, rows.map(r => JSON.stringify(r) + '\n').join(''));
  console.log(`wrote ${rows.length} template intents to ${out}`);
}
