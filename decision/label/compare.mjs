/** Compares labelled `ask`, `rule` or `window` rows with what the two local models answer for the same texts.
 *  A report for a person to read, never a label.
 *
 *    node decision/label/compare.mjs <rows.jsonl> [--every N]    prints the report as JSON, for one kind of row
 *    node decision/label/compare.mjs <rule.jsonl> --intents <ask.jsonl> --practices <dir>
 */
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';
import {
  comparePrefills,
  explainedFromDecisionModel,
  inBatches,
  explainedFromLlm,
  prefillFromDecisionModel,
  prefillFromLlm,
  relevantRulesFromDecisionModel,
  relevantRulesFromLlm,
} from './prefill.mjs';
import {readJsonl} from './jsonl.mjs';
import {loadRules} from './practices.mjs';

const MODELS = {decision_model: prefillFromDecisionModel, llm: prefillFromLlm};
const FIELDS = ['task', 'result', 'effects', 'route'];

export async function compareRows(rows, options = {}) {
  const answers = {};
  for (const [kind, prefill] of Object.entries(MODELS)) {
    answers[kind] = await inBatches(rows, row => prefill(row.text, options));
  }
  const agree = Object.fromEntries(Object.keys(MODELS).map(kind => [kind, Object.fromEntries(FIELDS.map(f => [f, 0]))]));
  const disagreements = [];
  rows.forEach((row, i) => {
    const fields = new Set();
    for (const kind of Object.keys(MODELS)) {
      const same = comparePrefills(row, answers[kind][i]);
      for (const field of FIELDS) same[field] ? agree[kind][field]++ : fields.add(field);
    }
    if (fields.size > 0) {
      disagreements.push({
        id: row.id,
        text: row.text,
        fields: FIELDS.filter(f => fields.has(f)),
        label: Object.fromEntries(FIELDS.map(f => [f, row[f]])),
        decision_model: answers.decision_model[i],
        llm: answers.llm[i],
      });
    }
  });
  return {rows: rows.length, agree, disagreements};
}

const WINDOW_MODELS = {decision_model: explainedFromDecisionModel, llm: explainedFromLlm};

export async function compareWindowRows(rows, options = {}) {
  const answers = {};
  for (const [kind, judge] of Object.entries(WINDOW_MODELS)) {
    answers[kind] = await inBatches(rows, row => judge(row.requirement, row.window, options));
  }
  const agree = Object.fromEntries(Object.keys(WINDOW_MODELS).map(kind => [kind, rows.filter((row, i) => answers[kind][i] === row.explained).length]));
  const disagreements = rows
    .map((row, i) => ({id: row.id, explained: row.explained, decision_model: answers.decision_model[i], llm: answers.llm[i]}))
    .filter(d => d.decision_model !== d.explained || d.llm !== d.explained);
  return {rows: rows.length, agree, disagreements};
}

const RULE_MODELS = {decision_model: relevantRulesFromDecisionModel, llm: relevantRulesFromLlm};

/** One call per intent and model, covering all of that intent's rule rows. */
export async function compareRuleRows(rows, intentTexts, rules, options = {}) {
  const byAsk = new Map();
  for (const row of rows) byAsk.set(row.ask, [...(byAsk.get(row.ask) ?? []), row]);
  const whenOf = new Map(rules.map(rule => [rule.id, rule.when]));
  const answers = {};
  for (const [kind, judge] of Object.entries(RULE_MODELS)) {
    const asks = [...byAsk.keys()];
    const candidates = ask => byAsk.get(ask).map(row => ({id: row.rule, when: whenOf.get(row.rule) ?? row.rule}));
    const said = await inBatches(asks, ask => judge(intentTexts.get(ask), candidates(ask), options));
    answers[kind] = new Map(asks.map((ask, i) => [ask, said[i]]));
  }
  const said = (kind, row) => answers[kind].get(row.ask)?.has(row.rule) ?? null;
  const agree = Object.fromEntries(Object.keys(RULE_MODELS).map(kind => [kind, rows.filter(row => said(kind, row) === row.relevant).length]));
  const disagreements = rows
    .map(row => ({id: row.id, ask: row.ask, rule: row.rule, relevant: row.relevant, decision_model: said('decision_model', row), llm: said('llm', row)}))
    .filter(d => d.decision_model !== d.relevant || d.llm !== d.relevant);
  return {rows: rows.length, agree, disagreements};
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [file, flag, value, , practices] = process.argv.slice(2);
  if (!file) {
    console.error('usage: node decision/label/compare.mjs <rows.jsonl> [--every N]');
    process.exit(2);
  }
  const step = flag === '--every' ? Number(value) : 1;
  const rows = fs
    .readFileSync(file, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(line => JSON.parse(line))
    .filter((row, i) => i % step === 0);
  const windows = rows.filter(row => row.kind === 'window');
  const ruleRows = rows.filter(row => row.kind === 'rule');
  let report;
  if (ruleRows.length > 0) {
    const intents = new Map(readJsonl(value).map(row => [row.id, row.text]));
    report = await compareRuleRows(ruleRows, intents, loadRules(practices));
  } else {
    report = windows.length > 0 ? await compareWindowRows(windows) : await compareRows(rows.filter(row => row.kind === 'ask'));
  }
  console.log(JSON.stringify(report, null, 1));
}
