/** Builds label rows from what the person chose on the labelling page. */
import crypto from 'node:crypto';

/** 60% train, 15% calibration, 25% test, fixed by the key's SHA-256. */
export function splitFor(key) {
  const bucket = crypto.createHash('sha256').update(key).digest().readUInt32BE(0) % 100;
  if (bucket < 60) return 'train';
  return bucket < 75 ? 'calibration' : 'test';
}

/** One `ask` row and one `rule` row per candidate rule; a rule pair follows its intent's split. */
export function askRows(item, labels, ticks, source = 'owner') {
  const split = splitFor(item.id);
  const ask = {
    kind: 'ask',
    id: item.id,
    text: item.text,
    task: labels.task,
    result: labels.result,
    effects: labels.effects,
    route: labels.route,
    route_ambiguous: labels.route_ambiguous === true,
    source,
    split,
  };
  if (ask.route_ambiguous) ask.accepted_routes = labels.accepted_routes;
  if (item.from) ask.from = item.from;
  const rules = Object.entries(ticks).map(([rule, relevant]) => ({
    kind: 'rule',
    id: `r_${item.id}_${rule}`,
    ask: item.id,
    rule,
    relevant: relevant === true,
    source,
    split,
  }));
  return {ask, rules};
}

/** One `window` row; all of a requirement's windows share a split. */
export function windowRow(item, explained, source = 'owner') {
  return {
    kind: 'window',
    id: item.id,
    eval: item.eval,
    requirement_id: item.requirement_id,
    requirement: item.requirement,
    window_id: item.window_id,
    window: item.window,
    dag: item.dag,
    explained,
    source,
    split: splitFor(`${item.eval}:${item.requirement_id}`),
  };
}
