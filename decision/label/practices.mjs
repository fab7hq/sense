/** Reads the candidate practice rules for the intent view from RingFrame's practice deltas. */
import fs from 'node:fs';
import path from 'node:path';
import {parse} from 'smol-toml';

export function loadRules(practicesDir) {
  const files = fs.readdirSync(practicesDir).filter(file => file.endsWith('.toml')).sort();
  return files.flatMap(file => {
    const doc = parse(fs.readFileSync(path.join(practicesDir, file), 'utf8'));
    return (doc.entries ?? []).map(entry => ({
      id: entry.id,
      label: entry.label,
      domain: doc.domain,
      task: entry.applies_to?.task ?? [],
      // The practices carry no `when` line yet, so their directive text stands in for it.
      when: entry.when ?? entry.text,
    }));
  });
}

export function candidateRules(rules, tasks) {
  return rules.filter(rule => rule.task.some(task => tasks.includes(task)));
}
