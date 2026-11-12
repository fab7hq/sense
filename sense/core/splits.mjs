/** The split a row's key falls in. */
import crypto from 'node:crypto';

/** 60% train, 15% calibration, 25% test, fixed by the key's SHA-256. */
export function splitFor(key) {
  const bucket = crypto.createHash('sha256').update(key).digest().readUInt32BE(0) % 100;
  if (bucket < 60) return 'train';
  return bucket < 75 ? 'calibration' : 'test';
}
