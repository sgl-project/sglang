import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

for (const name of ['internlm/intern-s2-mobius', 'openbmb/minicpm5-2b']) {
  const source = readFileSync(new URL(`../../src/snippets/configs/${name}.jsx`, import.meta.url), 'utf8');
  const literal = source.slice(source.indexOf('export const config =') + 'export const config ='.length).trim().replace(/;\s*$/, '');
  const config = new Function(`return (${literal});`)();
  const normalize = config.playgroundFeatures.normalizeDeltas;
  test(`${name}: Xeon parser toggles survive normalization in both directions`, () => {
    for (const enabled of [false, true, false]) {
      const deltas = { parsers: { reasoning: enabled, toolCall: enabled }, attention: { tp: 8 }, speculative: 'dspark' };
      const cpu = normalize(deltas, {}, { hw: 'xeon' });
      assert.deepEqual(cpu, { parsers: deltas.parsers });
      assert.deepEqual(normalize(cpu, {}, { hw: 'xeon' }), cpu);
      assert.equal(normalize(deltas, {}, { hw: 'h200' }), deltas);
    }
  });
}
