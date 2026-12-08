import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(new URL('../../src/snippets/autoregressive/llama31-deployment.jsx', import.meta.url), 'utf8');
const setupEnd = source.indexOf('  const [values, setValues]');
const commandStart = source.indexOf('  const handleRadioChange');
const commandEnd = source.indexOf('  // Styles', commandStart);
const render = new Function('selection', `
  ${source.slice(0, setupEnd).replace(/^export /, '')}
  const values = { ...getInitialState(), ...selection };
  let updated;
  const setValues = updater => { updated = updater(values); };
  ${source.slice(commandStart, commandEnd)}
  return { generateCommand, getDisplayOptions,
    update: (name, value) => { handleRadioChange(name, value); return updated; } };
};
return Llama31Deployment();
`);

test('BMG uses aligned BF16 models even when a stale FP8 selection is supplied', () => {
  for (const modelsize of ['8b', '70b']) {
    const state = { hardware: 'arc_b', modelsize, category: 'instruct', quantization: 'fp8' };
    const command = render(state).generateCommand();
    assert.match(command, new RegExp(`meta-llama/Llama-3.1-${modelsize.toUpperCase()}-Instruct`));
    assert.doesNotMatch(command, /amd\/|--quantization fp8/);
    assert.ok(command.includes(`--tp ${modelsize === '70b' ? 8 : 1}`));
    assert.equal(render(state).getDisplayOptions(state).quantization.items.find(item => item.id === 'fp8').disabled, true);
  }
});

test('BMG model size and hardware switching remain reversible', () => {
  const bmg = render({ modelsize: '70b', quantization: 'fp8' }).update('hardware', 'arc_b');
  assert.equal(bmg.quantization, 'bf16');
  const small = render(bmg).update('modelsize', '8b');
  const large = render(small).update('modelsize', '70b');
  assert.equal(render(bmg).generateCommand(), render(large).generateCommand());
  assert.equal(render(large).update('hardware', 'h100').hardware, 'h100');
});

test('Llama3.3 BMG excludes AMD FP8 while retaining its required memory budget', () => {
  const source33 = readFileSync(new URL('../../src/snippets/autoregressive/llama33-70b-deployment.jsx', import.meta.url), 'utf8');
  const start = source33.indexOf('  // Generate command');
  const end = source33.indexOf('  // Styles', start);
  const command = new Function('values', `${source33.slice(start, end)}; return generateCommand();`);
  const bmg = command({ hardware: 'arc_b', quantization: 'fp8', toolcall: 'enabled' });
  assert.match(bmg, /--model-path meta-llama\/Llama-3.3-70B-Instruct/);
  assert.match(bmg, /--tp 8/);
  assert.match(bmg, /--mem-fraction-static 0.85/);
  assert.doesNotMatch(bmg, /amd\//);
  assert.match(command({ hardware: 'mi300x', quantization: 'fp8' }), /amd\/Llama-3.3-70B-Instruct-FP8-KV/);
});
