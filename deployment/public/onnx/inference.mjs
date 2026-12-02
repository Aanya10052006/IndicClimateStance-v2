import * as ort from './ort.wasm.min.mjs';
import {Tokenizer} from './tokenizers.mjs';

const labels = ['AGAINST', 'FAVOR', 'NONE'];
const get = async (file, type) => {
  const response = await fetch(new URL(file, import.meta.url));
  if (!response.ok) throw new Error('Could not download ' + file);
  return response[type]();
};

export async function loadModel(onProgress) {
  const [definition, config, parts] = await Promise.all([
    get('tokenizer.json', 'json'),
    get('tokenizer_config.json', 'json'),
    get('weights.json', 'json'),
  ]);
  const tokenizer = new Tokenizer(definition, config);
  const total = parts.reduce((sum, [, size]) => sum + size, 0);
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const [name, size] of parts) {
    const chunk = await get(name, 'arrayBuffer');
    if (chunk.byteLength !== size) throw new Error('Incomplete model download');
    bytes.set(new Uint8Array(chunk), offset);
    offset += size;
    onProgress(offset / total);
  }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
  const session = await ort.InferenceSession.create(bytes, {executionProviders: ['wasm']});
  return async text => {
    const encoded = tokenizer.encode(text);
    const ids = encoded.ids.length > 128
      ? [...encoded.ids.slice(0, 127), encoded.ids.at(-1)]
      : encoded.ids;
    const shape = [1, ids.length];
    const {logits} = await session.run({
      input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), shape),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), shape),
    });
    const highest = Math.max(...logits.data);
    const scores = Array.from(logits.data, value => Math.exp(value - highest));
    const sum = scores.reduce((total, value) => total + value, 0);
    return labels.map((label, index) => ({label, score: scores[index] / sum}));
  };
}
