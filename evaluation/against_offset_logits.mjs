// Local-file-only inference using the same assets and preprocessing as deployment.
import {readFile} from 'node:fs/promises';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';

const root = resolve(process.argv[2]);
const {Tokenizer} = await import(pathToFileURL(join(root, 'tokenizers.mjs')));
const ort = await import(pathToFileURL(join(root, 'ort.wasm.min.mjs')));
const json = async name => JSON.parse(await readFile(join(root, name), 'utf8'));
const tokenizer = new Tokenizer(await json('tokenizer.json'), await json('tokenizer_config.json'));
const parts = await json('weights.json');
const weights = await Promise.all(parts.map(async ([name, size]) => {
  const bytes = await readFile(join(root, name));
  if (bytes.length !== size) throw new Error('Incomplete model file');
  return bytes;
}));
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = pathToFileURL(root + '/').href;
const session = await ort.InferenceSession.create(Buffer.concat(weights), {executionProviders: ['wasm']});
const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const rows = [];
for (const text of JSON.parse(Buffer.concat(chunks).toString('utf8'))) {
  const encoded = tokenizer.encode(text).ids;
  const ids = encoded.length > 128 ? [...encoded.slice(0, 127), encoded.at(-1)] : encoded;
  const shape = [1, ids.length];
  const {logits} = await session.run({
    input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), shape),
  });
  rows.push(Array.from(logits.data));
}
console.log(JSON.stringify(rows));
