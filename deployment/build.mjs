import {createHash} from 'node:crypto';
import {readFile, writeFile} from 'node:fs/promises';

const manifest = JSON.parse(await readFile(new URL('./assets.json', import.meta.url), 'utf8'));
const source = process.env.MODEL_ASSET_BASE_URL;
if (!source) throw new Error('Set MODEL_ASSET_BASE_URL to the HTTPS directory hosting the pinned ONNX assets.');
const base = new URL(source.endsWith('/') ? source : source + '/');
if (base.protocol !== 'https:') throw new Error('MODEL_ASSET_BASE_URL must use HTTPS.');
for (const [name, expected] of Object.entries(manifest)) {
  const response = await fetch(new URL(name, base), {signal: AbortSignal.timeout(120_000)});
  if (!response.ok) throw new Error('Could not download ' + name + ' (HTTP ' + response.status + ')');
  const bytes = Buffer.from(await response.arrayBuffer());
  if (createHash('sha256').update(bytes).digest('hex') !== expected) {
    throw new Error('Checksum mismatch for ' + name);
  }
  await writeFile(new URL('./public/onnx/' + name, import.meta.url), bytes);
  console.log('Verified ' + name);
}
