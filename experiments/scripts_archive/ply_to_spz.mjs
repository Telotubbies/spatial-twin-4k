import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

// Import @sparkjsdev/spark from digital-twin-web/node_modules
const sparkUrl = new URL('../digital-twin-web/node_modules/@sparkjsdev/spark/dist/spark.module.js', import.meta.url);
const { transcodeSpz } = await import(sparkUrl.href);

const [inPath, outPath, maxShArg, fracBitsArg, opacArg] = process.argv.slice(2);
if (!inPath || !outPath) {
  console.error('Usage: node scripts/ply_to_spz.mjs <input.ply> <output.spz> [maxSh=3] [fractionalBits=12] [opacityThreshold=0.05]');
  process.exit(1);
}

const maxSh = maxShArg ? parseInt(maxShArg, 10) : 3;
const fractionalBits = fracBitsArg ? parseInt(fracBitsArg, 10) : 12;
const opacityThreshold = opacArg ? parseFloat(opacArg) : 0.05;

const t0 = Date.now();
const buf = fs.readFileSync(inPath);
console.log(`Reading ${path.basename(inPath)} (${(buf.length / 1e6).toFixed(2)} MB)...`);

const { fileBytes, clippedCount } = await transcodeSpz({
  inputs: [{ fileBytes: new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength), pathOrUrl: path.basename(inPath) }],
  maxSh,
  fractionalBits,
  opacityThreshold,
  version: 3,
});

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, Buffer.from(fileBytes));
const ratio = buf.length / fileBytes.length;
console.log(
  `Wrote ${outPath} (${(fileBytes.length / 1e6).toFixed(2)} MB, ${ratio.toFixed(1)}x compression, clipped=${clippedCount}) in ${((Date.now() - t0) / 1000).toFixed(1)}s`
);
