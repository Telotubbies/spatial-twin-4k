import fs from 'node:fs';
import { transcodeSpz } from '@sparkjsdev/spark';
const b = fs.readFileSync("c:\\Users\\Gigabyte\\Downloads\\demo\\outputs\\qa_loop\\v4_final_solid\\cab_v4_final_solid.ply");
const { fileBytes } = await transcodeSpz({
  inputs: [{ fileBytes: new Uint8Array(b.buffer, b.byteOffset, b.byteLength), pathOrUrl: 'm.ply' }],
  maxSh: 3, fractionalBits: 13, opacityThreshold: 0.015, version: 3,
});
fs.writeFileSync("c:\\Users\\Gigabyte\\Downloads\\demo\\outputs\\qa_loop\\v4_final_solid\\cab_v4_final_solid.spz", Buffer.from(fileBytes));
console.log('SPZ v3:', (fileBytes.length/1e6).toFixed(2), 'MB');
