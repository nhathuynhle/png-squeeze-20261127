import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { compressRows } from './compress.mjs';
import { decodeInput, encodeOutput, representations } from './png.mjs';

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(inputDir).sort()) {
  const source = readFileSync(join(inputDir, id, 'image.png'));
  const { width, height, rgba } = decodeInput(source);
  const candidates = [...representations(rgba, width, height)];
  let best = source;
  let winner = candidates[0];

  if (candidates.length > 1) {
    for (const candidate of candidates) {
      const compressed = compressRows(candidate.pixels, width, height, candidate.bpp, { fast: true });
      const png = encodeOutput(width, height, candidate, compressed);
      if (png.length < best.length) {
        best = png;
        winner = candidate;
      }
    }
  }

  const compressed = compressRows(winner.pixels, width, height, winner.bpp);
  const png = encodeOutput(width, height, winner, compressed);
  if (png.length < best.length) best = png;

  const destination = join(outputDir, id);
  mkdirSync(destination, { recursive: true });
  writeFileSync(join(destination, 'image.png'), best);
}
