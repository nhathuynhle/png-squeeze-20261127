import { constants, deflateRawSync, deflateSync, inflateSync } from 'node:zlib';

const FILTER_COUNT = 5;
const DEFAULT = constants.Z_DEFAULT_STRATEGY;
const FILTERED = constants.Z_FILTERED;

function paeth(left, above, corner) {
  if (left === corner) return above;
  if (above === corner || left === above) return left;
  const leftError = Math.abs(above - corner);
  const aboveError = Math.abs(left - corner);
  const cornerError = Math.abs(left + above - 2 * corner);
  if (leftError <= aboveError && leftError <= cornerError) return left;
  return aboveError <= cornerError ? above : corner;
}

function makeFilters(pixels, stride, height, bpp) {
  const rowLength = stride + 1;
  const rows = Array.from({ length: FILTER_COUNT }, () => Buffer.allocUnsafe(rowLength * height));
  const [none, sub, up, average, predict] = rows;
  for (let y = 0; y < height; y++) {
    const source = y * stride;
    const header = y * rowLength;
    for (let f = 0; f < FILTER_COUNT; f++) rows[f][header] = f;
    for (let x = 0; x < stride; x++) {
      const i = source + x;
      const j = header + 1 + x;
      const sample = pixels[i];
      const left = x >= bpp ? pixels[i - bpp] : 0;
      const above = y > 0 ? pixels[i - stride] : 0;
      const corner = x >= bpp && y > 0 ? pixels[i - stride - bpp] : 0;
      none[j] = sample;
      sub[j] = sample - left;
      up[j] = sample - above;
      average[j] = sample - ((left + above) >>> 1);
      predict[j] = sample - paeth(left, above, corner);
    }
  }
  return rows;
}

function features(rows, rowLength, height) {
  const sum = new Float64Array(height * FILTER_COUNT);
  const entropy = new Float64Array(sum.length);
  const pairs = new Float64Array(sum.length);
  const runs = new Float64Array(sum.length);
  const logs = Float64Array.from({ length: rowLength + 1 }, (_, n) => n === 0 ? 0 : n * Math.log2(n));
  const histogram = new Uint16Array(256);
  const seen = new Uint32Array(65536);

  for (let y = 0; y < height; y++) {
    const start = y * rowLength + 1;
    const end = (y + 1) * rowLength;
    for (let f = 0; f < FILTER_COUNT; f++) {
      const row = rows[f];
      const index = y * FILTER_COUNT + f;
      const stamp = index + 1;
      let absolute = 0;
      let different = 0;
      let runCost = 0;
      let previous = -1;
      let run = 0;
      histogram.fill(0);
      for (let i = start; i < end; i++) {
        const byte = row[i];
        histogram[byte]++;
        absolute += byte <= 128 ? byte : 256 - byte;
        if (byte !== previous) {
          runCost += Math.min(run, 3) + (run >>> 8);
          run = 0;
        }
        if (previous >= 0) {
          const pair = (previous << 8) | byte;
          if (seen[pair] !== stamp) {
            seen[pair] = stamp;
            different++;
          }
        }
        previous = byte;
        run++;
      }
      let concentration = 0;
      for (let byte = 0; byte < 256; byte++) concentration += logs[histogram[byte]];
      sum[index] = absolute;
      entropy[index] = (logs[rowLength - 1] - concentration) / 8;
      pairs[index] = different;
      runs[index] = runCost + Math.min(run, 3) + (run >>> 8);
    }
  }
  return { sum, entropy, pairs, runs };
}

// A switch changes the byte patterns available in earlier rows. Charge for switches even when a row looks cheaper in isolation.
function choosePath(height, cost, switchCost) {
  const parents = new Uint8Array(height * FILTER_COUNT);
  let previous = new Float64Array(FILTER_COUNT);
  let current = new Float64Array(FILTER_COUNT);
  for (let y = 0; y < height; y++) {
    const start = y * FILTER_COUNT;
    for (let type = 0; type < FILTER_COUNT; type++) {
      let bestParent = type;
      let best = previous[type];
      for (let before = 0; before < FILTER_COUNT; before++) {
        const total = previous[before] + switchCost;
        if (total < best) {
          bestParent = before;
          best = total;
        }
      }
      current[type] = best + cost(start + type);
      parents[start + type] = bestParent;
    }
    [current, previous] = [previous, current];
  }
  let winner = 0;
  for (let type = 1; type < FILTER_COUNT; type++) {
    if (previous[type] < previous[winner]) winner = type;
  }
  const path = new Uint8Array(height);
  for (let y = height - 1; y >= 0; y--) {
    path[y] = winner;
    winner = parents[y * FILTER_COUNT + winner];
  }
  return path;
}

function combine(rows, path, rowLength, data, first = 0, last = path.length) {
  for (let y = first; y < last; y++) {
    const start = y * rowLength;
    rows[path[y]].copy(data, (y - first) * rowLength, start, start + rowLength);
  }
  return data.subarray(0, (last - first) * rowLength);
}

function dictionaryPath(rows, rowLength, height, switchCost, windowBits) {
  const data = Buffer.allocUnsafe(rowLength * height);
  const path = new Uint8Array(height);
  const dictionaryLength = (1 << windowBits) - 262;
  const settings = { level: 3, windowBits, memLevel: 5 };

  for (let y = 0; y < height; y++) {
    const start = y * rowLength;
    const end = start + rowLength;
    settings.dictionary = data.subarray(Math.max(0, start - dictionaryLength), start);
    let best = Infinity;
    let winner = 0;
    for (let type = 0; type < FILTER_COUNT; type++) {
      const length = deflateRawSync(rows[type].subarray(start, end), settings).length;
      const cost = length + (y && type !== path[y - 1] ? switchCost : 0);
      if (cost < best) {
        best = cost;
        winner = type;
      }
    }
    path[y] = winner;
    rows[winner].copy(data, start, start, end);
  }
  return path;
}

function tilePath(rows, rowLength, height, candidates, tileHeight) {
  const data = Buffer.allocUnsafe(rowLength * height);
  const temporary = Buffer.allocUnsafe(rowLength * tileHeight);
  const path = new Uint8Array(height);
  const settings = { level: 5, memLevel: 7 };
  for (let y = 0; y < height; y += tileHeight) {
    const next = Math.min(y + tileHeight, height);
    const start = y * rowLength;
    const end = next * rowLength;
    settings.dictionary = data.subarray(Math.max(0, start - 32768), start);
    let best = Infinity;
    const tried = new Set();
    for (const candidate of candidates) {
      const choice = typeof candidate === 'number' ? new Uint8Array(next - y).fill(candidate) : candidate.subarray(y, next);
      const key = Buffer.from(choice).toString('hex');
      if (tried.has(key)) continue;
      tried.add(key);
      const samples = typeof candidate === 'number'
        ? rows[candidate].subarray(start, end)
        : combine(rows, candidate, rowLength, temporary, y, next);
      const length = deflateRawSync(samples, settings).length;
      if (length < best) {
        best = length;
        path.set(choice, y);
        samples.copy(data, start);
      }
    }
  }
  return path;
}

// The match dictionary of a DEFLATE block is the previous bytes of the uncompressed stream.
// Starting fresh zlib calls with those bytes lets the search reset the Huffman codes at chosen rows.
const CODE_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function decodeTable(lengths) {
  const count = new Uint16Array(16);
  const next = new Uint16Array(16);
  let max = 0;
  for (const length of lengths) {
    if (length) count[length]++;
    if (length > max) max = length;
  }
  for (let length = 1; length <= max; length++) next[length] = (next[length - 1] + count[length - 1]) << 1;
  const table = new Uint16Array(1 << max);
  for (let symbol = 0; symbol < lengths.length; symbol++) {
    const length = lengths[symbol];
    if (!length) continue;
    let forward = next[length]++;
    let reverse = 0;
    for (let b = 0; b < length; b++, forward >>>= 1) reverse = (reverse << 1) | (forward & 1);
    for (let i = reverse; i < table.length; i += 1 << length) table[i] = (symbol << 4) | length;
  }
  return table;
}

const fixedLiterals = decodeTable(Uint8Array.from({ length: 288 }, (_, i) => i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8));
const fixedDistances = decodeTable(new Uint8Array(32).fill(5));

function bitsAt(data, bit) {
  const byte = bit >>> 3;
  const word = data[byte] | (data[byte + 1] << 8) | (data[byte + 2] << 16);
  return word >>> (bit & 7);
}

function rawBlocks(stream) {
  const blocks = [];
  let bit = 0;
  function read(width) {
    const value = bitsAt(stream, bit) & ((1 << width) - 1);
    bit += width;
    return value;
  }
  function symbol(table) {
    const item = table[bitsAt(stream, bit) & (table.length - 1)];
    if (!item) throw new Error('invalid DEFLATE Huffman code');
    bit += item & 15;
    return item >>> 4;
  }
  let final;
  do {
    final = read(1);
    const type = read(2);
    let payload = bit;
    if (type === 0) {
      bit = (bit + 7) & ~7;
      payload = bit;
      const length = read(16);
      bit += 16 + 8 * length;
    } else {
      let literals = fixedLiterals;
      let distances = fixedDistances;
      if (type === 2) {
        const literalCount = read(5) + 257;
        const distanceCount = read(5) + 1;
        const codeCount = read(4) + 4;
        const shortLengths = new Uint8Array(19);
        for (let i = 0; i < codeCount; i++) shortLengths[CODE_ORDER[i]] = read(3);
        const shortCodes = decodeTable(shortLengths);
        const lengths = new Uint8Array(literalCount + distanceCount);
        let filled = 0;
        while (filled < lengths.length) {
          const code = symbol(shortCodes);
          if (code < 16) lengths[filled++] = code;
          else if (code === 16) {
            const copies = read(2) + 3;
            lengths.fill(lengths[filled - 1], filled, filled + copies);
            filled += copies;
          } else filled += code === 17 ? read(3) + 3 : read(7) + 11;
        }
        literals = decodeTable(lengths.subarray(0, literalCount));
        distances = decodeTable(lengths.subarray(literalCount));
      }
      for (;;) {
        const code = symbol(literals);
        if (code < 256) continue;
        if (code === 256) break;
        if (code >= 265 && code < 285) bit += 1 + ((code - 265) >>> 2);
        const distance = symbol(distances);
        if (distance >= 4) bit += (distance >>> 1) - 1;
      }
    }
    blocks.push({ stream, type, payload, end: bit });
  } while (!final);
  return blocks;
}

function adler32(data) {
  const mod = 65521;
  let first = 1;
  let second = 0;
  for (let start = 0; start < data.length; start += 5552) {
    const end = Math.min(start + 5552, data.length);
    for (let i = start; i < end; i++) {
      first += data[i];
      second += first;
    }
    first %= mod;
    second %= mod;
  }
  return ((second << 16) | first) >>> 0;
}

function stitchBlocks(streams, data) {
  const blocks = streams.flatMap(rawBlocks);
  const out = Buffer.alloc(6 + blocks.length + streams.reduce((total, stream) => total + stream.length, 0));
  out[0] = 0x78;
  out[1] = 0xda;
  let bit = 16;
  function write(value, width) {
    const byte = bit >>> 3;
    const shift = bit & 7;
    out[byte] |= value << shift;
    out[byte + 1] |= value >>> (8 - shift);
    bit += width;
  }
  for (let i = 0; i < blocks.length; i++) {
    const { stream, type, payload, end } = blocks[i];
    write((type << 1) | (i === blocks.length - 1 ? 1 : 0), 3);
    if (type === 0) bit = (bit + 7) & ~7;
    let start = payload;
    for (; start + 8 <= end; start += 8) write(bitsAt(stream, start) & 255, 8);
    if (start < end) write(bitsAt(stream, start) & ((1 << (end - start)) - 1), end - start);
  }
  const checksum = (bit + 7) >>> 3;
  out.writeUInt32BE(adler32(data), checksum);
  return out.subarray(0, checksum + 4);
}

function splitCompress(data, rowLength) {
  const group = 24 * rowLength;
  const width = Math.ceil(data.length / group);
  const cost = new Float64Array(width + 1).fill(Infinity);
  const previous = new Int32Array(width + 1);
  const streams = new Array(width + 1);
  cost[0] = 0;

  function encode(i, j, level, memLevel, strategy) {
    const start = i * group;
    const end = Math.min(j * group, data.length);
    const dictionary = data.subarray(Math.max(0, start - 32768), start);
    return deflateRawSync(data.subarray(start, end), { dictionary, level, memLevel, strategy });
  }

  for (let end = 1; end <= width; end++) {
    for (const span of [1, 2, 4, 7]) {
      const start = end - span;
      if (start < 0) break;
      const stream = encode(start, end, 5, 8, DEFAULT);
      const total = cost[start] + stream.length;
      if (total < cost[end]) {
        cost[end] = total;
        previous[end] = start;
        streams[end] = stream;
      }
    }
  }

  const selected = [];
  for (let end = width; end > 0; end = previous[end]) {
    const start = previous[end];
    let best = streams[end];
    for (const strategy of [DEFAULT, FILTERED]) {
      const stream = encode(start, end, 9, 8, strategy);
      if (stream.length < best.length) best = stream;
    }
    selected.push(best);
  }
  return stitchBlocks(selected.reverse(), data);
}

export function compressRows(pixels, width, height, bpp, { fast = false } = {}) {
  const rowLength = width * bpp + 1;
  const rows = makeFilters(pixels, rowLength - 1, height, bpp);
  const combined = Buffer.allocUnsafe(rowLength * height);
  const dataOf = choice => typeof choice === 'number' ? rows[choice] : combine(rows, choice, rowLength, combined);
  const { sum, pairs, runs, entropy } = features(rows, rowLength, height);
  const candidates = [0, 1, 2, 3, 4];
  candidates.push(choosePath(height, i => sum[i], 0));
  candidates.push(choosePath(height, i => pairs[i] + 0.10 * entropy[i], 0));
  candidates.push(choosePath(height, i => pairs[i] + 0.10 * entropy[i], 12));
  const fastCount = candidates.length;
  if (!fast) {
    candidates.push(choosePath(height, i => pairs[i], 0));
    candidates.push(choosePath(height, i => entropy[i], 16));
    candidates.push(choosePath(height, i => runs[i] * 0.25 + pairs[i], 12));
    candidates.push(choosePath(height, i => pairs[i] + 0.10 * entropy[i], 30));
    candidates.push(dictionaryPath(rows, rowLength, height, 6, 14));
  }

  const screened = [];
  const quick = [];
  let best;
  let bestChoice;
  function test(choice, level, memLevel, strategy) {
    const compressed = deflateSync(dataOf(choice), { level, memLevel, strategy });
    if (best === undefined || compressed.length < best.length) {
      best = compressed;
      bestChoice = choice;
    }
    return compressed.length;
  }

  const tested = new Set();
  for (const [index, candidate] of candidates.entries()) {
    const id = (typeof candidate === 'number' ? Buffer.alloc(height, candidate) : Buffer.from(candidate)).toString('hex');
    if (tested.has(id)) continue;
    tested.add(id);
    const length = test(candidate, 6, 8, DEFAULT);
    screened.push({ choice: candidate, length });
    if (index < fastCount) quick.push({ choice: candidate, length });
  }
  screened.sort((a, b) => a.length - b.length);
  quick.sort((a, b) => a.length - b.length);

  const polish = new Set(quick.slice(0, 2).map(({ choice }) => choice));
  if (!fast) {
    const choices = [...screened.slice(0, 4).map(({ choice }) => choice), 0, 1, 2, 4];
    for (const heightOfTile of [10, 24]) {
      const choice = tilePath(rows, rowLength, height, choices, heightOfTile);
      screened.push({ choice, length: test(choice, 6, 8, DEFAULT) });
    }
    screened.sort((a, b) => a.length - b.length);
    for (const { choice } of screened.slice(0, 3)) polish.add(choice);
    polish.add(4);
  }

  for (const choice of polish) test(choice, 9, 8, DEFAULT);
  if (!fast) {
    const choice = bestChoice;
    test(choice, 9, 7, DEFAULT);
    test(choice, 9, 9, DEFAULT);
    const data = dataOf(bestChoice);
    try {
      const split = splitCompress(data, rowLength);
      if (split.length < best.length && inflateSync(split).equals(data)) best = split;
    } catch {
      // Keep the native zlib stream if block stitching or its validation fails.
    }
  }
  return best;
}
