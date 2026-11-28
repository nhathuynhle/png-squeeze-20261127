import { inflateSync } from 'node:zlib';

const SIGNATURE = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const CRC_TABLE = new Uint32Array(256);
const DIRECT_NAMES = { 0: 'gray', 2: 'rgb', 4: 'gray-alpha', 6: 'rgba' };

for (let value = 0; value < CRC_TABLE.length; value++) {
  let remainder = value;
  for (let bit = 0; bit < 8; bit++) {
    remainder = (remainder >>> 1) ^ ((remainder & 1) * 0xedb88320);
  }
  CRC_TABLE[value] = remainder;
}

function paeth(left, above, corner) {
  const leftDistance = Math.abs(above - corner);
  const aboveDistance = Math.abs(left - corner);
  const cornerDistance = Math.abs(left + above - 2 * corner);
  if (leftDistance <= aboveDistance && leftDistance <= cornerDistance) return left;
  return aboveDistance <= cornerDistance ? above : corner;
}

export function decodeInput(bytes) {
  const png = Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes);
  if (!png.subarray(0, SIGNATURE.length).equals(SIGNATURE)) {
    throw new Error('Invalid PNG signature');
  }

  let width = 0;
  let height = 0;
  let complete = false;
  const parts = [];
  for (let offset = SIGNATURE.length; offset + 12 <= png.length;) {
    const size = png.readUInt32BE(offset);
    const type = png.toString('ascii', offset + 4, offset + 8);
    const start = offset + 8;
    const end = start + size;
    if (end + 4 > png.length) throw new Error('Truncated PNG chunk');
    if (offset === SIGNATURE.length) {
      if (type !== 'IHDR' || size !== 13 || png.readUInt32BE(start + 8) !== 0x08060000
          || png[start + 12] !== 0) {
        throw new Error('Expected an 8-bit, non-interlaced RGBA input');
      }
      width = png.readUInt32BE(start);
      height = png.readUInt32BE(start + 4);
    } else if (type === 'IDAT') {
      parts.push(png.subarray(start, end));
    } else if (type === 'IEND') {
      complete = size === 0 && end + 4 === png.length;
      break;
    }
    offset = end + 4;
  }

  if (!complete || !width || !height || parts.length === 0) {
    throw new Error('Incomplete input PNG');
  }
  const stride = width * 4;
  const rawLength = (stride + 1) * height;
  const raw = inflateSync(parts.length === 1 ? parts[0] : Buffer.concat(parts), {
    maxOutputLength: rawLength,
  });
  if (raw.length !== rawLength) throw new Error('Incorrect input scanline length');

  const rgba = Buffer.allocUnsafe(stride * height);
  for (let y = 0; y < height; y++) {
    const rowStart = y * stride;
    const filter = raw[rowStart + y];
    const start = rowStart + y + 1;
    if (filter === 0) {
      raw.copy(rgba, rowStart, start, start + stride);
      continue;
    }
    if (filter > 4) throw new Error('Unknown input PNG filter');

    for (let x = 0; x < stride; x++) {
      const pos = rowStart + x;
      const left = x >= 4 ? rgba[pos - 4] : 0;
      const above = y ? rgba[pos - stride] : 0;
      const corner = y && x >= 4 ? rgba[pos - stride - 4] : 0;
      let prediction = left;
      if (filter === 2) prediction = above;
      if (filter === 3) prediction = (left + above) >>> 1;
      if (filter === 4) prediction = paeth(left, above, corner);
      rgba[pos] = raw[start + x] + prediction;
    }
  }
  return { width, height, rgba };
}

function rgbAt(rgba, offset) {
  return (rgba[offset] << 16) | (rgba[offset + 1] << 8) | rgba[offset + 2];
}

function directLayout(rgba) {
  let gray = true;
  let opaque = true;
  let binaryAlpha = true;
  let clearRgb = -1;
  for (let pos = 0; pos < rgba.length; pos += 4) {
    if (gray && (rgba[pos] !== rgba[pos + 1] || rgba[pos] !== rgba[pos + 2])) gray = false;
    const alpha = rgba[pos + 3];
    if (alpha === 255) continue;
    opaque = false;
    if (!binaryAlpha) continue;
    if (alpha !== 0) {
      binaryAlpha = false;
      continue;
    }
    const rgb = rgbAt(rgba, pos);
    if (clearRgb === -1) clearRgb = rgb;
    if (clearRgb !== rgb) binaryAlpha = false;
  }

  let key = opaque || !binaryAlpha ? -1 : clearRgb;
  if (key >= 0) {
    for (let pos = 0; pos < rgba.length; pos += 4) {
      if (rgba[pos + 3] === 255 && rgbAt(rgba, pos) === key) {
        key = -1;
        break;
      }
    }
  }
  return { gray, opaque, key };
}

function direct(rgba, gray, opaque, key = -1) {
  const type = (gray ? 0 : 2) + (opaque ? 0 : 4);
  const bpp = (gray ? 1 : 3) + (opaque ? 0 : 1);
  const name = DIRECT_NAMES[type];
  if (bpp === 4) return { pixels: rgba, type, bpp, name };

  const pixels = Buffer.allocUnsafe(rgba.length / 4 * bpp);
  for (let pos = 0, out = 0; pos < rgba.length; pos += 4) {
    pixels[out++] = rgba[pos];
    if (!gray) {
      pixels[out++] = rgba[pos + 1];
      pixels[out++] = rgba[pos + 2];
    }
    if (!opaque) pixels[out++] = rgba[pos + 3];
  }
  if (key < 0) return { pixels, type, bpp, name };

  const transparency = gray
    ? Buffer.from([0, key & 255])
    : Buffer.from([0, key >>> 16, 0, (key >>> 8) & 255, 0, key & 255]);
  return { pixels, type, bpp, name: `${name}-key`, transparency };
}

function collectColors(rgba) {
  const known = new Map();
  const colors = [];
  const indices = Buffer.allocUnsafe(rgba.length / 4);
  for (let pos = 0, pixel = 0; pos < rgba.length; pos += 4, pixel++) {
    const key = rgba.readUInt32LE(pos);
    let index = known.get(key);
    if (index === undefined) {
      index = colors.length;
      if (index === 256) return null;
      colors.push({ index, count: 0, key, alpha: rgba[pos + 3] });
      known.set(key, index);
    }
    colors[index].count++;
    indices[pixel] = index;
  }
  return { colors, indices };
}

function byFrequency(a, b) {
  return b.count - a.count || a.index - b.index;
}

function luminance({ key }) {
  return 54 * (key & 255) + 183 * ((key >>> 8) & 255) + 19 * ((key >>> 16) & 255);
}

function spatialOrder(colors, indices, width, height) {
  const count = colors.length;
  const transitions = new Uint32Array(count * count);
  for (let y = 0, pos = 0; y < height; y++) {
    for (let x = 0; x < width; x++, pos++) {
      const current = indices[pos];
      if (x && current !== indices[pos - 1]) {
        const left = indices[pos - 1];
        transitions[current * count + left]++;
        transitions[left * count + current]++;
      }
      if (y && current !== indices[pos - width]) {
        const above = indices[pos - width];
        transitions[current * count + above]++;
        transitions[above * count + current]++;
      }
    }
  }

  const remaining = [...colors].sort(byFrequency);
  const order = [remaining.shift()];
  while (remaining.length) {
    const row = order.at(-1).index * count;
    let best = 0;
    for (let i = 1; i < remaining.length; i++) {
      if (transitions[row + remaining[i].index] > transitions[row + remaining[best].index]) {
        best = i;
      }
    }
    order.push(remaining.splice(best, 1)[0]);
  }
  return order;
}

function indexed(order, indices, name) {
  const palette = Buffer.allocUnsafe(order.length * 3);
  const alpha = Buffer.allocUnsafe(order.length);
  const mapping = new Uint8Array(order.length);
  let alphaLength = 0;
  for (const [index, color] of order.entries()) {
    const { key } = color;
    palette[index * 3] = key & 255;
    palette[index * 3 + 1] = (key >>> 8) & 255;
    palette[index * 3 + 2] = (key >>> 16) & 255;
    alpha[index] = color.alpha;
    if (color.alpha !== 255) alphaLength = index + 1;
    mapping[color.index] = index;
  }

  const pixels = Buffer.allocUnsafe(indices.length);
  for (let i = 0; i < indices.length; i++) pixels[i] = mapping[indices[i]];
  return {
    pixels,
    type: 3,
    bpp: 1,
    palette,
    transparency: alphaLength ? alpha.subarray(0, alphaLength) : undefined,
    name,
  };
}

export function* representations(rgba, width, height) {
  if (!width || !height || rgba.length !== width * height * 4) {
    throw new Error('Pixel count does not match the PNG dimensions');
  }
  const { gray, opaque, key } = directLayout(rgba);
  if (key >= 0) yield direct(rgba, gray, true, key);
  yield direct(rgba, gray, opaque);

  const collection = collectColors(rgba);
  if (!collection) return;
  const { colors, indices } = collection;
  const orders = [
    ['palette-first', colors],
    ['palette-frequency', [...colors].sort((a, b) => (
      Number(a.alpha === 255) - Number(b.alpha === 255) || byFrequency(a, b)
    ))],
    ['palette-spatial', spatialOrder(colors, indices, width, height)],
    ['palette-luma', [...colors].sort((a, b) => luminance(a) - luminance(b) || byFrequency(a, b))],
  ];
  const seen = new Set();
  for (const [name, order] of orders) {
    const orderKey = order.map(({ index }) => index).join(',');
    if (seen.has(orderKey)) continue;
    seen.add(orderKey);
    yield indexed(order, indices, name);
  }
}

function writeChunk(output, offset, name, data) {
  output.writeUInt32BE(data.length, offset);
  output.write(name, offset + 4, 4, 'ascii');
  output.set(data, offset + 8);
  const end = offset + 8 + data.length;
  let crc = 0xffffffff;
  for (let i = offset + 4; i < end; i++) {
    crc = (crc >>> 8) ^ CRC_TABLE[(crc ^ output[i]) & 255];
  }
  output.writeUInt32BE((crc ^ 0xffffffff) >>> 0, end);
  return end + 4;
}

export function encodeOutput(width, height, repr, compressed) {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = repr.type;

  const chunks = [['IHDR', header]];
  if (repr.palette) chunks.push(['PLTE', repr.palette]);
  if (repr.transparency) chunks.push(['tRNS', repr.transparency]);
  chunks.push(['IDAT', compressed], ['IEND', Buffer.alloc(0)]);

  const length = chunks.reduce((sum, [, data]) => sum + 12 + data.length, SIGNATURE.length);
  const output = Buffer.allocUnsafe(length);
  output.set(SIGNATURE);
  let offset = SIGNATURE.length;
  for (const [name, data] of chunks) offset = writeChunk(output, offset, name, data);
  return output;
}
