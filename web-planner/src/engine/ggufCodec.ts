// CPU-only GGML block codecs. Layouts/float32 arithmetic follow gguf.quants.
// These are lossy quantizers, not a promise of inference or tensor equivalence.
export const GGML_CODECS: Readonly<Record<number, { name: string; block: number; bytes: number }>> = Object.freeze({
  0: { name: 'F32', block: 1, bytes: 4 },
  1: { name: 'F16', block: 1, bytes: 2 },
  2: { name: 'Q4_0', block: 32, bytes: 18 },
  3: { name: 'Q4_1', block: 32, bytes: 20 },
  6: { name: 'Q5_0', block: 32, bytes: 22 },
  7: { name: 'Q5_1', block: 32, bytes: 24 },
  8: { name: 'Q8_0', block: 32, bytes: 34 },
  12: { name: 'Q4_K', block: 256, bytes: 144 },
  13: { name: 'Q5_K', block: 256, bytes: 176 },
  14: { name: 'Q6_K', block: 256, bytes: 210 },
  30: { name: 'BF16', block: 1, bytes: 2 },
});

const f32 = Math.fround;
const scratch = new DataView(new ArrayBuffer(4));

export function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 31;
  const mantissa = bits & 1023;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * (exponent ? (1 + mantissa / 1024) * 2 ** (exponent - 15) : mantissa * 2 ** -24);
}

// IEEE binary32 -> binary16, round-to-nearest ties-to-even (including subnormals).
export function floatToHalf(value: number): number {
  scratch.setFloat32(0, value, true);
  const bits = scratch.getUint32(0, true);
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 255;
  const mantissa = bits & 0x7fffff;
  if (exp === 255) return sign | (mantissa ? 0x7e00 : 0x7c00);
  let e = exp - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e < -10) return sign;
  const m = e <= 0 ? mantissa | 0x800000 : mantissa;
  const shift = e <= 0 ? 14 - e : 13;
  let rounded = Math.floor(m / 2 ** shift);
  const remainder = m - rounded * 2 ** shift;
  const halfway = 2 ** (shift - 1);
  if (remainder > halfway || (remainder === halfway && (rounded & 1))) rounded++;
  if (e <= 0) return sign | rounded;
  if (rounded === 1024) { e++; rounded = 0; }
  return sign | (e << 10) | rounded;
}

function finite(value: number): number {
  if (!Number.isFinite(value)) throw new Error('Nonfinite decoded tensor value or float32 overflow');
  return value;
}

/** Decode complete blocks only; callers bound chunk sizes, not whole tensors. */
export function decodeGgml(type: number, bytes: Uint8Array): Float32Array {
  const codec = GGML_CODECS[type];
  if (!codec) throw new Error(`Unsupported GGML tensor type ${type}`);
  if (bytes.length % codec.bytes) throw new Error('Truncated GGML block');
  const result = new Float32Array(bytes.length / codec.bytes * codec.block);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const half = (offset: number) => finite(halfToFloat(view.getUint16(offset, true)));
  for (let base = 0, out = 0; base < bytes.length; base += codec.bytes, out += codec.block) {
    if (type === 0) { result[out] = finite(view.getFloat32(base, true)); continue; }
    if (type === 1) { result[out] = half(base); continue; }
    if (type === 30) {
      scratch.setUint32(0, view.getUint16(base, true) * 65536, true);
      result[out] = finite(scratch.getFloat32(0, true));
      continue;
    }
    if (type === 14) {
      const d = half(base + 208);
      for (let i = 0; i < 256; i++) {
        const group = Math.floor(i / 128);
        const within = i % 128;
        const low = (bytes[base + group * 64 + within % 64] >>> (within >= 64 ? 4 : 0)) & 15;
        const high = (bytes[base + 128 + group * 32 + within % 32] >>> (2 * Math.floor(within / 32))) & 3;
        const scale = view.getInt8(base + 192 + Math.floor(i / 16));
        result[out + i] = finite(f32(f32(d * scale) * ((low | (high << 4)) - 32)));
      }
      continue;
    }
    const d = half(base);
    if (type === 12 || type === 13) {
      const dmin = half(base + 2);
      const s = base + 4;
      const qs = base + (type === 12 ? 16 : 48);
      for (let group = 0; group < 8; group++) {
        const scale = group < 4 ? bytes[s + group] & 63 : (bytes[s + group + 4] & 15) | ((bytes[s + group - 4] >>> 2) & 48);
        const min = group < 4 ? bytes[s + group + 4] & 63 : (bytes[s + group + 4] >>> 4) | ((bytes[s + group] >>> 2) & 48);
        const dl = f32(d * scale);
        const ml = f32(dmin * min);
        for (let j = 0; j < 32; j++) {
          let q = (bytes[qs + Math.floor(group / 2) * 32 + j] >>> ((group % 2) * 4)) & 15;
          if (type === 13) q |= ((bytes[base + 16 + j] >>> group) & 1) << 4;
          result[out + group * 32 + j] = finite(f32(f32(dl * q) - ml));
        }
      }
      continue;
    }
    if (type === 8) {
      for (let i = 0; i < 32; i++) result[out + i] = finite(f32(d * view.getInt8(base + 2 + i)));
      continue;
    }
    const affine = type === 3 || type === 7;
    const five = type === 6 || type === 7;
    const min = affine ? half(base + 2) : 0;
    const high = base + (affine ? 4 : 2);
    const qs = high + (five ? 4 : 0);
    for (let i = 0; i < 32; i++) {
      let q = (bytes[qs + i % 16] >>> (i >= 16 ? 4 : 0)) & 15;
      if (five) q |= ((bytes[high + Math.floor(i / 8)] >>> (i % 8)) & 1) << 4;
      if (!affine) q -= five ? 16 : 8;
      result[out + i] = finite(f32(f32(d * q) + min));
    }
  }
  return result;
}

/** Encode real GGML Q4_0/Q5_0/Q8_0 blocks (not a header relabel). */
export function encodeGgml(type: 2 | 6 | 8, values: Float32Array): Uint8Array {
  if (type !== 2 && type !== 6 && type !== 8) throw new Error(`Unsupported target GGML type ${type}`);
  if (values.length % 32) throw new Error('Quantization requires complete 32-value blocks');
  const codec = GGML_CODECS[type];
  const bytes = new Uint8Array(values.length / 32 * codec.bytes);
  const view = new DataView(bytes.buffer);
  for (let start = 0, base = 0; start < values.length; start += 32, base += codec.bytes) {
    let signedMax = finite(values[start]);
    let absMax = Math.abs(signedMax);
    for (let i = 1; i < 32; i++) {
      const value = finite(values[start + i]);
      if (Math.abs(value) > absMax) { absMax = Math.abs(value); signedMax = value; }
    }
    const d = f32(type === 8 ? absMax / 127 : signedMax / (type === 2 ? -8 : -16));
    const inverse = d === 0 ? 0 : finite(f32(1 / d));
    const encodedScale = floatToHalf(d);
    finite(halfToFloat(encodedScale)); // Refuse FP16 scale overflow instead of emitting Inf.
    view.setUint16(base, encodedScale, true);
    for (let i = 0; i < 32; i++) {
      const scaled = finite(f32(values[start + i] * inverse));
      if (type === 8) {
        const magnitude = Math.abs(scaled);
        const floor = Math.floor(magnitude);
        const q = Math.sign(scaled) * (floor + Math.floor(2 * (magnitude - floor)));
        view.setInt8(base + 2 + i, Math.max(-127, Math.min(127, q)));
      } else {
        const q = Math.max(0, Math.min(type === 2 ? 15 : 31, Math.trunc(f32(scaled + (type === 2 ? 8.5 : 16.5)))));
        const qs = base + (type === 2 ? 2 : 6);
        bytes[qs + i % 16] |= (q & 15) << (i >= 16 ? 4 : 0);
        if (type === 6) bytes[base + 2 + Math.floor(i / 8)] |= (q >>> 4) << (i % 8);
      }
    }
  }
  return bytes;
}
