// Browser-side GGUF header parser, a faithful port of
// src/turboforge/adapters/gguf.py + the element-count walk of gguf_standalone.py.
// It reads only the header (magic, version, KV metadata, tensor directory) from a
// sliced ArrayBuffer; weight payloads are never read and the file is never uploaded.

export const FTYPE_LABELS: Record<number, string> = {
  0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1',
  10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L', 14: 'Q4_K_S',
  15: 'Q4_K_M', 16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K', 19: 'IQ2_XXS',
  20: 'IQ2_XS', 21: 'IQ3_XXS', 22: 'IQ1_S', 23: 'IQ4_NL', 24: 'IQ3_S',
  25: 'IQ2_S', 26: 'IQ4_XS', 27: 'IQ1_M', 28: 'BF16', 32: 'TQ1_0', 33: 'TQ2_0',
};

// GGUF metadata scalar value types -> byte width (mirrors _SCALAR_FORMATS).
const SCALAR_SIZES: Record<number, number> = {
  0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
};

// Thrown when the supplied slice is too small to finish the header walk; the
// caller responds by re-slicing the file larger. Never a real format error.
export class NeedMoreData extends Error {
  constructor() { super('need-more-data'); }
}

export class GgufFormatError extends Error {}

class Reader {
  private dv: DataView;
  private pos = 0;
  private readonly len: number;
  constructor(buf: ArrayBuffer) { this.dv = new DataView(buf); this.len = buf.byteLength; }
  get offset(): number { return this.pos; }
  private need(n: number): void { if (this.pos + n > this.len) throw new NeedMoreData(); }
  u8(): number { this.need(1); return this.dv.getUint8(this.pos++); }
  u32(): number { this.need(4); const v = this.dv.getUint32(this.pos, true); this.pos += 4; return v; }
  u64(): number {
    this.need(8); const v = this.dv.getBigUint64(this.pos, true); this.pos += 8;
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new GgufFormatError('GGUF 64-bit value too large');
    return Number(v);
  }
  i32(): number { this.need(4); const v = this.dv.getInt32(this.pos, true); this.pos += 4; return v; }
  f32(): number { this.need(4); const v = this.dv.getFloat32(this.pos, true); this.pos += 4; return v; }
  f64(): number { this.need(8); const v = this.dv.getFloat64(this.pos, true); this.pos += 8; return v; }
  bool(): boolean { return this.u8() !== 0; }
  bytes(n: number): Uint8Array {
    this.need(n); const v = new Uint8Array(this.dv.buffer, this.dv.byteOffset + this.pos, n);
    this.pos += n; return v;
  }
  string(): string {
    const length = this.u64();
    if (length > 64 * 1024 * 1024) throw new GgufFormatError('implausible GGUF string length');
    const raw = this.bytes(length);
    return new TextDecoder('utf-8', { fatal: false }).decode(raw);
  }
  // Advance past a value of the given type without materializing arrays.
  skipValue(valueType: number): void {
    if (valueType === 8) { this.string(); return; }
    if (valueType === 9) {
      const elem = this.u32();
      const count = this.u64();
      if (count > 10_000_000) throw new GgufFormatError('GGUF array too large');
      for (let i = 0; i < count; i++) this.skipValue(elem);
      return;
    }
    const size = SCALAR_SIZES[valueType];
    if (size === undefined) throw new GgufFormatError(`unknown GGUF metadata value type ${valueType}`);
    this.need(size); this.pos += size;
  }
  // Read a scalar or string value; arrays return null (mirrors _read_value).
  readValue(valueType: number): string | number | boolean | null {
    if (valueType === 8) return this.string();
    if (valueType === 9) { this.skipValue(valueType); return null; }
    switch (valueType) {
      case 0: return this.u8();
      case 1: { this.need(1); const v = this.dv.getInt8(this.pos++); return v; }
      case 2: { this.need(2); const v = this.dv.getUint16(this.pos, true); this.pos += 2; return v; }
      case 3: { this.need(2); const v = this.dv.getInt16(this.pos, true); this.pos += 2; return v; }
      case 4: return this.u32();
      case 5: return this.i32();
      case 6: return this.f32();
      case 7: return this.bool();
      case 10: return this.u64();
      case 11: { this.need(8); const v = this.dv.getBigInt64(this.pos, true); this.pos += 8; return Number(v); }
      case 12: return this.f64();
      default: throw new GgufFormatError(`unknown GGUF metadata value type ${valueType}`);
    }
  }
}

export interface GgufTensor {
  name: string;
  dims: number[];
  typeId: number;
  offset: number;
}

export interface GgufHeader {
  version: number;
  tensorCount: number;
  kvCount: number;
  metadata: Record<string, string | number | boolean>;
  tensors: GgufTensor[];
  bytesConsumed: number;
}

// Parse the full header (KV block + tensor directory) from a slice. Throws
// NeedMoreData if the slice ends mid-header, GgufFormatError on a real problem.
const INSPECTION_METADATA = new Set([
  'general.architecture', 'general.file_type', 'general.base_model.0.repo_url',
  'general.source.huggingface.repository', 'general.source.url',
  'qwen35.embedding_length', 'qwen35.context_length', 'qwen35.block_count', 'qwen35.vocab_size',
  'split.count', 'tokenizer.ggml.tokens', 'tokenizer.chat_template', 'tokenizer.ggml.model', 'tokenizer.ggml.pre',
]);

export function parseGgufHeader(buf: ArrayBuffer): GgufHeader {
  const r = new Reader(buf);
  const magic = r.bytes(4);
  if (!(magic[0] === 0x47 && magic[1] === 0x47 && magic[2] === 0x55 && magic[3] === 0x46)) {
    throw new GgufFormatError('not a GGUF file (bad magic)');
  }
  const version = r.u32();
  if (version !== 2 && version !== 3) throw new GgufFormatError(`unsupported GGUF version ${version}`);
  const tensorCount = r.u64();
  const kvCount = r.u64();
  if (kvCount > 100_000) throw new GgufFormatError('GGUF 元数据条目过多');
  const metadata: Record<string, string | number | boolean> = {};
  const keys = new Set<string>();
  for (let i = 0; i < kvCount; i++) {
    const key = r.string();
    if (keys.has(key)) throw new GgufFormatError('GGUF 元数据存在重复键：' + key);
    keys.add(key);
    const valueType = r.u32();
    if (!INSPECTION_METADATA.has(key)) { r.skipValue(valueType); continue; }
    const value = r.readValue(valueType);
    if (value !== null) metadata[key] = value;
  }
  const tensors: GgufTensor[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = r.string();
    const nDims = r.u32();
    if (nDims < 1 || nDims > 4) throw new GgufFormatError('GGUF 张量维数不受支持');
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) dims.push(r.u64());
    const typeId = r.u32();
    const offset = r.u64();
    tensors.push({ name, dims, typeId, offset });
  }
  return { version, tensorCount, kvCount, metadata, tensors, bytesConsumed: r.offset };
}

// Read a GGUF header from a File by slicing progressively larger prefixes until
// the whole header fits. Weight payloads are never read.
export async function readGgufHeader(file: File, maxBytes = 128 * 1024 * 1024): Promise<GgufHeader> {
  let chunk = 1024 * 1024; // 1 MiB
  for (;;) {
    const size = Math.min(chunk, file.size, maxBytes);
    const buf = await file.slice(0, size).arrayBuffer();
    try {
      return parseGgufHeader(buf);
    } catch (err) {
      if (err instanceof NeedMoreData) {
        if (chunk >= file.size || chunk >= maxBytes) {
          throw new GgufFormatError('GGUF 头部超过可读取上限，无法在浏览器内完整解析');
        }
        chunk = Math.min(chunk * 4, Math.max(file.size, maxBytes));
        continue;
      }
      throw err;
    }
  }
}

function nominalBits(label: string): number | null {
  if (label === 'F16' || label === 'BF16') return 16;
  if (label === 'F32') return 32;
  let digits = '';
  for (const ch of label) {
    if (ch >= '0' && ch <= '9') digits += ch;
    else if (digits) break;
  }
  return digits ? Number(digits) : null;
}

const EXPERT_SUFFIXES = ['.ffn_gate_exps.weight', '.ffn_up_exps.weight', '.ffn_down_exps.weight'];

export interface GgufInspection {
  architecture: string;          // general.architecture (short name, e.g. "qwen35")
  fileType: number | null;       // general.file_type
  quantLabel: string;            // resolved label incl. PQ2_0 override
  nominalBits: number | null;
  ternaryPq2: boolean;           // tensor type 142 present
  nativeGsqQ2: boolean;          // expert tensors all type 42
  tensorCount: number;
  elementCount: number;          // sum(prod(dims)) — exact from the directory
  hasMtp: boolean;
  hasDflash2: boolean;
  dflashHint: boolean;
  hasOutputWeight: boolean;      // for tie_word_embeddings inference
  hiddenSize: number | null;     // qwen35.embedding_length when present
  embeddingLength: number | null;
  contextLength: number | null;
  blockCount: number | null;
  splitCount: number;            // split.count (default 1)
  originRepositories: string[];
  vocabSize: number | null;
  hasTokenizer: boolean;         // tokens + merges + chat_template present
  tokenizerModel: string | null;
  tokenizerPre: string | null;
}

export function inspectGgufHeader(header: GgufHeader): GgufInspection {
  const md = header.metadata;
  const num = (k: string): number | null => {
    const v = md[k];
    return typeof v === 'number' ? v : null;
  };
  const str = (k: string): string | null => {
    const v = md[k];
    return typeof v === 'string' ? v : null;
  };
  const architecture = str('general.architecture') ?? 'unknown';
  const fileType = num('general.file_type');
  const typeIds = new Set(header.tensors.map((t) => t.typeId));
  const expertTypes = header.tensors
    .filter((t) => EXPERT_SUFFIXES.some((s) => t.name.endsWith(s)))
    .map((t) => t.typeId);
  let quantLabel = fileType !== null ? (FTYPE_LABELS[fileType] ?? `ftype_${fileType}`) : 'unknown';
  const ternaryPq2 = typeIds.has(142);
  if (ternaryPq2) quantLabel = 'PQ2_0';
  const names = header.tensors.map((t) => t.name);
  const lower = names.map((n) => n.toLowerCase());
  const hasMtp = lower.some((n) => n.includes('mtp') || n.includes('.nextn.'));
  const hasDflash2 = lower.some((n) => n.includes('dflash2'));
  const dflashHint = !hasDflash2 && lower.some((n) => n.includes('dflash'));
  let elementCount = 0;
  for (const t of header.tensors) {
    let product = 1;
    for (const d of t.dims) product *= d;
    elementCount += product;
  }
  const originRepositories = [
    str('general.base_model.0.repo_url'),
    str('general.source.huggingface.repository'),
    str('general.source.url'),
  ].filter((v): v is string => v !== null);
  return {
    architecture,
    fileType,
    quantLabel,
    nominalBits: nominalBits(quantLabel),
    ternaryPq2,
    nativeGsqQ2: expertTypes.length > 0 && expertTypes.every((t) => t === 42),
    tensorCount: header.tensors.length,
    elementCount,
    hasMtp,
    hasDflash2,
    dflashHint,
    hasOutputWeight: names.includes('output.weight'),
    hiddenSize: num('qwen35.embedding_length'),
    embeddingLength: num('qwen35.embedding_length'),
    contextLength: num('qwen35.context_length'),
    blockCount: num('qwen35.block_count'),
    splitCount: num('split.count') ?? 1,
    originRepositories,
    vocabSize: num('qwen35.vocab_size'),
    hasTokenizer: Boolean(num('tokenizer.ggml.tokens') !== null || md['tokenizer.chat_template']),
    tokenizerModel: str('tokenizer.ggml.model'),
    tokenizerPre: str('tokenizer.ggml.pre'),
  };
}

// The self-contained standalone-import gate from gguf_standalone.can_prepare +
// configuration(): Qwen3.5 dense, Q8_0 (file_type 7), hidden 1024, single file,
// with a complete embedded Qwen2 BPE tokenizer. An MTP head no longer blocks
// eligibility: it is carried through (--components text,mtp) and verified by
// the local engine at import time.
export interface StandaloneVerdict {
  eligible: boolean;
  reasons: string[];   // honest refusals when not eligible
}

export function standaloneVerdict(g: GgufInspection): StandaloneVerdict {
  const reasons: string[] = [];
  if (g.architecture !== 'qwen35') reasons.push(`独立导入当前仅支持 general.architecture=qwen35（检测为 ${g.architecture}）`);
  if (g.fileType !== 7) reasons.push(`独立导入需要 Q8_0（general.file_type=7），检测为 ${g.fileType ?? '未知'}`);
  if (g.hiddenSize !== 1024) reasons.push(`独立导入当前验证范围为 hidden_size=1024，检测为 ${g.hiddenSize ?? '未知'}`);
  if (g.splitCount !== 1) reasons.push('独立导入仅支持完整单文件 GGUF，不支持分片');
  if (g.tokenizerModel !== 'gpt2' || g.tokenizerPre !== 'qwen2') reasons.push('GGUF 内嵌分词器不是已支持的 Qwen2 BPE 规则');
  if (!g.hasTokenizer) reasons.push('GGUF 未内嵌完整词表 / merges / 聊天模板，无法生成分词器');
  return { eligible: reasons.length === 0, reasons };
}
