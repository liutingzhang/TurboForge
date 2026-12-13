import { GGML_CODECS, decodeGgml, encodeGgml } from './ggufCodec.ts';

export type QuantTarget = 'Q4_0' | 'Q5_0' | 'Q8_0';
export interface ConversionInfo {
  architecture: string;
  sourceLabel: string;
  tensorCount: number;
  inputBytes: number;
  hasMtp: boolean;
  hasDflash2: boolean;
  quantized: boolean;
  supported: boolean;
  reason: string | null;
}
interface Summary { outputBytes: number; convertedTensors: number; preservedTensors: number }
interface Progress { completedBytes: number; totalBytes: number; tensorIndex: number; tensorCount: number }
interface RecordRange { key: string; start: number; end: number }
interface Tensor {
  name: string; dims: number[]; type: number; offset: number;
  elements: number; bytes: number; directoryStart: number; typePosition: number;
}
interface Directory {
  version: number; records: RecordRange[]; metadata: Map<string, string | number>;
  tensors: Tensor[]; alignment: number; headerEnd: number; dataStart: number;
}
interface PlannedTensor { tensor: Tensor; type: number; offset: number; bytes: number; convert: boolean }
interface Plan { directory: Directory; tensors: PlannedTensor[]; header: Blob; summary: Summary }

const MIB = 1024 * 1024;
const HEADER_LIMIT = 128 * MIB;
const MAX_RECORDS = 100_000;
const MAX_ARRAY_ELEMENTS = 10_000_000;
const MAX_STRING = 64 * MIB;
const TARGETS = { Q4_0: { type: 2, fileType: 2 }, Q5_0: { type: 6, fileType: 8 }, Q8_0: { type: 8, fileType: 7 } } as const;
const SCALARS: Readonly<Record<number, number>> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
const decoder = new TextDecoder('utf-8', { fatal: true });
const encoder = new TextEncoder();

function safe(value: number, context: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`Unsafe ${context} or integer overflow`);
  return value;
}
function add(a: number, b: number): number { return safe(a + b, 'byte/element count'); }
function multiply(a: number, b: number): number { return safe(a * b, 'byte/element count'); }
function aligned(value: number, alignment: number): number { return add(value, (alignment - value % alignment) % alignment); }

// Bounded, forward-only header cursor. Raw KV bytes remain Blob ranges, so large
// tokenizer arrays are never materialized or decoded/re-encoded. No recursion.
class Cursor {
  position = 0;
  private cache = new Uint8Array(0);
  private cacheStart = 0;
  private stringElements = 0;
  private file: Blob;
  constructor(file: Blob) { this.file = file; }
  private end(n: number): number {
    const end = add(this.position, n);
    if (end > HEADER_LIMIT) throw new Error('GGUF header exceeds 128 MiB safety limit');
    if (end > this.file.size) throw new Error('Truncated GGUF header');
    return end;
  }
  async take(n: number): Promise<Uint8Array> {
    const end = this.end(n);
    if (this.position < this.cacheStart || end > this.cacheStart + this.cache.length) {
      this.cacheStart = this.position;
      this.cache = new Uint8Array(await this.file.slice(this.position, Math.min(this.file.size, HEADER_LIMIT, this.position + Math.max(64 * 1024, n))).arrayBuffer());
    }
    const bytes = this.cache.subarray(this.position - this.cacheStart, end - this.cacheStart);
    if (bytes.length !== n) throw new Error('Truncated GGUF header read');
    this.position = end;
    return bytes;
  }
  skip(n: number): void { this.position = this.end(n); }
  async u32(): Promise<number> {
    const b = await this.take(4);
    return new DataView(b.buffer, b.byteOffset, 4).getUint32(0, true);
  }
  async u64(): Promise<number> {
    const b = await this.take(8);
    const n = new DataView(b.buffer, b.byteOffset, 8).getBigUint64(0, true);
    if (n > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Unsafe GGUF uint64');
    return Number(n);
  }
  async string(decode = false, limit = MAX_STRING): Promise<string> {
    const length = await this.u64();
    if (length > limit) throw new Error('GGUF string exceeds safety limit');
    if (!decode) { this.skip(length); return ''; }
    return decoder.decode(await this.take(length));
  }
  async scalar(type: number): Promise<number> {
    const size = SCALARS[type];
    if (!size) throw new Error(`Invalid numeric metadata type ${type}`);
    const b = await this.take(size);
    const view = new DataView(b.buffer, b.byteOffset, size);
    switch (type) {
      case 0: return view.getUint8(0);
      case 1: return view.getInt8(0);
      case 2: return view.getUint16(0, true);
      case 3: return view.getInt16(0, true);
      case 4: return view.getUint32(0, true);
      case 5: return view.getInt32(0, true);
      case 6: return view.getFloat32(0, true);
      case 7: {
        const value = view.getUint8(0);
        if (value > 1) throw new Error('Invalid GGUF boolean');
        return value;
      }
      case 10:
      case 11: {
        const value = type === 10 ? view.getBigUint64(0, true) : view.getBigInt64(0, true);
        const result = Number(value);
        if (!Number.isSafeInteger(result)) throw new Error('Unsafe numeric metadata value');
        return result;
      }
      case 12: return view.getFloat64(0, true);
      default: throw new Error('Invalid metadata type');
    }
  }
  async skipValue(type: number): Promise<void> {
    if (type === 8) { await this.string(); return; }
    if (type === 9) {
      const elementType = await this.u32();
      const count = await this.u64();
      if (count > MAX_ARRAY_ELEMENTS) throw new Error('GGUF metadata array exceeds safety limit');
      // Nested arrays are not valid GGUF array element types. Reject even empty ones.
      if (elementType === 9 || (elementType !== 8 && !SCALARS[elementType])) throw new Error('Invalid or nested GGUF metadata array');
      if (elementType === 8) {
        this.stringElements = add(this.stringElements, count);
        if (this.stringElements > MAX_ARRAY_ELEMENTS) throw new Error('GGUF string-array work limit exceeded');
        for (let i = 0; i < count; i++) await this.string();
      } else if (elementType === 7) {
        for (let remaining = count; remaining > 0;) {
          const n = Math.min(remaining, 64 * 1024);
          const bytes = await this.take(n);
          for (const b of bytes) if (b > 1) throw new Error('Invalid GGUF boolean array');
          remaining -= n;
        }
      } else this.skip(multiply(count, SCALARS[elementType]));
      return;
    }
    const size = SCALARS[type];
    if (!size) throw new Error(`Unsupported GGUF metadata type ${type}`);
    if (type === 7) await this.scalar(type);
    else this.skip(size);
  }
}

function readMetadata(key: string): boolean {
  return key === 'general.architecture' || key === 'general.alignment' || key === 'general.file_type' ||
    key === 'general.quantization_version' || key === 'split.count' || key === 'split.no' ||
    key.endsWith('.block_count') || key.endsWith('.nextn_predict_layers');
}

async function parseDirectory(file: Blob): Promise<Directory> {
  safe(file.size, 'input size');
  const r = new Cursor(file);
  if (await r.u32() !== 0x46554747) throw new Error('Not a little-endian GGUF file (bad magic)');
  const version = await r.u32();
  if (version !== 2 && version !== 3) throw new Error(`Unsupported GGUF version ${version}; expected little-endian v2/v3`);
  const tensorCount = await r.u64();
  const kvCount = await r.u64();
  if (!tensorCount || tensorCount > MAX_RECORDS || kvCount > MAX_RECORDS) throw new Error('Unsafe GGUF tensor/metadata count (limit 100000)');
  const records: RecordRange[] = [];
  const metadata = new Map<string, string | number>();
  const keys = new Set<string>();
  for (let i = 0; i < kvCount; i++) {
    const start = r.position;
    const key = await r.string(true, 64 * 1024);
    if (!key || key.includes('\0') || keys.has(key)) throw new Error(`Invalid or duplicate GGUF metadata key: ${key}`);
    keys.add(key);
    const type = await r.u32();
    if (readMetadata(key)) {
      if (key === 'general.architecture') {
        if (type !== 8) throw new Error('general.architecture must be a string');
        metadata.set(key, await r.string(true, 64 * 1024));
      } else {
        if (![0, 2, 4, 10].includes(type)) throw new Error(`${key} must be an unsigned integer`);
        if (key.startsWith('general.') && type !== 4) throw new Error(`${key} must be UINT32`);
        metadata.set(key, await r.scalar(type));
      }
    } else await r.skipValue(type);
    records.push({ key, start, end: r.position });
  }
  const alignment = Number(metadata.get('general.alignment') ?? 32);
  if (alignment < 1 || alignment > MIB || (alignment & (alignment - 1)) !== 0) throw new Error('Invalid GGUF alignment: must be a power of two, at most 1 MiB');
  const tensors: Tensor[] = [];
  const names = new Set<string>();
  let totalElements = 0;
  for (let i = 0; i < tensorCount; i++) {
    const directoryStart = r.position;
    const name = await r.string(true, 64 * 1024);
    if (!name || name.includes('\0') || names.has(name)) throw new Error(`Invalid or duplicate GGUF tensor name: ${name}`);
    names.add(name);
    const dimensions = await r.u32();
    if (dimensions < 1 || dimensions > 4) throw new Error('GGUF tensors require 1 to 4 dimensions');
    const dims: number[] = [];
    let elements = 1;
    for (let d = 0; d < dimensions; d++) {
      const size = await r.u64();
      if (!size) throw new Error('GGUF tensor dimension must be positive');
      dims.push(size);
      elements = multiply(elements, size);
    }
    totalElements = add(totalElements, elements);
    const typePosition = r.position;
    const type = await r.u32();
    const offset = await r.u64();
    tensors.push({ name, dims, type, offset, elements, bytes: 0, directoryStart, typePosition });
  }
  const headerEnd = r.position;
  const dataStart = aligned(headerEnd, alignment);
  if (dataStart > HEADER_LIMIT) throw new Error('Aligned GGUF header exceeds 128 MiB safety limit');
  return { version, records, metadata, tensors, alignment, headerEnd, dataStart };
}

// Run for ALL tensors, including preserved heads/embeddings, before any output.
function validateDirectory(file: Blob, d: Directory): void {
  const splitCount = d.metadata.get('split.count') ?? 1;
  const splitNo = d.metadata.get('split.no') ?? 0;
  if (splitCount !== 1 || splitNo !== 0) throw new Error('Multi-shard GGUF inputs are not supported; supply one complete file');
  if (d.dataStart > file.size) throw new Error('Truncated GGUF data alignment');
  for (const t of d.tensors) {
    const codec = GGML_CODECS[t.type];
    if (!codec) throw new Error(`Unsupported GGML tensor type ${t.type} in ${t.name}; no repacking or relabeling is performed`);
    if (t.dims[0] % codec.block) throw new Error(`Invalid ${codec.name} row/block dimensions in ${t.name}`);
    t.bytes = multiply(t.elements / codec.block, codec.bytes);
    if (t.offset % d.alignment) throw new Error(`Misaligned GGUF tensor offset: ${t.name}`);
    const end = add(add(d.dataStart, t.offset), t.bytes);
    if (end > file.size) throw new Error(`Truncated GGUF tensor payload: ${t.name}`);
  }
  const sorted = [...d.tensors].sort((a, b) => a.offset - b.offset);
  let end = 0;
  for (const t of sorted) {
    if (t.offset < end) throw new Error(`Overlapping GGUF tensor offsets: ${t.name}`);
    end = add(t.offset, t.bytes);
  }
}

function auxiliary(name: string): boolean { return /mtp|nextn|dflash/i.test(name); }
function mtpCount(d: Directory): number {
  let count = 0;
  for (const [key, value] of d.metadata) if (key.endsWith('.nextn_predict_layers')) count = Math.max(count, Number(value));
  return count;
}
function info(file: Blob, d: Directory): ConversionInfo {
  const names = d.tensors.map(t => t.name.toLowerCase());
  const types = [...new Set(d.tensors.map(t => t.type))];
  const architecture = String(d.metadata.get('general.architecture') ?? 'unknown');
  return {
    architecture,
    // Describe actual tensor codecs, not a potentially misleading general.file_type.
    sourceLabel: types.map(type => GGML_CODECS[type]?.name ?? `unsupported type ${type}`).join(' + ') + (types.length > 1 ? ' (mixed)' : ''),
    tensorCount: d.tensors.length, inputBytes: file.size,
    hasMtp: mtpCount(d) > 0 || names.some(n => /mtp|nextn/.test(n)) || /mtp|nextn/i.test(architecture),
    hasDflash2: names.some(n => n.includes('dflash2')) || /dflash2/i.test(architecture) || d.records.some(r => /dflash2/i.test(r.key)),
    quantized: types.some(type => GGML_CODECS[type]?.block !== 1),
    supported: true, reason: null,
  };
}

/** Structural inspection only. Payload nonfinites/scale overflow are checked during conversion. */
export async function analyzeGguf(file: Blob): Promise<ConversionInfo> {
  let result: ConversionInfo = { architecture: 'unknown', sourceLabel: 'unknown', tensorCount: 0, inputBytes: file.size, hasMtp: false, hasDflash2: false, quantized: false, supported: false, reason: null };
  try {
    const directory = await parseDirectory(file);
    result = info(file, directory);
    validateDirectory(file, directory);
    return result;
  } catch (error) {
    return { ...result, supported: false, reason: error instanceof Error ? error.message : String(error) };
  }
}

function protectedBlocks(d: Directory): Set<string> {
  const blocks = new Set<string>();
  for (const t of d.tensors) {
    const match = /^(blk\.\d+)\./i.exec(t.name);
    if (match && auxiliary(t.name)) blocks.add(match[1].toLowerCase());
  }
  const count = mtpCount(d);
  if (count > 0) {
    const blockCount = d.metadata.get(`${d.metadata.get('general.architecture')}.block_count`);
    // Conservatively cover both conventions: block_count including or excluding
    // NextN layers. If ambiguous, retain all numbered blocks rather than guess.
    const first = typeof blockCount === 'number' ? Math.max(0, blockCount - count) : 0;
    for (const t of d.tensors) {
      const match = /^(blk\.(\d+))\./i.exec(t.name);
      if (match && Number(match[2]) >= first) blocks.add(match[1].toLowerCase());
    }
  }
  return blocks;
}
function eligible(t: Tensor, protectedBlockNames: Set<string>, architecture: string): boolean {
  const n = t.name.toLowerCase();
  if (t.dims.length < 2 || t.dims[0] % 32 || !/(?:^|\.)weight$/.test(n)) return false;
  if (/norm|embed|embd/.test(n) || auxiliary(n) || auxiliary(architecture)) return false;
  if (/(?:^|\.)(?:output|lm_head|output_head|head|classifier)(?:\.|$)/.test(n)) return false;
  const block = /^(blk\.\d+)\./.exec(n);
  return !block || !protectedBlockNames.has(block[1]);
}

function u32(value: number) {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setUint32(0, value, true);
  return bytes;
}
function u64(value: number) {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(safe(value, 'output uint64')), true);
  return bytes;
}
function uintRecord(key: string, value: number): Blob {
  const bytes = encoder.encode(key);
  return new Blob([u64(bytes.length), bytes, u32(4), u32(value)]);
}

async function prepare(file: Blob, target: QuantTarget, allowRequantization: boolean): Promise<Plan> {
  if (!Object.prototype.hasOwnProperty.call(TARGETS, target)) throw new Error(`Unsupported quantization target ${String(target)}`);
  const selected = TARGETS[target];
  const directory = await parseDirectory(file);
  validateDirectory(file, directory);
  const inspection = info(file, directory);
  const protectedBlockNames = protectedBlocks(directory);
  let offset = 0;
  let convertedTensors = 0;
  const tensors = directory.tensors.map(tensor => {
    const convert = tensor.type !== selected.type && eligible(tensor, protectedBlockNames, inspection.architecture);
    const type = convert ? selected.type : tensor.type;
    const bytes = convert ? multiply(tensor.elements / 32, GGML_CODECS[type].bytes) : tensor.bytes;
    const result = { tensor, type, offset, bytes, convert };
    offset = aligned(add(offset, bytes), directory.alignment);
    if (convert) convertedTensors++;
    return result;
  });
  // Conservative file-level consent: a mixed quantized source requires consent
  // for any conversion. A completely unchanged target-codec file may be copied.
  if (inspection.quantized && convertedTensors && allowRequantization !== true) {
    throw new Error('Already-quantized GGUF requires explicit allowRequantization=true; requantization is lossy');
  }
  const inferredFileTypes: Record<number, number> = { 0: 0, 1: 1, 2: 2, 3: 3, 6: 8, 7: 9, 8: 7, 12: 15, 13: 17, 14: 18, 30: 28 };
  const largest = directory.tensors.reduce((a, b) => a.elements >= b.elements ? a : b);
  // Standard MOSTLY_* file_type describes mixed quantization, NOT every tensor.
  // A no-op must not relabel an unrelated source as the requested target.
  const fileType = convertedTensors ? selected.fileType : Number(directory.metadata.get('general.file_type') ?? inferredFileTypes[largest.type]);
  const replacements = new Map<string, Blob>([
    ['general.file_type', uintRecord('general.file_type', fileType)],
    ['general.quantization_version', uintRecord('general.quantization_version', 2)],
  ]);
  const records: Blob[] = [];
  for (const record of directory.records) {
    records.push(replacements.get(record.key) ?? file.slice(record.start, record.end));
    replacements.delete(record.key);
  }
  records.push(...replacements.values());
  if (records.length > MAX_RECORDS) throw new Error('Output GGUF metadata count exceeds safety limit');
  const parts: BlobPart[] = [u32(0x46554747), u32(directory.version), u64(tensors.length), u64(records.length), ...records];
  for (const t of tensors) {
    parts.push(file.slice(t.tensor.directoryStart, t.tensor.typePosition), u32(t.type), u64(t.offset));
  }
  const rawHeader = new Blob(parts);
  const dataStart = aligned(rawHeader.size, directory.alignment);
  if (dataStart > HEADER_LIMIT) throw new Error('Output GGUF header exceeds 128 MiB safety limit');
  const header = new Blob([rawHeader, new Uint8Array(dataStart - rawHeader.size)]);
  return { directory, tensors, header, summary: { outputBytes: add(dataStart, offset), convertedTensors, preservedTensors: tensors.length - convertedTensors } };
}

export async function planGguf(file: Blob, target: QuantTarget, allowRequantization: boolean): Promise<Summary> {
  return (await prepare(file, target, allowRequantization)).summary;
}

/**
 * Bounded-memory conversion. Header and tensor blocks are written in <=1 MiB
 * chunks with backpressure; decoded working memory is also <=1 MiB per chunk.
 * completedBytes/totalBytes count OUTPUT bytes; tensorIndex counts finished tensors.
 * On any rejection the caller MUST abort/discard its partial destination. In
 * particular, directory validation is pre-output, but payload validation streams.
 */
export async function convertGguf(
  file: Blob,
  target: QuantTarget,
  allowRequantization: boolean,
  write: (bytes: Uint8Array) => Promise<void>,
  onProgress: (progress: Progress) => void,
): Promise<Summary> {
  const plan = await prepare(file, target, allowRequantization);
  const totalBytes = plan.summary.outputBytes;
  const tensorCount = plan.tensors.length;
  let completedBytes = 0;
  const emit = async (bytes: Uint8Array, tensorIndex: number) => {
    await write(bytes);
    completedBytes = add(completedBytes, bytes.length);
    onProgress({ completedBytes, totalBytes, tensorIndex, tensorCount });
  };
  onProgress({ completedBytes: 0, totalBytes, tensorIndex: 0, tensorCount });
  for (let start = 0; start < plan.header.size; start += MIB) {
    await emit(new Uint8Array(await plan.header.slice(start, start + MIB).arrayBuffer()), 0);
  }
  for (let index = 0; index < tensorCount; index++) {
    const t = plan.tensors[index];
    const codec = GGML_CODECS[t.tensor.type];
    // Float source chunks use multiples of 32 values; K codecs use full 256 blocks.
    const groupValues = Math.max(32, codec.block);
    const groupBytes = multiply(groupValues / codec.block, codec.bytes);
    const groups = Math.max(1, Math.floor(MIB / Math.max(groupBytes, groupValues * 4)));
    const chunkBytes = groups * groupBytes;
    const start = add(plan.directory.dataStart, t.tensor.offset);
    let produced = 0;
    for (let consumed = 0; consumed < t.tensor.bytes;) {
      const n = Math.min(chunkBytes, t.tensor.bytes - consumed);
      const input = new Uint8Array(await file.slice(start + consumed, start + consumed + n).arrayBuffer());
      if (input.length !== n) throw new Error(`Truncated tensor read: ${t.tensor.name}`);
      const decoded = decodeGgml(t.tensor.type, input); // Validate preserved tensors too.
      const output = t.convert ? encodeGgml(t.type as 2 | 6 | 8, decoded) : input;
      produced = add(produced, output.length);
      consumed += n;
      await emit(output, consumed === t.tensor.bytes && aligned(t.bytes, plan.directory.alignment) === t.bytes ? index + 1 : index);
    }
    if (produced !== t.bytes) throw new Error(`Output tensor size mismatch: ${t.tensor.name}`);
    const padding = aligned(t.bytes, plan.directory.alignment) - t.bytes;
    if (padding) await emit(new Uint8Array(padding), index + 1);
  }
  if (completedBytes !== totalBytes) throw new Error('Output GGUF size mismatch');
  return plan.summary;
}
