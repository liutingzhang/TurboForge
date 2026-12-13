import { GGML_CODECS, decodeGgml, encodeGgml } from './ggufCodec.ts';
import directoryTemplate from './ninfer/qwen35StandaloneDirectory.json';
import methodsTemplate from './ninfer/qwen35StandaloneMethods.json';

const HEADER_LIMIT = 128 * 1024 * 1024;
const MAX_RECORDS = 100_000;
const MAX_ARRAY_ELEMENTS = 10_000_000;
const CHUNK = 4 * 1024 * 1024;
const decoder = new TextDecoder('utf-8', { fatal: true });
const encoder = new TextEncoder();
const QWEN_SPLIT = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

type Value = string | number | boolean | Value[];
export interface NinferGgufTensor {
  name: string;
  dims: number[];
  type: number;
  offset: number;
  elements: number;
  bytes: number;
}
export interface NinferGguf {
  metadata: Map<string, Value>;
  tensors: Map<string, NinferGgufTensor>;
  dataStart: number;
}
export interface NinferPlan {
  supported: boolean;
  reason: string | null;
  outputBytes: number;
}
export interface NinferResult {
  outputBytes: number;
  objects: number;
  parameters: number;
}

interface MethodSpec {
  object: string;
  parameters: string[];
  method: string;
  format: string;
  layout: string;
  shape: number[];
}
interface ArtifactObject {
  id: string;
  offset: number;
  bytes: number;
  kind?: string;
  shape?: number[];
  format?: string;
  layout?: string;
  encoding?: string;
}

const methods = methodsTemplate as MethodSpec[];
const methodByObject = new Map(methods.map((m) => [m.object, m]));

function safe(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`${label} 越界或整数溢出`);
  return value;
}
function add(a: number, b: number): number { return safe(a + b, '字节/元素数'); }
function mul(a: number, b: number): number { return safe(a * b, '字节/元素数'); }
function align(value: number, alignment: number): number { return add(value, (alignment - value % alignment) % alignment); }
function product(shape: number[]): number { return shape.reduce((a, b) => mul(a, b), 1); }

class Cursor {
  position = 0;
  private cache = new Uint8Array(0);
  private cacheStart = 0;
  constructor(private readonly file: Blob) {}
  private end(n: number): number {
    const end = add(this.position, n);
    if (end > HEADER_LIMIT) throw new Error('GGUF 头部超过 128 MiB 安全上限');
    if (end > this.file.size) throw new Error('GGUF 头部被截断');
    return end;
  }
  private async take(n: number): Promise<Uint8Array> {
    const end = this.end(n);
    if (this.position < this.cacheStart || end > this.cacheStart + this.cache.length) {
      this.cacheStart = this.position;
      this.cache = new Uint8Array(await this.file.slice(this.position, Math.min(this.file.size, HEADER_LIMIT, this.position + Math.max(64 * 1024, n))).arrayBuffer());
    }
    const bytes = this.cache.subarray(this.position - this.cacheStart, end - this.cacheStart);
    if (bytes.length !== n) throw new Error('GGUF 头部读取失败');
    this.position = end;
    return bytes;
  }
  skip(n: number): void { this.position = this.end(n); }
  async u32(): Promise<number> {
    const bytes = await this.take(4);
    return new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
  }
  async u64(): Promise<number> {
    const bytes = await this.take(8);
    const value = new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true);
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('GGUF uint64 超出安全范围');
    return Number(value);
  }
  async string(): Promise<string> {
    const length = await this.u64();
    if (length > 64 * 1024 * 1024) throw new Error('GGUF 字符串超过安全上限');
    return decoder.decode(await this.take(length));
  }
  async value(type: number, depth = 0): Promise<Value> {
    if (depth > 1) throw new Error('GGUF 不支持嵌套数组');
    if (type === 8) return this.string();
    if (type === 9) {
      const elementType = await this.u32();
      const count = await this.u64();
      if (count > MAX_ARRAY_ELEMENTS || elementType === 9) throw new Error('GGUF 数组类型或长度不受支持');
      const values: Value[] = [];
      for (let i = 0; i < count; i++) values.push(await this.value(elementType, depth + 1));
      return values;
    }
    const sizes: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
    const size = sizes[type];
    if (!size) throw new Error(`GGUF 元数据类型 ${type} 不受支持`);
    const bytes = await this.take(size);
    const view = new DataView(bytes.buffer, bytes.byteOffset, size);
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
        if (value > 1) throw new Error('GGUF 布尔值无效');
        return Boolean(value);
      }
      case 10:
      case 11: {
        const value = type === 10 ? view.getBigUint64(0, true) : view.getBigInt64(0, true);
        const number = Number(value);
        if (!Number.isSafeInteger(number)) throw new Error('GGUF 整数超出安全范围');
        return number;
      }
      case 12: return view.getFloat64(0, true);
      default: throw new Error('GGUF 元数据类型无效');
    }
  }
  async skipValue(type: number): Promise<void> {
    if (type === 8) { this.skip(await this.u64()); return; }
    if (type === 9) {
      const elementType = await this.u32();
      const count = await this.u64();
      if (count > MAX_ARRAY_ELEMENTS || elementType === 9) throw new Error('GGUF 数组类型或长度不受支持');
      if (elementType === 8) {
        for (let i = 0; i < count; i++) this.skip(await this.u64());
      } else {
        const sizes: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
        const size = sizes[elementType];
        if (!size) throw new Error('GGUF 数组元素类型不受支持');
        this.skip(mul(count, size));
      }
      return;
    }
    const sizes: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
    const size = sizes[type];
    if (!size) throw new Error('GGUF 元数据类型不受支持');
    this.skip(size);
  }
}

const NEEDED_METADATA = new Set([
  'general.architecture', 'general.file_type', 'general.alignment', 'split.count', 'split.no',
  'qwen35.embedding_length', 'qwen35.block_count', 'qwen35.context_length', 'qwen35.feed_forward_length',
  'qwen35.attention.head_count', 'qwen35.attention.head_count_kv', 'qwen35.attention.key_length',
  'qwen35.full_attention_interval', 'qwen35.ssm.conv_kernel', 'qwen35.ssm.state_size',
  'qwen35.ssm.time_step_rank', 'qwen35.ssm.group_count', 'qwen35.ssm.inner_size',
  'qwen35.rope.dimension_count', 'qwen35.rope.dimension_sections',
  'qwen35.attention.layer_norm_rms_epsilon', 'qwen35.rope.freq_base',
  'tokenizer.ggml.model', 'tokenizer.ggml.pre', 'tokenizer.chat_template', 'tokenizer.ggml.tokens',
  'tokenizer.ggml.token_type', 'tokenizer.ggml.merges', 'tokenizer.ggml.bos_token_id',
  'tokenizer.ggml.eos_token_id', 'tokenizer.ggml.padding_token_id', 'tokenizer.ggml.add_bos_token',
]);

export async function readNinferGguf(file: Blob): Promise<NinferGguf> {
  const cursor = new Cursor(file);
  if (await cursor.u32() !== 0x46554747) throw new Error('不是小端 GGUF 文件');
  const version = await cursor.u32();
  if (version !== 2 && version !== 3) throw new Error('仅支持 GGUF v2/v3');
  const tensorCount = await cursor.u64();
  const kvCount = await cursor.u64();
  if (!tensorCount || tensorCount > MAX_RECORDS || kvCount > MAX_RECORDS) throw new Error('GGUF 张量或元数据数量不受支持');
  const metadata = new Map<string, Value>();
  const keys = new Set<string>();
  for (let i = 0; i < kvCount; i++) {
    const key = await cursor.string();
    if (!key || key.includes('\0') || keys.has(key)) throw new Error('GGUF 元数据键无效或重复');
    keys.add(key);
    const type = await cursor.u32();
    if (NEEDED_METADATA.has(key)) metadata.set(key, await cursor.value(type));
    else await cursor.skipValue(type);
  }
  const alignment = Number(metadata.get('general.alignment') ?? 32);
  if (alignment < 1 || alignment > 1024 * 1024 || (alignment & (alignment - 1)) !== 0) throw new Error('GGUF 对齐参数无效');
  const tensors = new Map<string, NinferGgufTensor>();
  let totalElements = 0;
  for (let i = 0; i < tensorCount; i++) {
    const name = await cursor.string();
    if (!name || name.includes('\0') || tensors.has(name)) throw new Error('GGUF 张量名无效或重复');
    const rank = await cursor.u32();
    if (rank < 1 || rank > 4) throw new Error('GGUF 张量维数不受支持');
    const dims: number[] = [];
    let elements = 1;
    for (let d = 0; d < rank; d++) {
      const size = await cursor.u64();
      if (!size) throw new Error('GGUF 张量维度必须为正');
      dims.push(size);
      elements = mul(elements, size);
    }
    totalElements = add(totalElements, elements);
    const type = await cursor.u32();
    const offset = await cursor.u64();
    const codec = GGML_CODECS[type];
    if (!codec || elements % codec.block) throw new Error(`GGUF 张量 ${name} 的编码或块长度不受支持`);
    tensors.set(name, { name, dims, type, offset, elements, bytes: mul(elements / codec.block, codec.bytes) });
  }
  const dataStart = align(cursor.position, alignment);
  if (dataStart > HEADER_LIMIT) throw new Error('GGUF 数据起点超过安全上限');
  let end = dataStart;
  for (const tensor of [...tensors.values()].sort((a, b) => a.offset - b.offset)) {
    if (tensor.offset < end - dataStart) throw new Error('GGUF 张量区间重叠');
    end = add(end, tensor.offset - (end - dataStart));
    end = add(end, tensor.bytes);
  }
  if (end > file.size) throw new Error('GGUF 张量数据被截断');
  if (Number(metadata.get('split.count') ?? 1) !== 1 || Number(metadata.get('split.no') ?? 0) !== 0) {
    throw new Error('浏览器 .ninfer 直出仅支持完整单文件 GGUF');
  }
  return { metadata, tensors, dataStart };
}

function mdString(metadata: Map<string, Value>, key: string): string {
  const value = metadata.get(key);
  if (typeof value !== 'string' || !value) throw new Error(`GGUF 缺少字符串元数据：${key}`);
  return value;
}
function mdNumber(metadata: Map<string, Value>, key: string): number {
  const value = metadata.get(key);
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) throw new Error(`GGUF 缺少有效数值元数据：${key}`);
  return value;
}
function mdArray(metadata: Map<string, Value>, key: string): Value[] {
  const value = metadata.get(key);
  if (!Array.isArray(value)) throw new Error(`GGUF 缺少数组元数据：${key}`);
  return value;
}

export function supportsNinferStandalone(inspection: {
  architecture: string; fileType: number | null; hiddenSize: number | null; blockCount: number | null;
  contextLength: number | null; hasTokenizer: boolean; tokenizerModel: string | null; tokenizerPre: string | null;
  hasOutputWeight: boolean; hasMtp: boolean; hasDflash2: boolean; splitCount: number;
} | null): boolean {
  return Boolean(inspection && inspection.architecture === 'qwen35' && inspection.fileType === 7
    && inspection.hiddenSize === 1024 && inspection.blockCount === 24 && inspection.contextLength === 262144
    && inspection.hasTokenizer && inspection.tokenizerModel === 'gpt2' && inspection.tokenizerPre === 'qwen2'
    && inspection.hasOutputWeight && !inspection.hasMtp && !inspection.hasDflash2 && inspection.splitCount === 1);
}

export function estimateNinferBytes(): number {
  return directoryTemplate.files[0].payload_bytes + 2 * 1024 * 1024;
}

function validateMetadata(gguf: NinferGguf): void {
  const m = gguf.metadata;
  const expected: Record<string, number> = {
    'general.file_type': 7,
    'qwen35.embedding_length': 1024,
    'qwen35.block_count': 24,
    'qwen35.context_length': 262144,
    'qwen35.feed_forward_length': 3584,
    'qwen35.attention.head_count': 8,
    'qwen35.attention.head_count_kv': 2,
    'qwen35.attention.key_length': 256,
    'qwen35.full_attention_interval': 4,
    'qwen35.ssm.conv_kernel': 4,
    'qwen35.ssm.state_size': 128,
    'qwen35.ssm.time_step_rank': 16,
    'qwen35.ssm.group_count': 16,
    'qwen35.ssm.inner_size': 2048,
    'qwen35.rope.dimension_count': 64,
  };
  if (mdString(m, 'general.architecture') !== 'qwen35') throw new Error('浏览器 .ninfer 直出当前仅支持 Qwen3.5 dense');
  for (const [key, value] of Object.entries(expected)) if (mdNumber(m, key) !== value) throw new Error(`GGUF 几何参数与已验证 Qwen3.5 0.8B 路线不匹配：${key}`);
  if (Math.abs(mdNumber(m, 'qwen35.attention.layer_norm_rms_epsilon') - 1e-6) > 1e-12) throw new Error('Qwen3.5 RMSNorm epsilon 与已验证路线不匹配');
  if (mdNumber(m, 'qwen35.rope.freq_base') !== 10_000_000) throw new Error('Qwen3.5 RoPE 频率与已验证路线不匹配');
  const sections = mdArray(m, 'qwen35.rope.dimension_sections');
  if (sections.length < 3 || sections.slice(0, 3).some((v) => v !== 11 && v !== 10) || sections.slice(3).some((v) => v !== 0)
    || sections.reduce<number>((a, b) => a + Number(b), 0) !== 32) {
    throw new Error('Qwen3.5 MRoPE 分段与已验证路线不匹配');
  }
  if (mdString(m, 'tokenizer.ggml.model') !== 'gpt2' || mdString(m, 'tokenizer.ggml.pre') !== 'qwen2') throw new Error('仅支持内嵌 Qwen2 BPE 分词器');
  if (!mdString(m, 'tokenizer.chat_template')) throw new Error('GGUF 缺少聊天模板');
  if ([...gguf.tensors.keys()].some((name) => /nextn|mtp/i.test(name))) throw new Error('当前浏览器 .ninfer 直出尚未验证 MTP 张量，拒绝静默丢弃');
}

interface Resources {
  config: Record<string, unknown>;
  payloads: Map<string, Uint8Array>;
}

function buildResources(gguf: NinferGguf): Resources {
  validateMetadata(gguf);
  const m = gguf.metadata;
  const tokens = mdArray(m, 'tokenizer.ggml.tokens');
  const tokenTypes = mdArray(m, 'tokenizer.ggml.token_type');
  const merges = mdArray(m, 'tokenizer.ggml.merges');
  if (!tokens.length || tokens.length !== 248320 || tokens.some((t) => typeof t !== 'string') || new Set(tokens.map(String)).size !== tokens.length) throw new Error('GGUF 词表为空、尺寸不符或含重复词元');
  if (!gguf.tensors.has('output.weight')) throw new Error('已验证路线需要独立 output.weight，不支持 tied embeddings');
  if (tokenTypes.length !== tokens.length || tokenTypes.some((t) => typeof t !== 'number' || t < 1 || t > 6)) throw new Error('GGUF token_type 与词表不匹配');
  if (!merges.length || merges.some((merge) => typeof merge !== 'string' || merge.split(' ').length !== 2)) throw new Error('GGUF BPE merges 无效');
  const vocab: Record<string, number> = {};
  tokens.forEach((token, i) => { vocab[String(token)] = i; });
  const added = tokens.flatMap((token, i) => Number(tokenTypes[i]) === 3 || Number(tokenTypes[i]) === 4
    ? [{ id: i, content: String(token), single_word: false, lstrip: false, rstrip: false, normalized: false, special: Number(tokenTypes[i]) === 3 }]
    : []);
  const byteLevel = { type: 'ByteLevel', add_prefix_space: false, trim_offsets: false, use_regex: false };
  const tokenizer = {
    version: '1.0', truncation: null, padding: null, added_tokens: added,
    normalizer: { type: 'NFC' },
    pre_tokenizer: { type: 'Sequence', pretokenizers: [
      { type: 'Split', pattern: { Regex: QWEN_SPLIT }, behavior: 'Isolated', invert: false }, byteLevel,
    ] },
    post_processor: byteLevel, decoder: byteLevel,
    model: { type: 'BPE', dropout: null, unk_token: null, continuing_subword_prefix: '', end_of_word_suffix: '',
      fuse_unk: false, byte_fallback: false, ignore_merges: false, vocab, merges: merges.map((merge) => String(merge).split(' ')) },
  };
  const special: Record<string, string> = {};
  for (const name of ['bos', 'eos', 'padding']) {
    const id = m.get(`tokenizer.ggml.${name}_token_id`);
    if (typeof id !== 'number' || !Number.isInteger(id) || id < 0 || id >= tokens.length) throw new Error(`GGUF 缺少有效特殊词元 ID：${name}`);
    special[`${name === 'padding' ? 'pad' : name}_token`] = String(tokens[id]);
  }
  if (special.pad_token !== '<|endoftext|>' || (m.get('tokenizer.ggml.add_bos_token') ?? false) !== false) throw new Error('GGUF 特殊词元规则与 Qwen3.5 前端不兼容');
  const tokenizerConfig = {
    ...special, add_bos_token: false, add_prefix_space: false, chat_template: mdString(m, 'tokenizer.chat_template'),
    added_tokens_decoder: Object.fromEntries(added.map((token) => [String(token.id), token])),
  };
  const layerTypes = Array.from({ length: 24 }, (_, i) => i % 4 === 3 ? 'full_attention' : 'linear_attention');
  const config = {
    architectures: ['Qwen3_5ForCausalLM'], model_type: 'qwen3_5_text', hidden_size: 1024, vocab_size: tokens.length,
    num_hidden_layers: 24, max_position_embeddings: 262144, tie_word_embeddings: false,
    rms_norm_eps: mdNumber(m, 'qwen35.attention.layer_norm_rms_epsilon'), layer_types: layerTypes,
    num_attention_heads: 8, num_key_value_heads: 2, head_dim: 256,
    rope_parameters: { rope_theta: mdNumber(m, 'qwen35.rope.freq_base'), partial_rotary_factor: 0.25,
      mrope_section: [11, 11, 10] },
    linear_num_key_heads: 16, linear_key_head_dim: 128, linear_num_value_heads: 16, linear_value_head_dim: 128,
    linear_conv_kernel_dim: 4, intermediate_size: 3584,
  };
  const json = (value: unknown) => encoder.encode(JSON.stringify(value));
  return {
    config,
    payloads: new Map([
      ['resource/text/tokenizer.json', json(tokenizer)],
      ['resource/text/tokenizer_config.json', json(tokenizerConfig)],
      ['resource/text/chat_template.jinja', encoder.encode(mdString(m, 'tokenizer.chat_template'))],
      ['resource/text/generation_config.json', json({ eos_token_id: m.get('tokenizer.ggml.eos_token_id'), pad_token_id: m.get('tokenizer.ggml.padding_token_id') })],
    ]),
  };
}

interface ParameterSpec {
  tensor: string;
  startRow?: number;
  rowCount?: number;
  gather?: 'query' | 'gate';
  transform?: 'normShift' | 'aLog' | 'convTranspose';
}

function parameterSpec(parameter: string): ParameterSpec {
  const embedding = parameter.match(/^text\/layers\/(\d+)\/(.+)$/);
  if (parameter === 'text/token_embedding') return { tensor: 'token_embd.weight' };
  if (parameter === 'text/output_head') return { tensor: 'output.weight' };
  if (parameter === 'text/final_norm') return { tensor: 'output_norm.weight', transform: 'normShift' };
  if (!embedding) throw new Error(`未知 NInfer 参数：${parameter}`);
  const layer = embedding[1];
  const role = embedding[2];
  const base = `blk.${layer}.`;
  const table: Record<string, ParameterSpec> = {
    'gdn/query': { tensor: `${base}attn_qkv.weight`, startRow: 0, rowCount: 2048 },
    'gdn/key': { tensor: `${base}attn_qkv.weight`, startRow: 2048, rowCount: 2048 },
    'gdn/value': { tensor: `${base}attn_qkv.weight`, startRow: 4096, rowCount: 2048 },
    'gdn/z': { tensor: `${base}attn_gate.weight` },
    'gdn/a_projection': { tensor: `${base}ssm_alpha.weight` },
    'gdn/b_projection': { tensor: `${base}ssm_beta.weight` },
    'gdn/a_log': { tensor: `${base}ssm_a`, transform: 'aLog' },
    'gdn/dt_bias': { tensor: `${base}ssm_dt.bias` },
    'gdn/convolution': { tensor: `${base}ssm_conv1d.weight`, transform: 'convTranspose' },
    'gdn/norm': { tensor: `${base}ssm_norm.weight` },
    'gdn/output': { tensor: `${base}ssm_out.weight` },
    'mlp/gate': { tensor: `${base}ffn_gate.weight` },
    'mlp/up': { tensor: `${base}ffn_up.weight` },
    'mlp/down': { tensor: `${base}ffn_down.weight` },
    'input_norm': { tensor: `${base}attn_norm.weight`, transform: 'normShift' },
    'post_attention_norm': { tensor: `${base}post_attention_norm.weight`, transform: 'normShift' },
    'attention/query': { tensor: `${base}attn_q.weight`, gather: 'query' },
    'attention/gate': { tensor: `${base}attn_q.weight`, gather: 'gate' },
    'attention/key': { tensor: `${base}attn_k.weight` },
    'attention/value': { tensor: `${base}attn_v.weight` },
    'attention/query_norm': { tensor: `${base}attn_q_norm.weight`, transform: 'normShift' },
    'attention/key_norm': { tensor: `${base}attn_k_norm.weight`, transform: 'normShift' },
    'attention/output': { tensor: `${base}attn_output.weight` },
  };
  const spec = table[role];
  if (!spec) throw new Error(`未知 NInfer 参数：${parameter}`);
  return spec;
}

function validateMethods(gguf: NinferGguf): void {
  for (const method of methods) {
    let elements = 0;
    for (const parameter of method.parameters) {
      const spec = parameterSpec(parameter);
      const tensor = gguf.tensors.get(spec.tensor);
      if (!tensor) throw new Error(`GGUF 缺少必需张量：${spec.tensor}`);
      if (spec.gather) elements += 2048 * tensorCols(tensor);
      else if (spec.startRow !== undefined) elements += (spec.rowCount ?? tensorRows(tensor) - spec.startRow) * tensorCols(tensor);
      else elements += tensor.elements;
    }
    if (elements !== product(method.shape)) throw new Error(`NInfer 参数尺寸与模板不匹配：${method.object}`);
  }
}

function tensorRows(tensor: NinferGgufTensor): number {
  if (tensor.dims.length !== 2) throw new Error(`${tensor.name} 应为二维张量`);
  return tensor.dims[1];
}
function tensorCols(tensor: NinferGgufTensor): number {
  if (tensor.dims.length !== 2) throw new Error(`${tensor.name} 应为二维张量`);
  return tensor.dims[0];
}

function extract(values: Float32Array, tensor: NinferGgufTensor, spec: ParameterSpec): Float32Array {
  if (tensor.dims.length !== 1 && tensor.dims.length !== 2) throw new Error(`${tensor.name} 维度不受支持`);
  const cols = tensor.dims.length === 2 ? tensorCols(tensor) : 1;
  const rows = tensor.dims.length === 2 ? tensorRows(tensor) : tensor.elements;
  let result: Float32Array;
  if (spec.gather) {
    if (rows !== 4096 || cols !== 1024) throw new Error(`${tensor.name} 不是已验证的 Qwen3.5 Q/Gate 形状`);
    result = new Float32Array(2048 * cols);
    for (let head = 0; head < 8; head++) {
      const source = head * 512 + (spec.gather === 'gate' ? 256 : 0);
      result.set(values.subarray(source * cols, (source + 256) * cols), head * 256 * cols);
    }
  } else if (spec.startRow !== undefined) {
    const count = spec.rowCount ?? rows - spec.startRow;
    if (spec.startRow + count > rows) throw new Error(`${tensor.name} 行范围越界`);
    result = values.slice(spec.startRow * cols, (spec.startRow + count) * cols);
  } else result = values.slice();
  if (spec.transform === 'normShift') {
    for (let i = 0; i < result.length; i++) result[i] = Math.fround(result[i] - 1);
  } else if (spec.transform === 'aLog') {
    for (let i = 0; i < result.length; i++) {
      if (!(result[i] < 0) || !Number.isFinite(result[i])) throw new Error(`${tensor.name} 含无效 A_log`);
      result[i] = Math.log(-result[i]);
    }
  } else if (spec.transform === 'convTranspose') {
    if (tensor.dims.length !== 2 || tensor.dims[0] !== 4 || tensor.dims[1] !== 6144) throw new Error(`${tensor.name} 不是已验证的 Conv1d 形状`);
    const transposed = new Float32Array(result.length);
    for (let channel = 0; channel < 6144; channel++) for (let kernel = 0; kernel < 4; kernel++) transposed[kernel * 6144 + channel] = result[channel * 4 + kernel];
    result = transposed;
  }
  for (const value of result) if (!Number.isFinite(value)) throw new Error(`${tensor.name} 变换后含 NaN/Inf`);
  return result;
}

function bf16Bytes(values: Float32Array): Uint8Array {
  const bytes = new Uint8Array(values.length * 2);
  const view = new DataView(bytes.buffer);
  const scratch = new ArrayBuffer(4);
  const bits = new DataView(scratch);
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw new Error('BF16 写入拒绝 NaN/Inf');
    bits.setFloat32(0, values[i], true);
    let raw = bits.getUint32(0, true);
    if ((raw & 0x7f800000) === 0x7f800000 && (raw & 0x007fffff)) raw |= 0x00400000;
    const rounded = (raw + 0x7fff + ((raw >>> 16) & 1)) >>> 0;
    view.setUint16(i * 2, rounded >>> 16, true);
  }
  return bytes;
}
function f32Bytes(values: Float32Array): Uint8Array {
  const bytes = new Uint8Array(values.length * 4);
  new DataView(bytes.buffer).setFloat32(0, values[0] ?? 0, true);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw new Error('FP32 写入拒绝 NaN/Inf');
    view.setFloat32(i * 4, values[i], true);
  }
  return bytes;
}
function encodedBytes(format: string, values: Float32Array): Uint8Array {
  if (format === 'gguf_q8_0') return encodeGgml(8, values);
  if (format === 'bf16') return bf16Bytes(values);
  if (format === 'fp32') return f32Bytes(values);
  throw new Error(`不支持的 NInfer 对象格式：${format}`);
}
function formatBytes(format: string, shape: number[]): number {
  const elements = product(shape);
  if (format === 'gguf_q8_0') return mul(elements / 32, 34);
  if (format === 'bf16') return mul(elements, 2);
  if (format === 'fp32') return mul(elements, 4);
  throw new Error(`未知 NInfer 格式：${format}`);
}

async function writeChunk(stream: FileSystemWritableFileStream, bytes: Uint8Array, progress: (n: number) => void): Promise<void> {
  for (let offset = 0; offset < bytes.length; offset += CHUNK) {
    const chunk = bytes.slice(offset, Math.min(bytes.length, offset + CHUNK));
    await stream.write(chunk.buffer);
    progress(chunk.length);
  }
}
async function copyTensor(stream: FileSystemWritableFileStream, file: Blob, gguf: NinferGguf, tensor: NinferGgufTensor,
  progress: (n: number) => void): Promise<void> {
  for (let offset = 0; offset < tensor.bytes; offset += CHUNK) {
    const end = Math.min(tensor.bytes, offset + CHUNK);
    const bytes = new Uint8Array(await file.slice(gguf.dataStart + tensor.offset + offset, gguf.dataStart + tensor.offset + end).arrayBuffer());
    await stream.write(bytes.buffer);
    progress(bytes.length);
  }
}
async function decodedTensor(file: Blob, gguf: NinferGguf, name: string): Promise<{ tensor: NinferGgufTensor; values: Float32Array }> {
  const tensor = gguf.tensors.get(name);
  if (!tensor) throw new Error(`GGUF 缺少必需张量：${name}`);
  const bytes = new Uint8Array(await file.slice(gguf.dataStart + tensor.offset, gguf.dataStart + tensor.offset + tensor.bytes).arrayBuffer());
  return { tensor, values: decodeGgml(tensor.type, bytes) };
}

async function writeMethod(stream: FileSystemWritableFileStream, file: Blob, gguf: NinferGguf, method: MethodSpec,
  progress: (n: number) => void): Promise<void> {
  const cache = new Map<string, { tensor: NinferGgufTensor; values: Float32Array }>();
  for (const parameter of method.parameters) {
    const spec = parameterSpec(parameter);
    const tensor = gguf.tensors.get(spec.tensor);
    if (!tensor) throw new Error(`GGUF 缺少必需张量：${spec.tensor}`);
    const rawCopy = method.format === 'gguf_q8_0' && tensor.type === 8 && !spec.transform && !spec.gather && spec.startRow === undefined;
    if (rawCopy) {
      await copyTensor(stream, file, gguf, tensor, progress);
      continue;
    }
    let decoded = cache.get(spec.tensor);
    if (!decoded) {
      decoded = await decodedTensor(file, gguf, spec.tensor);
      cache.set(spec.tensor, decoded);
    }
    const values = extract(decoded.values, decoded.tensor, spec);
    await writeChunk(stream, encodedBytes(method.format, values), progress);
  }
}

function u64(value: number): Uint8Array {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(value), true);
  return bytes;
}

async function verifyNinferFile(output: File, expected: { objects: number; parameters: number; payloadBytes: number }): Promise<void> {
  const header = new DataView(await output.slice(0, 32).arrayBuffer());
  const magic = new TextDecoder().decode(new Uint8Array(await output.slice(0, 8).arrayBuffer()));
  const jsonBytes = Number(header.getBigUint64(8, true));
  if (magic !== 'NINFER\0\x03' || !jsonBytes || jsonBytes > output.size - 32) throw new Error('NInfer 容器头校验失败');
  const directory = JSON.parse(new TextDecoder().decode(await output.slice(32, 32 + jsonBytes).arrayBuffer())) as {
    objects: ArtifactObject[]; bindings: Record<string, unknown>; uses: unknown[]; files: { payload_bytes: number }[];
  };
  if (directory.objects.length !== expected.objects || Object.keys(directory.bindings).length !== expected.parameters
    || directory.files[0]?.payload_bytes !== expected.payloadBytes) throw new Error('NInfer 目录计数或长度校验失败');
  let end = 0;
  for (const object of [...directory.objects].sort((a, b) => a.offset - b.offset)) {
    if (object.offset < end || (object.kind === 'tensor' && object.offset % 256)) throw new Error('NInfer 对象偏移或对齐校验失败');
    end = add(object.offset, object.bytes);
  }
  if (end !== expected.payloadBytes || output.size !== add(align(add(32, jsonBytes), 4096), expected.payloadBytes)) {
    throw new Error('NInfer 文件总长度校验失败');
  }
}

export async function convertGgufToNinfer(file: Blob, storageKey: string, onProgress: (completedBytes: number, totalBytes: number) => void,
  shouldCancel: () => boolean = () => false, onPhase: (phase: string) => void = () => {}): Promise<{ output: File; result: NinferResult }> {
  onPhase('解析 GGUF 元数据与张量目录');
  const gguf = await readNinferGguf(file);
  if (shouldCancel()) throw new DOMException('已取消转换', 'AbortError');
  onPhase('重建配置、分词器与聊天模板');
  const resources = buildResources(gguf);
  validateMethods(gguf);
  if (shouldCancel()) throw new DOMException('已取消转换', 'AbortError');
  const directory = JSON.parse(JSON.stringify(directoryTemplate)) as {
    components: Record<string, { config: Record<string, unknown> }>;
    objects: ArtifactObject[];
    metadata: Record<string, unknown>;
    provenance: Record<string, unknown>;
    files: { path: string | null; payload_bytes: number }[];
  };
  directory.components.text.config = resources.config;
  directory.metadata.name = file instanceof File ? file.name.replace(/\.gguf$/i, '') : 'turboforge-ninfer';
  directory.provenance = { converter: 'turboforge-web-ninfer-v3', recipe: 'qwen35_standalone_q8_0' };
  const payloads = new Map<string, Uint8Array>(resources.payloads);
  let payloadBytes = 0;
  for (const object of directory.objects) {
    if (object.kind === 'resource') {
      const payload = payloads.get(object.id);
      if (!payload) throw new Error(`缺少 NInfer 资源：${object.id}`);
      object.offset = payloadBytes;
      object.bytes = payload.length;
      payloadBytes = add(payloadBytes, payload.length);
      continue;
    }
    const method = methodByObject.get(object.id);
    if (!method) throw new Error(`缺少 NInfer 权重配方：${object.id}`);
    const bytes = formatBytes(method.format, method.shape);
    if (object.bytes !== bytes) throw new Error(`NInfer 模板尺寸不匹配：${object.id}`);
    object.offset = align(payloadBytes, 256);
    payloadBytes = add(object.offset, bytes);
    object.bytes = bytes;
  }
  directory.files[0].payload_bytes = payloadBytes;
  const jsonBytes = encoder.encode(JSON.stringify(directory));
  const payloadStart = align(add(32, jsonBytes.length), 4096);
  const outputBytes = add(payloadStart, payloadBytes);
  onPhase('写入 NInfer v3 容器');
  onProgress(0, outputBytes);
  if (!navigator.storage?.getDirectory) throw new Error('此浏览器不支持大文件临时磁盘，请使用新版 Chrome / Edge');
  const estimate = await navigator.storage.estimate();
  if (estimate.quota !== undefined && outputBytes > estimate.quota - (estimate.usage ?? 0)) throw new Error('浏览器可用临时磁盘空间不足，请释放空间后重试');
  const root = await (await navigator.storage.getDirectory()).getDirectoryHandle('turboforge-transient', { create: true });
  const handle = await root.getFileHandle(storageKey, { create: true });
  const stream = await handle.createWritable();
  let written = 0;
  const progress = (n: number) => { written = add(written, n); onProgress(written, outputBytes); };
  try {
    const artifactId = new Uint8Array(16);
    crypto.getRandomValues(artifactId);
    const header = new Uint8Array(32);
    header.set(encoder.encode('NINFER\0\x03'), 0);
    header.set(u64(jsonBytes.length), 8);
    header.set(artifactId, 16);
    await writeChunk(stream, header, progress);
    await writeChunk(stream, jsonBytes, progress);
    const padding = payloadStart - 32 - jsonBytes.length;
    if (padding) await writeChunk(stream, new Uint8Array(padding), progress);
    for (const object of directory.objects) {
      if (object.kind === 'resource') {
        await writeChunk(stream, payloads.get(object.id)!, progress);
        continue;
      }
      const gap = object.offset - (written - payloadStart);
      if (gap < 0) throw new Error('NInfer 对象偏移计算错误');
      if (gap) await writeChunk(stream, new Uint8Array(gap), progress);
      const method = methodByObject.get(object.id)!;
      await writeMethod(stream, file, gguf, method, progress);
    }
    await stream.close();
    const output = await handle.getFile();
    if (output.size !== outputBytes) throw new Error('NInfer 输出长度校验失败');
    onPhase('校验 NInfer v3 容器');
    await verifyNinferFile(output, { objects: directory.objects.length, parameters: methods.reduce((n, m) => n + m.parameters.length, 0), payloadBytes });
    if (shouldCancel()) throw new DOMException('已取消转换', 'AbortError');
    return { output, result: { outputBytes, objects: directory.objects.length, parameters: methods.reduce((n, m) => n + m.parameters.length, 0) } };
  } catch (error) {
    await stream.abort().catch(() => {});
    await root.removeEntry(storageKey).catch(() => {});
    throw error;
  }
}
