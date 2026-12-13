// Build a ModelInspection in the browser from parsed inputs. Port of the
// classification in inspector.py + adapters, restricted to what small uploaded
// metadata can honestly establish. Weight payloads are never read.

import type { Diagnostic, ModelInspection } from '../api/types';
import type { HfConfigFacts } from './config';
import type { GgufInspection } from './gguf';
import { standaloneVerdict } from './gguf';
import type { InputKind } from './recipes';

const info = (code: string, message: string, alternatives: string[] = []): Diagnostic =>
  ({ code, message, severity: 'info', alternatives });
const warn = (code: string, message: string, alternatives: string[] = []): Diagnostic =>
  ({ code, message, severity: 'warning', alternatives });
const err = (code: string, message: string, alternatives: string[] = []): Diagnostic =>
  ({ code, message, severity: 'error', alternatives });

function emptyInspection(path: string): ModelInspection {
  return {
    path, input_kind: 'unknown', architecture: 'unknown', model_type: '', weight_precision: 'unknown',
    tensor_count: 0, tensor_bytes: 0, element_count: 0, shard_count: 1, dtype_counts: {},
    tensor_samples: [], quantization: {}, tokenizer_files: [], speculative_components: { training: 'not_supported' },
    license: null, files: [], diagnostics: [], config: {}, usable: false, source_path: path,
  };
}

export interface HfModelInput {
  fileName: string;
  facts: HfConfigFacts;
  // Optional size facts so the resource estimator is not blind. Both are
  // user-supplied or read from an uploaded safetensors index; never invented.
  totalSizeBytes?: number | null;   // model.safetensors.index.json metadata.total_size
  paramBillions?: number | null;    // user-declared parameter count
  dtypeBytes?: number | null;       // bytes per element for weight_precision (bf16=2)
}

function precisionFromDtype(dtype: string | null): string {
  if (!dtype) return 'bf16';
  const d = dtype.toLowerCase();
  if (d.includes('bf16') || d.includes('bfloat16')) return 'bf16';
  if (d.includes('fp16') || d.includes('float16') || d.includes('half')) return 'fp16';
  if (d.includes('fp32') || d.includes('float32') || d.includes('float')) return 'fp32';
  if (d.includes('fp8')) return 'fp8_e4m3';
  return d;
}

function dtypeBytesFor(precision: string): number | null {
  switch (precision) {
    case 'bf16': case 'fp16': return 2;
    case 'fp32': return 4;
    case 'fp8_e4m3': case 'nvfp4': return 1;
    default: return null;
  }
}

// Derive an element count honestly: prefer index total_size / dtype bytes, else
// paramBillions * 1e9. Returns null when neither is available (never invented).
function deriveElementCount(precision: string, totalSizeBytes: number | null | undefined, paramBillions: number | null | undefined): { count: number; source: string } | null {
  if (typeof totalSizeBytes === 'number' && totalSizeBytes > 0) {
    const bpe = dtypeBytesFor(precision);
    if (bpe) return { count: Math.round(totalSizeBytes / bpe), source: 'index total_size ÷ 每元素字节' };
  }
  if (typeof paramBillions === 'number' && paramBillions > 0) {
    return { count: Math.round(paramBillions * 1e9), source: '用户填写的参数量' };
  }
  return null;
}

export function inspectionFromHfConfig(input: HfModelInput): ModelInspection {
  const { facts } = input;
  const diagnostics: Diagnostic[] = [];
  const nvfp4 = facts.nvfp4Detected;
  const packed = facts.quantMethod === 'awq' || facts.quantMethod === 'gptq';
  const inputKind: InputKind = nvfp4 ? 'nvfp4' : 'safetensors';
  const precision = nvfp4 ? 'nvfp4' : packed ? `${facts.quantMethod}_packed` : precisionFromDtype(facts.torchDtype);

  if (nvfp4) {
    diagnostics.push(warn('nvfp4-information-loss',
      'NVFP4 反量化是近似值；再次量化是第二次有损步骤。',
      ['提供原始 BF16/FP16 检查点以获得最高保真']));
    diagnostics.push(warn('nvfp4-layout-unverified',
      '浏览器无法核实 NVFP4 的 packed 权重与缩放张量布局；本地转换前会用真实文件复核。'));
  }
  if (packed) {
    diagnostics.push(info('packed-native-import',
      `检测到已有 ${facts.quantMethod?.toUpperCase()} packed 权重：走 HF 原生保留导入（hf_packed_import），仅校验布局后归档，不再次量化、不能越狱。`));
  }
  if (facts.architecture === 'unknown') {
    diagnostics.push(err('architecture-unknown',
      'config.json 未声明可识别的 architectures 或 model_type，无法匹配已验证配方。'));
  }

  const derived = deriveElementCount(precision, input.totalSizeBytes, input.paramBillions);
  const elementCount = derived?.count ?? 0;
  if (derived) {
    diagnostics.push(info('element-count-derived',
      `元素数 ${elementCount.toLocaleString()} 由${derived.source}推导，用于产物体积估算，非逐张量精确计数。`));
  } else {
    diagnostics.push(info('element-count-unknown',
      '未提供源模型体积，产物体积估算标记为「未建模」，不臆造数值。',
      ['上传 model.safetensors.index.json 读取 total_size']));
  }
  const tensorBytes = input.totalSizeBytes ?? (elementCount ? elementCount * (dtypeBytesFor(precision) ?? 2) : 0);

  const speculative: Record<string, unknown> = { training: 'not_supported' };
  if (facts.mtpHint) {
    speculative.mtp_hint = 'config.json 声明了 nextn/mtp 层，但没有内嵌权重证据；不当成已检测的 MTP。';
  }

  return {
    path: input.fileName,
    input_kind: inputKind,
    architecture: facts.architecture,
    model_type: facts.modelType,
    weight_precision: precision,
    tensor_count: 0,
    tensor_bytes: tensorBytes,
    element_count: elementCount,
    shard_count: 1,
    dtype_counts: { [precision]: 1 },
    tensor_samples: [],
    quantization: { config_quant_method: facts.quantMethod, nvfp4: nvfp4 },
    tokenizer_files: [],
    speculative_components: speculative,
    license: facts.license,
    files: [],
    diagnostics,
    config: facts.raw,
    usable: facts.architecture !== 'unknown',
    source_path: input.fileName,
  };
}

// Weight-name evidence lives in the GGUF header; precheck.py:336 feeds these
// components (not the HF config's) into the guided choices on import routes.
export function ggufSpeculativeComponents(g: GgufInspection): Record<string, unknown> {
  const speculative: Record<string, unknown> = { training: 'not_supported' };
  if (g.hasMtp) speculative.mtp = { detected: true, compatibility_verified: false };
  if (g.hasDflash2) speculative.dflash2 = { detected: true, compatibility_verified: false };
  if (g.dflashHint && !g.hasDflash2) speculative.dflash_hint = '检测到 DFlash 名称，不能当成 DFlash2 兼容证明';
  return speculative;
}

export interface GgufModelInput {
  fileName: string;
  bytes: number;
  g: GgufInspection;
  // When the GGUF is the standalone --model, we synthesize an HF-equivalent
  // inspection so the recipe registry matches. hfArchitecture is that class name.
  hfArchitecture: string | null;
}

// Inspect an uploaded GGUF. Returns both the raw GGUF-kind inspection (for
// display + secondary-source handling) and, when standalone-eligible, a
// synthesized safetensors-kind inspection the recipe registry can match.
export function inspectionFromGguf(input: GgufModelInput): {
  ggufKind: ModelInspection;
  standaloneModel: ModelInspection | null;
  verdict: ReturnType<typeof standaloneVerdict>;
} {
  const { g, bytes } = input;
  const verdict = standaloneVerdict(g);
  const diagnostics: Diagnostic[] = [
    info('gguf-recognized',
      `GGUF 已识别：architecture=${g.architecture}, quant=${g.quantLabel}` +
      (g.nominalBits ? ` (~${g.nominalBits} bit 标称)` : '') +
      `，${g.tensorCount} 个张量，元素数 ${g.elementCount.toLocaleString()}，文件 ${bytes.toLocaleString()} 字节`),
  ];
  if (g.ternaryPq2) diagnostics.push(info('ternary-pq2', '检测到 PQ2_0（张量类型 142）三值存储；可作为 --source ternary 导入。'));
  if (g.nativeGsqQ2) diagnostics.push(info('native-gsq-q2', '专家张量均为类型 42：原生 GSQ Q2 存储。'));
  if (g.dflashHint && !g.hasDflash2) diagnostics.push(warn('dflash-hint', '检测到 DFlash 名称，不能当成 DFlash2 兼容证明。'));
  if (g.splitCount > 1) diagnostics.push(warn('gguf-split', `检测到 split.count=${g.splitCount} 的分片声明；浏览器仅解析了上传文件的头部，分片张量目录未在本地遍历。`));

  const speculative = ggufSpeculativeComponents(g);

  const quantization: Record<string, unknown> = {
    gguf_file_type: g.fileType,
    native_gsq_q2: g.nativeGsqQ2,
    gguf_quant_label: g.quantLabel,
    ternary_pq2: g.ternaryPq2,
    origin_repositories: g.originRepositories,
    nominal_bits: g.nominalBits,
  };

  const ggufKind: ModelInspection = {
    path: input.fileName,
    input_kind: 'gguf',
    architecture: g.architecture,
    model_type: g.architecture,
    weight_precision: g.quantLabel,
    tensor_count: g.tensorCount,
    tensor_bytes: bytes,
    element_count: g.elementCount,
    shard_count: g.splitCount,
    dtype_counts: { [g.quantLabel]: g.tensorCount },
    tensor_samples: [],
    quantization,
    tokenizer_files: [],
    speculative_components: speculative,
    license: null,
    files: [{ path: input.fileName, bytes }],
    diagnostics,
    config: {},
    usable: true,
    source_path: input.fileName,
  };

  // Standalone route: synthesize an HF-equivalent safetensors inspection from
  // the GGUF geometry so qwen3_5_gguf_standalone / qwen3_5_gguf can match.
  let standaloneModel: ModelInspection | null = null;
  if (verdict.eligible && input.hfArchitecture) {
    const cfg: Record<string, unknown> = {
      architectures: [input.hfArchitecture],
      model_type: 'qwen3_5_text',
      hidden_size: g.hiddenSize,
      max_position_embeddings: g.contextLength ?? 2048,
      num_hidden_layers: g.blockCount,
    };
    standaloneModel = {
      ...emptyInspection(input.fileName),
      path: input.fileName,
      source_path: input.fileName,
      input_kind: 'safetensors',
      architecture: input.hfArchitecture,
      model_type: 'qwen3_5_text',
      weight_precision: g.quantLabel,
      tensor_count: g.tensorCount,
      tensor_bytes: bytes,
      element_count: g.elementCount,
      shard_count: 1,
      dtype_counts: { [g.quantLabel]: g.tensorCount },
      quantization,
      speculative_components: speculative,
      files: [{ path: input.fileName, bytes }],
      diagnostics: [
        info('gguf-standalone', '此 GGUF 满足独立导入条件：将从内嵌元数据生成 config/分词器，作为唯一权重源解码后重编码为 Q8_0（非逐字节无损）。'),
        ...(g.hasMtp ? [info('gguf-standalone-mtp', '检测到 MTP 头：独立导入按 --components text,mtp 随附保留，不训练新头；几何兼容性由本地引擎导入时校验。')] : []),
      ],
      config: cfg,
      usable: true,
    };
  }
  return { ggufKind, standaloneModel, verdict };
}

export { emptyInspection, err, warn, info };
