// Port of src/turboforge/backends/registry.py + architecture.py.
// Every recipe was read from the pinned upstream tree; a recipe absent here is
// reported as unsupported rather than attempted. Nothing is invented.

export type InputKind = 'safetensors' | 'gguf' | 'nvfp4' | 'unknown';

export const QWEN35_DENSE = ['Qwen3_5ForCausalLM', 'Qwen3_5ForConditionalGeneration'] as const;
export const QWEN35_MOE = ['Qwen3_5MoeForCausalLM', 'Qwen3_5MoeForConditionalGeneration'] as const;
export const FLASH_NEXT = ['Qwen4ExpForConditionalGeneration', 'Qwen4ExpForCausalLM'] as const;
export const GEMMA4 = ['Gemma4ForConditionalGeneration', 'Gemma4ForCausalLM'] as const;
export const FLINT = ['FlintForCausalLM'] as const;
export const DEEPSEEK_V41 = ['DeepseekV41ForCausalLM'] as const;

export const MOE_ARCHITECTURES = new Set<string>([...QWEN35_MOE, ...FLASH_NEXT, ...GEMMA4, ...FLINT, ...DEEPSEEK_V41]);
export const DENSE_ARCHITECTURES = new Set<string>([...QWEN35_DENSE]);

export const PINNED_UPSTREAM_REVISION = '6eb311fd3d4c6b6a69f321de0becc4664553d76f';

const FMT_Q4 = 'q4_g64_fp16';
const FMT_Q5 = 'q5_g64_fp16';
const FMT_Q6 = 'q6_g64_fp16';
const FMT_Q8 = 'q8_g32_fp16';
export const FMT_GGUF_Q8_0 = 'gguf_q8_0';
const FMT_FP8 = 'fp8_e4m3fn_row_bf16';
const FMT_NVFP4 = 'nvfp4';
const FMT_T2 = 't2_g128_fp16';

const GGUF_IS_SECONDARY =
  'GGUF is a secondary source, not a standalone input: the Hugging Face safetensors ' +
  'directory remains --model for config/tokenizer and the GGUF is passed as --source gguf=';
const NVFP4_IS_SECONDARY =
  'NVFP4 weights arrive as --source quantized=<checkpoint>; the BF16 safetensors directory ' +
  'is still --model. The converter imports the packed codes verbatim (import_encoded), so no ' +
  're-quantization happens on this route';

export interface RecipeSpec {
  recipe: string;
  label: string;
  inputKinds: InputKind[];
  architectures: readonly string[];
  storageFormats: string[];
  nominalBits: number | null;
  typicalBpw: number | null;
  extraSources: string[];
  components: string | null;
  needsCuda: boolean;
  notes: string[];
  hiddenSizes: number[] | null;
  customFunction: string | null;
  engine: 'ninfer' | 'gptqmodel';
}

type RecipeRequired = Pick<RecipeSpec,
  'recipe' | 'label' | 'inputKinds' | 'architectures' | 'storageFormats' | 'nominalBits' | 'typicalBpw'>;
type RecipeInput = RecipeRequired & Partial<Omit<RecipeSpec, keyof RecipeRequired>>;

function r(spec: RecipeInput): RecipeSpec {
  return {
    extraSources: [], components: null, needsCuda: false, notes: [],
    hiddenSizes: null, customFunction: null, engine: 'ninfer',
    ...spec,
  } as RecipeSpec;
}

export function needsGpu(rec: RecipeSpec): boolean {
  return rec.needsCuda || (!rec.customFunction && rec.extraSources.length === 0
    && !rec.storageFormats.some((format) => format.startsWith('gguf_')));
}

// -- HF native AWQ/GPTQ route (port of backends/hf_quantization.py) ----------
export const HF_ARCHITECTURES = [
  'LlamaForCausalLM', 'MistralForCausalLM', 'Qwen2ForCausalLM', 'Qwen3ForCausalLM',
  'Qwen3_5ForCausalLM', 'Qwen3_5ForConditionalGeneration',
] as const;

export const AWQ_DISABLED_MODEL_TYPES = ['qwen3_5', 'qwen3_5_text'];
export const AWQ_DISABLED_REASON =
  'Qwen3.5 AWQ 新量化未通过本机质量验收，已停用；已有 AWQ 仅校验后原生导入。请改选 GPTQ 或 NInfer 已验证配方';
export const GPTQMODEL_VERSION = '7.10.0';

export function isHfTarget(target: string): boolean {
  return target.startsWith('hf_');
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function hfTextConfig(config: Record<string, unknown>): Record<string, unknown> {
  return asRecord(config.text_config) ?? config;
}

export function hfQuantMethod(config: Record<string, unknown>): string {
  const q = asRecord(config.quantization_config);
  const m = q?.quant_method;
  return typeof m === 'string' ? m.toLowerCase() : '';
}

export function hfMaxContext(config: Record<string, unknown>, fallback = 2048): number {
  const v = hfTextConfig(config).max_position_embeddings;
  return typeof v === 'number' && Number.isInteger(v) && v > 0 ? v : fallback;
}

export function hfSupported(config: Record<string, unknown>): boolean {
  const archs = config.architectures;
  const hidden = hfTextConfig(config).hidden_size;
  return Array.isArray(archs) && archs.some((a) => (HF_ARCHITECTURES as readonly string[]).includes(a as string))
    && typeof hidden === 'number' && Number.isInteger(hidden) && hidden > 0 && hidden % 32 === 0;
}

// Port of check_packed: layout facts a browser can verify from config.json.
export function packedLayoutIssues(config: Record<string, unknown>): string[] {
  const q = asRecord(config.quantization_config);
  if (!q) return ['缺少 quantization_config，无法确认 packed 布局'];
  const method = hfQuantMethod(config);
  const bits = q.bits;
  const group = q.group_size;
  const issues: string[] = [];
  if (method === 'awq') {
    if (bits !== 4 || q.quant_method !== 'awq') issues.push('仅支持 AWQ 4-bit GEMM packed 布局');
    if (q.gemm !== true && q.version !== 'gemm') issues.push('AWQ 导入仅接受 GEMM，不接受 GEMV/Marlin 专用布局');
  } else if (method === 'gptq') {
    if (![2, 3, 4, 8].includes(bits as number)) issues.push('GPTQ 仅支持 2/3/4/8 bit');
    if (q.quant_method !== 'gptq') issues.push('quant_method 必须为 gptq');
    if (!['gptq', 'gptq_v2'].includes(String(q.format ?? q.checkpoint_format ?? ''))) issues.push('GPTQ 仅接受 gptq/gptq_v2 checkpoint 格式');
    if (q.dynamic !== undefined && q.dynamic !== null && q.dynamic !== false) issues.push('不接受逐层混合位宽 dynamic 配置');
    if (q.act_order === true || q.desc_act === true) issues.push('不支持 activation-order/desc_act 量化');
    if (q.adapter !== undefined && q.adapter !== null) issues.push('不接受附带 adapter 的量化检查点');
  } else {
    issues.push('原生 HF 导入仅支持 AWQ/GPTQ');
  }
  if (![-1, 32, 64, 128].includes(group as number)) issues.push('packed group_size 仅支持 -1/32/64/128');
  return issues;
}

// Port of recipes_for_config: packed -> import only; other quantization_config
// -> no HF route; otherwise AWQ (unless disabled) + GPTQ variants.
export function hfRecipesForConfig(config: Record<string, unknown>): RecipeSpec[] {
  if (!hfSupported(config)) return [];
  const method = hfQuantMethod(config);
  if (method === 'awq' || method === 'gptq') {
    return RECIPES.filter((r) => r.recipe === 'hf_packed_import');
  }
  if (config.quantization_config) return [];
  const modelType = config.model_type;
  return RECIPES.filter((r) => r.engine === 'gptqmodel' && r.recipe !== 'hf_packed_import'
    && !(r.recipe === 'hf_awq_4' && AWQ_DISABLED_MODEL_TYPES.includes(modelType as string)));
}

export const RECIPES: RecipeSpec[] = [
  r({ recipe: 'qwen3_5_gguf_standalone', label: 'GGUF 独立导入 · Q8_0（解码后重编码）',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_GGUF_Q8_0, 'bf16', 'fp32'], nominalBits: 8.0, typicalBpw: null,
      extraSources: ['gguf'], components: 'text', hiddenSizes: [1024],
      customFunction: 'standalone_qwen35',
      notes: ['从 GGUF 内嵌元数据生成资源，不需要原始 HF 检查点；Q8 权重经过解码和重编码，非逐字节无损导入。'] }),
  r({ recipe: 'qwen3_5_gguf_q4_0', label: 'GGML Q4_0 · Q8 嵌入与输出头',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: ['gguf_q4_0', FMT_GGUF_Q8_0, 'bf16', 'fp32'], nominalBits: 4.0, typicalBpw: null,
      components: 'text', customFunction: 'q4_0', hiddenSizes: [1024],
      notes: ['真实 GGML Q4_0 块量化；嵌入和输出头保留 Q8，并非 AWQ。'] }),
  r({ recipe: 'qwen3_5_gguf_q5_0', label: 'GGML Q5_0 · Q8 嵌入与输出头',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: ['gguf_q5_0', FMT_GGUF_Q8_0, 'bf16', 'fp32'], nominalBits: 5.0, typicalBpw: null,
      components: 'text', customFunction: 'q5_0', hiddenSizes: [1024],
      notes: ['真实 GGML Q5_0 块量化；嵌入和输出头保留 Q8，并非 AWQ。'] }),
  r({ recipe: 'qwen3_5_gguf_mxfp4', label: 'GGML MXFP4 · Q8 嵌入与输出头',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: ['gguf_mxfp4', FMT_GGUF_Q8_0, 'bf16', 'fp32'], nominalBits: 4.0, typicalBpw: null,
      components: 'text', customFunction: 'mxfp4', hiddenSizes: [1024],
      notes: ['真实 MXFP4 块浮点；不是 NVFP4 或 AWQ。'] }),
  // Route 1: original BF16/FP16 safetensors, dense Qwen3.5
  r({ recipe: 'qwen3_8_27b', label: 'Qwen3.8-27B groupwise Q4/Q5',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: 4.0, typicalBpw: 4.9, needsCuda: true,
      notes: ['Official dense recipe: Q8 vocab, Q6 head, Q4 attention, Q5 the rest',
              'grouped_absmax runs on the selected --device'] }),
  r({ recipe: 'qwen3_8_27b_q6', label: 'Qwen3.8-27B groupwise, Q6 gate/up',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: 4.5, typicalBpw: 5.3, needsCuda: true,
      notes: ['Same shape as qwen3_8_27b with Q6 gate/up: slower and larger, better quality'] }),
  r({ recipe: 'qwen3_6_27b', label: 'Qwen3.6-27B groupwise',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: 4.0, typicalBpw: 4.9, needsCuda: true,
      notes: ['Q6 vocab and head; requires the Qwen3.6-27B geometry'] }),
  r({ recipe: 'qwen3_8_27b_imatrix', label: 'Qwen3.8-27B imatrix-guided Q4',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: 4.0, typicalBpw: 4.7,
      extraSources: ['imatrix'], needsCuda: true,
      notes: ['grouped_search with signed scales, weighted by an imatrix file built with tools.convert.imatrix; sized for one 24 GB card'] }),
  r({ recipe: 'qwen3_5_gguf', label: 'Qwen3.5 small-model GGUF Q8_0 bridge (MTP-capable)',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_GGUF_Q8_0, 'bf16', 'fp32'], nominalBits: 8.0, typicalBpw: null, components: 'text',
      notes: ['Geometry-generic route for small Qwen3.5 dense checkpoints (e.g. 0.8B, hidden 1024): every projection is stored as GGML Q8_0 and runs on the GGUF bridge, because the native groupwise Q4/Q5/Q6/Q8 weight kernels are compile-time locked to the 27B/35B row counts. GDN a/b control stays BF16',
              'MTP is imported when the checkpoint carries it (--components text,mtp); measured decode gain for the 0.8B is modest (~1.09x). Speculation helps large models far more (27B ~3.4x)',
              'Quantization is CPU torch/numpy (--device cpu); no CUDA toolkit needed to convert'] }),
  // Route 1: MoE
  r({ recipe: 'qwen3_6_35b_a3b', label: 'Qwen3.6-35B-A3B MoE groupwise',
      inputKinds: ['safetensors'], architectures: QWEN35_MOE,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: 4.0, typicalBpw: 5.3, needsCuda: true,
      notes: ['Q8 vocab and non-expert matrices; per-layer Q4/Q5/Q6 routed experts'] }),
  r({ recipe: 'qwen3_8_flash_next', label: 'Qwen3.8-Flash-Next groupwise',
      inputKinds: ['safetensors'], architectures: FLASH_NEXT,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: 4.0, typicalBpw: 5.4,
      extraSources: ['ngram'], components: 'text,ngram', needsCuda: true,
      notes: ['Accepts BF16 or block-FP8 HF checkpoints; the n-gram table comes from --source ngram= and is written as FP8'] }),
  // Route 2: NVFP4 import
  r({ recipe: 'qwen3_8_27b_nvfp4', label: 'Qwen3.8-27B NVFP4 import (compressed-tensors)',
      inputKinds: ['safetensors', 'nvfp4'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_NVFP4, FMT_FP8, FMT_Q8], nominalBits: 4.25, typicalBpw: 4.5, extraSources: ['quantized'],
      notes: [NVFP4_IS_SECONDARY, 'NVFP4 MLPs for layers <56, per-row FP8 elsewhere, FP8 embedding'] }),
  r({ recipe: 'qwen3_8_27b_nvfp4_nvidia', label: 'Qwen3.8-27B NVFP4 import (ModelOpt AutoQuant)',
      inputKinds: ['safetensors', 'nvfp4'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_NVFP4, FMT_FP8, FMT_Q8], nominalBits: 4.25, typicalBpw: 4.5, extraSources: ['quantized'],
      notes: [NVFP4_IS_SECONDARY, 'nvidia/Qwen3.8-27B-NVFP4 layout: every text MLP is NVFP4, attention and GDN are per-row FP8; the NVFP4 output head is dequantised and re-quantised to FP8'] }),
  r({ recipe: 'qwen3_8_27b_nvfp4_orcarouter', label: 'Qwen3.8-27B NVFP4 import (GPTQ compressed-tensors)',
      inputKinds: ['safetensors', 'nvfp4'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_NVFP4, FMT_FP8], nominalBits: 4.25, typicalBpw: 4.5, extraSources: ['quantized'],
      notes: [NVFP4_IS_SECONDARY, 'orcarouter layout; MLPs of layers 0..55 are NVFP4 packed, the last eight layers and all attention/GDN are per-row FP8, embedding and head stay BF16 and are re-quantised'] }),
  r({ recipe: 'qwen3_6_27b_nvfp4', label: 'Qwen3.6-27B NVFP4 import',
      inputKinds: ['safetensors', 'nvfp4'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_NVFP4, FMT_Q8], nominalBits: 4.25, typicalBpw: 4.5, extraSources: ['quantized'],
      notes: [NVFP4_IS_SECONDARY, 'Sensitive early-layer attention projections keep their direct representation'] }),
  r({ recipe: 'qwen3_6_35b_a3b_nvfp4', label: 'Qwen3.6-35B-A3B MoE NVFP4 import',
      inputKinds: ['safetensors', 'nvfp4'], architectures: QWEN35_MOE,
      storageFormats: [FMT_NVFP4, FMT_Q8, FMT_Q6], nominalBits: 4.25, typicalBpw: 4.5, extraSources: ['quantized'],
      notes: [NVFP4_IS_SECONDARY, 'Routed and shared experts are imported as NVFP4; everything else keeps the groupwise representation'] }),
  // Bonsai 2 Ternary
  r({ recipe: 'bonsai2_27b_ternary', label: 'Bonsai 2 Ternary 27B (PQ2_0 import)',
      inputKinds: ['safetensors'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_T2, FMT_Q4, FMT_Q8], nominalBits: 2.0, typicalBpw: 2.4, extraSources: ['ternary'],
      notes: ['Fastest verified 27B target at 2.125 bits: requires --source ternary=Ternary-Bonsai-2-27B-PQ2_0.gguf and the exact Qwen3.8-27B Dense geometry (hidden 5120, 64 layers). TurboForge imports published ternary weights; it never trains them.'] }),
  // GGUF block import
  r({ recipe: 'qwen3_8_27b_gguf', label: 'Qwen3.8-27B GGUF block import',
      inputKinds: ['safetensors', 'gguf'], architectures: QWEN35_DENSE,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: null, typicalBpw: null, extraSources: ['gguf'],
      notes: [GGUF_IS_SECONDARY, 'Weight formats come from the GGUF blocks themselves, so precision is decided by the source file; an -mtp GGUF is needed for the MTP component. Requires the Qwen3.8-27B Dense geometry'] }),
  r({ recipe: 'qwen3_8_flash_next_gguf', label: 'Qwen3.8-Flash-Next GGUF import',
      inputKinds: ['safetensors', 'gguf'], architectures: FLASH_NEXT,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: null, typicalBpw: null,
      extraSources: ['gguf', 'ngram'], components: 'text,ngram', notes: [GGUF_IS_SECONDARY] }),
  r({ recipe: 'qwen3_8_flash_next_gsq_q2', label: 'Flash-Next 原生 Q2（仅 Q2_0 专家来源）',
      inputKinds: ['safetensors', 'gguf'], architectures: FLASH_NEXT,
      storageFormats: ['q2_native'], nominalBits: 2.0, typicalBpw: null,
      extraSources: ['gguf', 'ngram'], components: 'text,ngram',
      notes: [GGUF_IS_SECONDARY, 'Native Q2 codec route; lowest verified bpw for Flash-Next'] }),
  r({ recipe: 'gemma4_gguf', label: 'Gemma 4 GGUF import',
      inputKinds: ['safetensors', 'gguf'], architectures: GEMMA4,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: null, typicalBpw: null, extraSources: ['gguf'],
      notes: [GGUF_IS_SECONDARY, '--components text,mtp adds the assistant from --source mtp=, text,vision the tower from --source vision=MMPROJ.gguf'] }),
  r({ recipe: 'flint_gguf', label: 'Flint GGUF import',
      inputKinds: ['safetensors', 'gguf'], architectures: FLINT,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: null, typicalBpw: null, extraSources: ['gguf'],
      notes: [GGUF_IS_SECONDARY, 'Flint text component only'] }),
  r({ recipe: 'deepseek_v41_gguf', label: 'DeepSeek-V4.1 GGUF + Engram import',
      inputKinds: ['safetensors', 'gguf'], architectures: DEEPSEEK_V41,
      storageFormats: [FMT_Q8, FMT_Q6, FMT_Q5, FMT_Q4], nominalBits: null, typicalBpw: null,
      extraSources: ['gguf', 'engram'], components: 'text,engram',
      notes: [GGUF_IS_SECONDARY, 'Text from --source gguf=SHARD1.gguf and the Engram table from --source engram=ENGRAM.gguf; optional dspark and vision sources'] }),
  // HF native AWQ/GPTQ (GPTQModel engine, port of hf_quantization.HF_RECIPES)
  r({ recipe: 'hf_awq_4', label: 'HF 原生 AWQ 4-bit GEMM',
      inputKinds: ['safetensors'], architectures: HF_ARCHITECTURES,
      storageFormats: ['awq'], nominalBits: 4.0, typicalBpw: 4.25,
      components: 'text', needsCuda: true, engine: 'gptqmodel',
      notes: ['保留 Hugging Face safetensors 格式，使用独立 GPTQModel 引擎；不执行 NInfer MTP/DFlash2。',
              'Qwen3.5 的 AWQ 新量化已停用（未通过本机质量验收）；已有 AWQ 走 hf_packed_import。'] }),
  r({ recipe: 'hf_gptq_2', label: 'HF 原生 GPTQ 2-bit v2',
      inputKinds: ['safetensors'], architectures: HF_ARCHITECTURES,
      storageFormats: ['gptq_v2'], nominalBits: 2.0, typicalBpw: 2.25,
      components: 'text', needsCuda: true, engine: 'gptqmodel',
      notes: ['2-bit 质量损失明显；建议用本地质量评测确认后再使用。'] }),
  r({ recipe: 'hf_gptq_3', label: 'HF 原生 GPTQ 3-bit',
      inputKinds: ['safetensors'], architectures: HF_ARCHITECTURES,
      storageFormats: ['gptq'], nominalBits: 3.0, typicalBpw: 3.25,
      components: 'text', needsCuda: true, engine: 'gptqmodel' }),
  r({ recipe: 'hf_gptq_4', label: 'HF 原生 GPTQ 4-bit',
      inputKinds: ['safetensors'], architectures: HF_ARCHITECTURES,
      storageFormats: ['gptq'], nominalBits: 4.0, typicalBpw: 4.25,
      components: 'text', needsCuda: true, engine: 'gptqmodel',
      notes: ['常用折中方案；与 AWQ 4-bit 体积相近，质量请用本地评测比较。'] }),
  r({ recipe: 'hf_gptq_8', label: 'HF 原生 GPTQ 8-bit',
      inputKinds: ['safetensors'], architectures: HF_ARCHITECTURES,
      storageFormats: ['gptq'], nominalBits: 8.0, typicalBpw: 8.25,
      components: 'text', needsCuda: true, engine: 'gptqmodel',
      notes: ['接近原始精度，体积约为 BF16 的一半。'] }),
  r({ recipe: 'hf_packed_import', label: '已有 AWQ/GPTQ 原生保留导入',
      inputKinds: ['safetensors'], architectures: HF_ARCHITECTURES,
      storageFormats: ['awq', 'gptq', 'gptq_v2'], nominalBits: null, typicalBpw: null,
      components: 'text', needsCuda: true, engine: 'gptqmodel',
      notes: ['仅校验布局后保留原 packed 权重，不再次量化、不反量化；不能越狱。'] }),
];

export const ALL_RECIPE_NAMES = RECIPES.map((x) => x.recipe);

export function recipesFor(inputKind: InputKind, architecture: string): RecipeSpec[] {
  return RECIPES.filter(
    (rec) => rec.inputKinds.includes(inputKind) && rec.architectures.includes(architecture),
  );
}

const NATIVE_DENSE_HIDDEN = 5120;
const NATIVE_MOE_HIDDEN = 2048;

export function geometryAdmits(rec: RecipeSpec, hiddenSize: number | null): boolean {
  if (rec.engine === 'gptqmodel') return hiddenSize === null || hiddenSize % 32 === 0;
  if (hiddenSize === null) return true;
  if (rec.hiddenSizes !== null) return rec.hiddenSizes.includes(hiddenSize);
  if (rec.storageFormats.includes(FMT_GGUF_Q8_0)) return true;
  if (sameArch(rec.architectures, QWEN35_DENSE)) return hiddenSize === NATIVE_DENSE_HIDDEN;
  if (sameArch(rec.architectures, QWEN35_MOE)) return hiddenSize === NATIVE_MOE_HIDDEN;
  return true;
}

function sameArch(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

export const GDN_BRIDGE_CONTEXT_CEILING = 1024;

// Max serving context the engine supports for this geometry, or null (no cap).
export function servingContextCeiling(rec: RecipeSpec, hidden: number | null, linearValueHeads: number | null): number | null {
  if (!rec.storageFormats.includes(FMT_GGUF_Q8_0)) return null;
  if (hidden === 1024 && linearValueHeads === 16) return GDN_BRIDGE_CONTEXT_CEILING;
  return null;
}

// -- GPU-native format presentation (display only, never a measured speedup) --
const FP_FAMILY_NATIVE_CAP: Record<string, number> = { nvfp4: 10.0, mxfp4: 10.0, fp8: 8.9 };
const FP_FAMILY_LABEL: Record<string, string> = { nvfp4: 'FP4', mxfp4: 'MXFP4', fp8: 'FP8' };

export function schemeFamily(rec: RecipeSpec): string {
  const f = rec.storageFormats;
  if (f.includes(FMT_NVFP4)) return 'nvfp4';
  if (f.includes('gguf_mxfp4')) return 'mxfp4';
  if (f.includes(FMT_FP8)) return 'fp8';
  if (rec.extraSources.includes('ternary') || f.includes(FMT_T2)) return 'ternary';
  if (f.includes(FMT_GGUF_Q8_0) || rec.extraSources.includes('gguf')) return 'gguf';
  return 'groupwise';
}

export function gpuSchemeNote(rec: RecipeSpec, computeCap: number | null): string | null {
  if (computeCap === null) return null;
  const required = FP_FAMILY_NATIVE_CAP[schemeFamily(rec)];
  if (required === undefined) return null;
  const label = FP_FAMILY_LABEL[schemeFamily(rec)];
  return computeCap >= required ? `本卡原生 ${label} 加速` : `本卡无原生 ${label}，需反量化，未必提速`;
}

export function gpuSchemeOrder(rec: RecipeSpec, computeCap: number | null): [number, number] {
  const bpw = rec.typicalBpw ?? 99.0;
  const required = FP_FAMILY_NATIVE_CAP[schemeFamily(rec)];
  const native = computeCap !== null && required !== undefined && computeCap >= required ? 0 : 1;
  return [native, bpw];
}

// The recipe registry is the single source of truth for the whole tool.
export const RECIPE_COUNT = RECIPES.length;
