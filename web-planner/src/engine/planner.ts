// Browser-side planner: a faithful port of planner.py + selection.py +
// resources.py + serving.py, restricted to what uploaded metadata can decide.
// It never widens a user choice; an unsupported combination becomes an error
// diagnostic naming verified alternatives. It never invents a measurement.

import type {
  BackendCapability, Diagnostic, ForgeConfig, ForgePlan, ModelInspection,
  PlanStep, ResourceEstimate, ServingProfile, Severity,
} from '../api/types';
import type { GgufInspection } from './gguf';
import {
  RecipeSpec, RECIPES, ALL_RECIPE_NAMES, FMT_GGUF_Q8_0, FLASH_NEXT, QWEN35_DENSE,
  QWEN35_MOE, recipesFor, geometryAdmits, needsGpu, servingContextCeiling, gpuSchemeNote,
  hfRecipesForConfig, hfQuantMethod, hfMaxContext, isHfTarget, packedLayoutIssues,
  AWQ_DISABLED_MODEL_TYPES, AWQ_DISABLED_REASON, GPTQMODEL_VERSION,
} from './recipes';

const MIB = 1024 * 1024;
const GIB = 1024 * 1024 * 1024;

const diag = (code: string, message: string, severity: Severity, alternatives: string[] = []): Diagnostic =>
  ({ code, message, severity, alternatives });

export interface Hardware {
  vramFreeBytes: number | null;
  ramFreeBytes: number | null;
  diskFreeBytes: number | null;
  computeCap: number | null;
  gpuName: string | null;
}

export interface PlanRequest {
  inspection: ModelInspection;
  config: ForgeConfig;
  hardware: Hardware;
  hiddenSize: number | null;
  linearValueHeads: number | null;
  // An uploaded GGUF that acts as --source gguf=/ternary=, used for MTP
  // retention and for the block-import output-size fallback.
  ggufSource?: { inspection: GgufInspection; bytes: number } | null;
}

// The local build needs the NInfer source tree + torch. The browser cannot
// probe the user's machine, so availability reflects plan correctness and
// declared sources; a single info diagnostic states the local requirement.
const UPSTREAM_AVAILABLE = true;

export function availableRecipes(inspection: ModelInspection, hidden: number | null): RecipeSpec[] {
  const ggufFileType = (inspection.quantization?.gguf_file_type as number | undefined) ?? null;
  const config = inspection.config ?? {};
  const method = hfQuantMethod(config);
  // Packed AWQ/GPTQ keeps only the native import route (recipes_for_config).
  if (method === 'awq' || method === 'gptq') {
    return hfRecipesForConfig(config).filter((rec) => geometryAdmits(rec, hidden));
  }
  const ninfer = recipesFor(inspection.input_kind as never, inspection.architecture)
    .filter((rec) => rec.engine === 'ninfer')
    .filter((rec) => geometryAdmits(rec, hidden))
    // precheck.py gates standalone import on a real Q8_0 source.
    .filter((rec) => rec.recipe !== 'qwen3_5_gguf_standalone' || ggufFileType === 7);
  // HF AWQ/GPTQ candidates need real HF metadata, not a GGUF-derived synthesis.
  const hf = ggufFileType === null ? hfRecipesForConfig(config).filter((rec) => geometryAdmits(rec, hidden)) : [];
  return [...ninfer, ...hf];
}

export function toCapability(rec: RecipeSpec, sourcesProvided: string[]): BackendCapability {
  const missing = rec.extraSources.filter((s) => !sourcesProvided.includes(s));
  const reasons: string[] = [];
  if (missing.length) reasons.push('缺少来源：' + missing.join(', '));
  return {
    name: rec.recipe,
    target: rec.label,
    input_kinds: rec.inputKinds,
    architectures: [...rec.architectures],
    nominal_bits: rec.nominalBits,
    typical_bpw: rec.typicalBpw,
    implementation: rec.engine === 'gptqmodel'
      ? `turboforge run-config（HF 原生路线 · GPTQModel ${GPTQMODEL_VERSION}）`
      : `python -m tools.convert --recipe ${rec.recipe}`,
    available: reasons.length === 0,
    unavailable_reason: reasons.join('; ') || null,
    verified_conversion: true,
    notes: rec.notes,
  };
}

function bits(rec: RecipeSpec): number { return rec.typicalBpw ?? 99.0; }

export function autoSelect(
  _inspection: ModelInspection, candidates: RecipeSpec[], sources: Record<string, string>, diagnostics: Diagnostic[],
): RecipeSpec | null {
  // Packed AWQ/GPTQ inputs have exactly one route: native preserved import.
  const quantMethod = hfQuantMethod(_inspection.config ?? {});
  const packedInput = quantMethod === 'awq' || quantMethod === 'gptq' || _inspection.weight_precision.endsWith('_packed');
  if (packedInput && candidates.length && candidates.every((r) => r.engine === 'gptqmodel')) {
    const chosen = candidates[0];
    diagnostics.push(diag('auto-selected-packed-import',
      `已有 ${(quantMethod || _inspection.weight_precision.replace('_packed', '')).toUpperCase()} packed 权重：默认 ${chosen.recipe}，仅校验布局后原生保留，不再次量化。`, 'info'));
    return chosen;
  }
  const provided = Object.keys(sources).filter((k) => (sources[k] ?? '').trim());
  const pool = candidates.filter((r) => r.engine === 'ninfer' && r.extraSources.every((s) => provided.includes(s)));
  if (!pool.length) {
    const hfPool = candidates.filter((r) => r.engine === 'gptqmodel');
    if (hfPool.length) {
      const chosen = hfPool.find((r) => r.recipe === 'hf_gptq_4') ?? hfPool[0];
      diagnostics.push(diag('auto-selected-hf',
        `此架构没有可用的 NInfer 配方，默认 HF 原生路线 ${chosen.recipe}（GPTQModel 引擎）；可手动改选其他 AWQ/GPTQ 位宽。`, 'info'));
      return chosen;
    }
    diagnostics.push(diag('no-runnable-target',
      '此模型的每个已验证目标都需要一个未提供的来源（quantized / ternary / gguf / imatrix）。',
      'error',
      candidates.flatMap((r) => r.extraSources.map((s) => `--source ${s}=<路径>`))));
    return candidates[0] ?? null;
  }
  const ternary = pool.filter((r) => r.extraSources.includes('ternary'));
  const gguf = pool.filter((r) => r.extraSources.includes('gguf'));
  const nvfp4 = pool.filter((r) => r.extraSources.includes('quantized'));
  if (ternary.length) {
    const chosen = ternary[0];
    diagnostics.push(diag('auto-selected-bonsai2',
      `默认策略选择 ${chosen.recipe}（Bonsai 2 三值，~${chosen.typicalBpw} bpw）：已提供三值来源。`, 'info'));
    return chosen;
  }
  if (gguf.length) {
    const chosen = gguf[0];
    diagnostics.push(diag('auto-selected-gguf',
      chosen.recipe === 'qwen3_5_gguf_standalone'
        ? '从 GGUF 解码并重编码为 Q8_0；配置和分词器可从内嵌元数据生成，质量未验证。'
        : `已提供 GGUF 来源，默认为 ${chosen.recipe}：块按 GGUF 自身精度逐字节导入。`, 'info'));
    return chosen;
  }
  if (nvfp4.length) {
    const chosen = nvfp4[0];
    diagnostics.push(diag('auto-selected-nvfp4',
      `已提供 NVFP4 来源，默认为 ${chosen.recipe}：packed 编码逐字节导入；若检查点使用不同生产布局，请显式选择对应 NVFP4 配方。`, 'info'));
    return chosen;
  }
  const bridgePool = pool.every((r) => r.storageFormats.includes(FMT_GGUF_Q8_0));
  const chosen = bridgePool
    ? (pool.find((r) => r.recipe === 'qwen3_5_gguf') ?? pool.reduce((a, b) => (bits(a) <= bits(b) ? a : b)))
    : pool.reduce((a, b) => (bits(a) <= bits(b) ? a : b));
  if (chosen.storageFormats.includes(FMT_GGUF_Q8_0)) {
    diagnostics.push(diag('auto-selected-gguf-bridge',
      `默认为 ${chosen.recipe}：几何通用的 GGUF Q8_0 桥接。原生 groupwise Q4/Q5/Q6/Q8 权重内核在编译期锁定到 27B/35B 几何，因此小型 dense 检查点改走 GGML Q8_0 桥接；检测到 MTP 时自动随附。`, 'info'));
  } else {
    diagnostics.push(diag('auto-selected-lowest-bpw',
      `未提供三值/GGUF/NVFP4 来源；默认为最低 bpw 的已验证 groupwise 目标 ${chosen.recipe}（~${chosen.typicalBpw} bpw）。提供 --source ternary=<已发布 PQ2_0 GGUF> 可让 Bonsai 2（2 bit）成为默认。`, 'info'));
  }
  return chosen;
}

export function selectTarget(
  target: string, inspection: ModelInspection, candidates: RecipeSpec[], sources: Record<string, string>, diagnostics: Diagnostic[],
): RecipeSpec | null {
  if (target === 'auto' || !target) return autoSelect(inspection, candidates, sources, diagnostics);
  const found = candidates.find((r) => r.recipe === target);
  if (found) return found;
  diagnostics.push(diag('target-incompatible',
    `目标 ${target} 未针对 input=${inspection.input_kind} architecture=${inspection.architecture} 验证。此模型已验证：` +
    (candidates.map((r) => r.recipe).join(', ') || '无') +
    `。本构建全部已验证配方：${ALL_RECIPE_NAMES.join(', ')}`,
    'error', candidates.map((r) => r.recipe)));
  return null;
}

// Port of selection.retained_components: compute the --components string.
export function retainedComponents(
  rec: RecipeSpec, inspection: ModelInspection, sources: Record<string, string>, ggufSource?: GgufInspection | null,
): string | null {
  let base = rec.components;
  const provided = (k: string) => Boolean((sources[k] ?? '').trim());
  const sameArch = (a: readonly string[]) => a.length === rec.architectures.length && a.every((v, i) => v === rec.architectures[i]);

  if (sameArch(FLASH_NEXT) && base && !provided('ngram')) {
    base = base.split(',').filter((p) => p !== 'ngram').join(',');
  }
  let hasMtp = Boolean((inspection.speculative_components?.mtp as { detected?: boolean } | undefined)?.detected);
  const importKey = ['gguf', 'ternary'].find((k) => rec.extraSources.includes(k) && provided(k));
  if (importKey && ggufSource) hasMtp = ggufSource.hasMtp;
  else if (importKey && !ggufSource) hasMtp = false; // cannot verify → do not claim
  if ((hasMtp || provided('mtp')) && (sameArch(QWEN35_DENSE) || sameArch(QWEN35_MOE) || sameArch(FLASH_NEXT))) {
    const parts = (base ?? 'text').split(',');
    if (!parts.includes('mtp')) parts.push('mtp');
    base = parts.join(',');
  }
  if (provided('mtp') && rec.recipe === 'gemma4_gguf') base = (base ?? 'text') + ',mtp';
  const hasDflash2 = Boolean((inspection.speculative_components?.dflash2 as { detected?: boolean } | undefined)?.detected);
  if ((provided('dflash2') || hasDflash2) && (sameArch(QWEN35_DENSE) || sameArch(QWEN35_MOE))) {
    base = (base ?? 'text') + ',dflash2';
  }
  if (provided('vision') && ['gemma4_gguf', 'qwen3_8_27b_gguf', 'qwen3_8_flash_next_gguf', 'deepseek_v41_gguf'].includes(rec.recipe)) {
    const parts = (base ?? 'text').split(',');
    if (!parts.includes('vision')) parts.push('vision');
    base = parts.join(',');
  }
  if (provided('dspark') && rec.recipe === 'deepseek_v41_gguf') {
    const parts = (base ?? 'text').split(',');
    if (!parts.includes('dspark')) parts.push('dspark');
    base = parts.join(',');
  }
  return base;
}

// -- resources.py ------------------------------------------------------------
function outputSize(inspection: ModelInspection, rec: RecipeSpec, ggufSourceBytes: number | null): number | null {
  if (rec.typicalBpw === null) {
    if (rec.recipe === 'qwen3_5_gguf') return Math.floor(inspection.element_count * 1.25) + 64 * MIB;
    if (ggufSourceBytes) return ggufSourceBytes + 64 * MIB;
    return null;
  }
  if (!inspection.element_count) return ggufSourceBytes ? ggufSourceBytes + 64 * MIB : null;
  return Math.floor(inspection.element_count * rec.typicalBpw / 8) + 64 * MIB;
}

function servingVram(out: number | null): number | null {
  if (!out) return null;
  return out + Math.max(512 * MIB, Math.floor(out * 0.15));
}

function estimateResources(
  inspection: ModelInspection, rec: RecipeSpec, req: PlanRequest, jailbreak: string, streaming: boolean,
): ResourceEstimate {
  const ggufBytes = req.ggufSource?.bytes ?? null;
  const sourceBytes = Math.max(inspection.tensor_bytes, ggufBytes ?? 0);
  const out = outputSize(inspection, rec, ggufBytes);
  const processingCopy = jailbreak !== 'none';
  let temporary = (processingCopy ? sourceBytes + (out ?? 0) : (out ?? 0)) + 128 * MIB;
  let peakRam: number | null;
  let ramAssumption: string;
  if (streaming) {
    peakRam = Math.min(sourceBytes, 2 * GIB) + 512 * MIB;
    ramAssumption = '所选转换器声明流式/分块处理权重；实际分配器开销仍可能变化。';
  } else {
    peakRam = null;
    ramAssumption = '此后端没有已验证的峰值内存模型；转换器自行管理主机内存，不臆造数值。';
  }
  const calibration = jailbreak === 'abliteration' && !(req.config.jailbreak_params?.direction_file);
  if (calibration) {
    peakRam = inspection.element_count * 4 + 1024 * MIB;
    ramAssumption = '自动标定在 CPU 上以 FP32 加载完整模型；估算含权重与 1 GiB 余量，激活峰值仍可能更高。';
  }
  const peakVram = servingVram(out);
  const hw = req.hardware;
  const assumptions = [
    '产物体积是基于元素数与目标 bpw 的估算，不是承诺的产物大小。',
    '标称位宽、bits-per-weight 与物理文件大小是三个不同的数。',
    ramAssumption,
    '峰值显存是保守的服务估算（常驻权重 + KV/激活开销），非实测或转换期峰值。',
    '没有本地实测前不臆造任何转换期数值。',
  ];
  const diagnostics: Diagnostic[] = [];
  if (peakRam === null) {
    diagnostics.push(diag('ram-profile-unverified',
      '此后端的峰值主机内存未建模；转换器自行管理内存。首次运行时观察 RAM，而不是依赖臆造估算。', 'warning'));
  }
  if (hw.diskFreeBytes !== null && temporary > hw.diskFreeBytes) {
    diagnostics.push(diag('disk-insufficient',
      `估算临时磁盘需求 ${(temporary / MIB).toFixed(0)} MiB，但仅有 ${(hw.diskFreeBytes / MIB).toFixed(0)} MiB 可用。`,
      'error', ['选择剩余空间更大的输出磁盘']));
  }
  if (peakRam !== null && hw.ramFreeBytes !== null && peakRam > hw.ramFreeBytes) {
    diagnostics.push(diag('ram-insufficient',
      `估算峰值内存 ${(peakRam / MIB).toFixed(0)} MiB，但仅有 ${(hw.ramFreeBytes / MIB).toFixed(0)} MiB 可用。`,
      'error', ['使用已验证的流式转换器或更小的模型']));
  }
  if (hw.vramFreeBytes === null) {
    diagnostics.push(diag('gpu-not-probed',
      '浏览器无法探测本机显存，跳过显存充足性判断；本地构建会自行做 GPU 预检。', 'info'));
  } else if (peakVram !== null && peakVram > hw.vramFreeBytes) {
    diagnostics.push(diag('vram-insufficient',
      `估算服务显存 ${(peakVram / MIB).toFixed(0)} MiB，但${hw.gpuName ?? '本机'}仅有 ${(hw.vramFreeBytes / MIB).toFixed(0)} MiB 空闲；产物可能无法完全驻留 GPU，CPU 卸载会降低解码速度。`,
      'warning', ['选择更低 bpw 的目标', '减小 max_context / KV 缓存', '关闭其他 GPU 应用']));
  }
  return {
    input_bytes: sourceBytes,
    estimated_output_bytes: out,
    temporary_disk_bytes: temporary,
    peak_ram_bytes: peakRam,
    peak_vram_bytes: peakVram,
    available_disk_bytes: hw.diskFreeBytes,
    available_ram_bytes: hw.ramFreeBytes,
    available_vram_bytes: hw.vramFreeBytes,
    assumptions,
    diagnostics,
  };
}

// -- serving.py --------------------------------------------------------------
const LAUNCHER_FLAGS = [
  '--kv-dtype rk4v4', '--prefill-cublas', '--prefill-chunk 2048', '--gdn-state-fp16',
  '--embedding-q4', '--device-profile auto', '--wddm-evictable-budget', '--host-cache-mib 0',
];
const NATIVE_ONLY_LAUNCHER_FLAGS = ['--embedding-q4'];
const EMBEDDING_Q4_RECIPES = new Set([
  'qwen3_8_27b', 'qwen3_8_27b_q6', 'qwen3_6_35b_a3b', 'qwen3_6_27b_nvfp4', 'qwen3_6_35b_a3b_nvfp4',
]);
const DEFAULT_PORT = 8000;

function specChoice(mtp: boolean, dflash2: boolean): [string, number] | null {
  if (dflash2) return ['dflash2', 7];
  if (mtp) return ['mtp', 3];
  return null;
}

export function servingSummary(
  rec: RecipeSpec | null, hidden: number | null, linearValueHeads: number | null,
  runtime: Record<string, unknown>, mtp: boolean, dflash2: boolean,
): ServingProfile {
  const ceiling = rec ? servingContextCeiling(rec, hidden, linearValueHeads) : null;
  const kvDtype = ceiling !== null ? 'bf16' : 'rk4v4';
  const choice = specChoice(mtp, dflash2);
  const requested = Number(runtime.max_context ?? 32768);
  const maxContext = ceiling !== null ? Math.min(requested, ceiling) : requested;
  let flags = [...LAUNCHER_FLAGS];
  if (!rec || !EMBEDDING_Q4_RECIPES.has(rec.recipe)) flags = flags.filter((f) => !NATIVE_ONLY_LAUNCHER_FLAGS.includes(f));
  flags = flags.map((f) => (f.startsWith('--kv-dtype') ? `--kv-dtype ${kvDtype}` : f));
  if (choice) flags.push(`--spec ${choice[0]}`, `--draft-tokens ${choice[1]}`);
  return {
    kv_dtype: kvDtype,
    spec: choice ? choice[0] : null,
    draft_tokens: choice ? choice[1] : null,
    max_context: maxContext,
    context_ceiling: ceiling,
    max_concurrency: Number(runtime.max_concurrency ?? 1),
    port: Number(runtime.port ?? DEFAULT_PORT),
    embedding_q4: rec !== null && EMBEDDING_Q4_RECIPES.has(rec.recipe),
    launcher_flags: flags,
  };
}

// -- secondary-source + jailbreak diagnostics -------------------------------
function secondarySourceDiagnostics(inspection: ModelInspection): Diagnostic[] {
  if (inspection.input_kind === 'gguf') {
    return [diag('gguf-secondary-source',
      '配置已把此 GGUF 放在 --source gguf=（块按源精度逐字节导入），--model 占位为原始 HF 目录（只需其 config/分词器）；独立导入配方（qwen3_5_gguf_standalone）则以 GGUF 为唯一权重源解码后重编码。要改变精度请转换原始 BF16/FP16 检查点，或用浏览器直出 GGUF。',
      'info', ['--input <原始 HF 目录> --source gguf=<此文件>', '用原始 BF16/FP16 检查点选择其他量化'])];
  }
  if (inspection.input_kind === 'nvfp4') {
    return [diag('nvfp4-secondary-source',
      'NVFP4 检查点通过 --source quantized= 逐字节导入；原始 BF16/FP16 目录仍需作为 --model，因为配方从中读取 BF16 嵌入等非 packed 张量。NVFP4 输出为 4.25 bit，不能在此路线再量化为其他位宽。',
      'error', ['--input <原始 BF16 目录> --source quantized=<此检查点>', '用原始 BF16/FP16 检查点选择其他量化'])];
  }
  return [];
}

const JAILBREAK_LABEL: Record<string, string> = { none: 'none', heretic: 'heretic', abliteration: 'abliteration' };

function planJailbreak(
  config: ForgeConfig, inspection: ModelInspection, steps: PlanStep[], diagnostics: Diagnostic[],
): string {
  const name = config.jailbreak || 'none';
  if (name !== 'none') {
    // Honesty gates are warnings, not blocks: the plan still produces and
    // downloads; whether the edit reaches the weights is a local-run fact.
    if (!['bf16', 'fp16', 'fp32'].includes(inspection.weight_precision)) {
      diagnostics.push(diag('jailbreak-precision',
        `${name} 的权重编辑作用于高精度权重；当前来源精度为 ${inspection.weight_precision}。本地执行需先解码到高精度再编辑、再重编码（二次有损），或改用原始 BF16/FP16/FP32 检查点；质量以本地验收为准。`, 'warning',
        ['提供原始 BF16/FP16/FP32 检查点', '接受解码→编辑→重编码的二次损失']));
    }
    if (inspection.input_kind === 'nvfp4') {
      diagnostics.push(diag(`${name}-needs-high-precision`,
        `在反量化的 NVFP4 权重上运行 ${name} 会把二次量化误差烘进拒绝方向；建议改用原始 BF16/FP16 检查点。`, 'warning',
        ['提供原始 BF16/FP16 检查点', 'NVFP4 输入使用 jailbreak=none']));
    }
    if (name === 'abliteration' && !config.jailbreak_params?.direction_file) {
      diagnostics.push(diag('abliteration-calibration',
        '未提供拒绝方向文件；本地自动标定需要 transformers 收集有害/无害激活。可在 jailbreak_params.direction_file 提供预计算的 .npy/.pt 向量（长度=hidden_size）。', 'warning',
        ['jailbreak_params.direction_file=<向量>', 'pip install transformers']));
    }
  }
  steps.push({
    name: 'jailbreak',
    implementation: JAILBREAK_LABEL[name] ?? name,
    status: name === 'none' ? 'skipped' : 'planned',
    details: {
      processor: name,
      requires_high_precision: name !== 'none',
      output_precision: name === 'none' ? 'unchanged' : 'unchanged dtype',
      implementation: name === 'none' ? 'identity'
        : name === 'heretic' ? 'external p-e-w/heretic in a dedicated console'
        : 'refusal-direction orthogonalization (torch, shard-streamed)',
      params: config.jailbreak_params ?? {},
      note: '越狱在本地运行；此网页只规划，不修改任何权重。',
    },
  });
  return name;
}

// -- HF native AWQ/GPTQ plan (port of hf_quantization.plan) ------------------
// File-system checks (tokenizer presence, fresh output dir, processor configs)
// cannot run in a browser; they are listed as local-run checks, never faked.
function buildHfPlan(
  req: PlanRequest, candidates: RecipeSpec[], capabilities: BackendCapability[],
): { plan: ForgePlan; capabilities: BackendCapability[]; recipes: RecipeSpec[] } {
  const { inspection } = req;
  const resolvedTarget = isHfTarget(req.config.target) ? req.config.target : 'hf_packed_import';
  const config: ForgeConfig = { ...req.config, target: resolvedTarget };
  const diagnostics: Diagnostic[] = [...inspection.diagnostics];
  const steps: PlanStep[] = [];
  const q = config.quantization ?? {};
  const packed = ['awq', 'gptq'].includes(hfQuantMethod(inspection.config ?? {}));

  diagnostics.push(diag('local-build-required',
    '此网页只规划 HF 原生 AWQ/GPTQ 路线；下载配置后在本地运行 turboforge run-config，会自动准备独立 GPTQModel 环境（不改动已有 NInfer 环境）。', 'info'));

  // validate_options (browser-verifiable subset)
  if (config.device !== 'cuda') {
    diagnostics.push(diag('hf-configuration', 'AWQ/GPTQ 原生路线需要 CUDA；自动模式会准备 GPU 环境。', 'error'));
  }
  const samples = q.samples ?? 128;
  const seqLen = q.sequence_length ?? 512;
  const groupSize = q.group_size ?? 128;
  const backend = q.backend ?? 'auto';
  if (!Number.isInteger(samples) || (samples as number) < 1 || (samples as number) > 4096) {
    diagnostics.push(diag('hf-configuration', 'samples 必须为 1–4096 的整数。', 'error'));
  }
  if (!Number.isInteger(seqLen) || (seqLen as number) < 32 || (seqLen as number) > 4096) {
    diagnostics.push(diag('hf-configuration', 'sequence_length 必须为 32–4096 的整数。', 'error'));
  }
  if (![32, 64, 128].includes(groupSize as number)) {
    diagnostics.push(diag('hf-configuration', 'AWQ/GPTQ 分组仅支持 32、64、128。', 'error'));
  }
  if (!['torch', 'auto'].includes(backend as string)) {
    diagnostics.push(diag('hf-configuration', 'AWQ/GPTQ 推理后端仅支持 torch 或 auto。', 'error'));
  }
  if (config.jailbreak === 'heretic') {
    diagnostics.push(diag('heretic-hf-unsupported',
      'HF 自动量化建议使用 none 或 Abliteration；Heretic 的交互保存不适用于此路线，本地执行时该步骤可能被跳过。', 'warning'));
  }
  if (!config.run_validation) {
    diagnostics.push(diag('hf-configuration', 'HF 原生路线必须验证 GPU 可加载与生成，不能跳过验证。', 'error'));
  }
  if ((config.runtime?.max_concurrency ?? 1) !== 1) {
    diagnostics.push(diag('hf-configuration', 'HF AWQ/GPTQ 本地服务目前支持单请求并发，请设为 1。', 'error'));
  }

  // packed layout validation (check_packed)
  if (packed) {
    for (const issue of packedLayoutIssues(inspection.config ?? {})) {
      diagnostics.push(diag('hf-packed-layout', issue, 'error'));
    }
  }

  // MTP/DFlash2 must be explicitly off; no silent downgrade.
  const specDetected = ['mtp', 'dflash2'].some((name) =>
    Boolean((inspection.speculative_components?.[name] as { detected?: boolean } | undefined)?.detected));
  if (specDetected && (config.runtime?.speculative ?? 'auto') !== 'none') {
    diagnostics.push(diag('hf-configuration',
      '此模型自带 MTP/DFlash2，但 HF 引擎尚未执行这些组件。要保留加速请选择 NInfer 路线；HF 路线请明确关闭推测解码（头仍随归档保留），不能自动降级。', 'warning'));
  }

  if (resolvedTarget === 'hf_awq_4' && AWQ_DISABLED_MODEL_TYPES.includes(inspection.config?.model_type as string)) {
    diagnostics.push(diag('awq-disabled', AWQ_DISABLED_REASON, 'error',
      candidates.filter((r) => r.recipe !== 'hf_awq_4').map((r) => r.recipe)));
  }
  const selected = candidates.find((r) => r.recipe === resolvedTarget) ?? null;
  if (!selected) {
    diagnostics.push(diag('target-incompatible',
      '所选 AWQ/GPTQ 路线与此模型架构、精度或 packed 布局不兼容。', 'error', candidates.map((r) => r.recipe)));
  }
  if (resolvedTarget !== 'hf_packed_import' && !['bf16', 'fp16', 'fp32'].includes(inspection.weight_precision)) {
    diagnostics.push(diag('hf-configuration',
      `AWQ/GPTQ 校准需要原始 BF16/FP16/FP32 权重；当前输入精度为 ${inspection.weight_precision}，本地执行需先反量化或改用原始检查点，质量以本地验收为准。`, 'warning'));
  }
  if (resolvedTarget === 'hf_packed_import' && config.jailbreak !== 'none') {
    diagnostics.push(diag('hf-configuration', '已有 AWQ/GPTQ packed 权重不能直接越狱；要越狱请用原始高精度权重量化。此计划仍会产出，越狱步骤是否生效以本地执行为准。', 'warning'));
  }
  const ceiling = hfMaxContext(inspection.config ?? {});
  if ((seqLen as number) > ceiling) {
    diagnostics.push(diag('hf-configuration', `校准样本长度超过模型声明的上下文上限（${ceiling}）。`, 'error'));
  }

  diagnostics.push(diag('hf-local-checks',
    '浏览器只读取了元数据；完整模型目录、分词器文件、输出为原目录之外的新空目录等检查将在本地运行时执行。'
    + (inspection.architecture === 'Qwen3_5ForConditionalGeneration'
      ? 'Qwen3.5 多模态还需要 preprocessor_config.json / video_preprocessor_config.json，自动模式可用原始仓库链接补齐。' : ''),
    'warning'));
  diagnostics.push(diag('hf-native-runtime',
    '此路线输出 HF 原生检查点，使用独立 GPTQModel 引擎；不会执行 NInfer 的 MTP/DFlash2。新路线尚未做本机大模型实测。', 'warning'));

  const processor = planJailbreak(config, inspection, steps, diagnostics);

  steps.push({
    name: 'quantize+compile', implementation: resolvedTarget,
    status: selected ? 'planned' : 'blocked',
    details: {
      engine: 'gptqmodel', label: selected?.label ?? resolvedTarget,
      nominal_bits: selected?.nominalBits ?? null, typical_bpw: selected?.typicalBpw ?? null,
      storage_formats: selected?.storageFormats ?? [], components: 'text', device: 'cuda',
      options: { samples, sequence_length: seqLen, group_size: groupSize, backend },
      calibration: '未提供校准文本时自动下载 WikiText-2；校准语料不能与质量评测语料相同。',
      notes: selected?.notes ?? [],
    },
  });
  steps.push({
    name: 'speculative', implementation: 'none', status: 'skipped',
    details: { reason: 'HF 路线未封装推测解码' },
  });
  steps.push({
    name: 'validate', implementation: 'HF GPU 加载与生成', status: 'planned',
    details: { checks: ['GPU 可加载产物', '冒烟生成正常'], note: '在这些检查真正运行前，任何结果都不会被标记为已实测。' },
  });

  const serving: ServingProfile = {
    kv_dtype: '由 HF 模型 dtype 决定', spec: null, draft_tokens: 0,
    max_context: Math.min(Number(config.runtime?.max_context ?? 2048), ceiling),
    context_ceiling: ceiling, max_concurrency: 1,
    port: Number(config.runtime?.port ?? DEFAULT_PORT),
    embedding_q4: false, launcher_flags: [],
  };

  let resources: ResourceEstimate | null = null;
  if (selected) {
    resources = estimateResources(inspection, selected, req, config.jailbreak, false);
    diagnostics.push(...resources.diagnostics);
  }
  diagnostics.push(diag('hf-environment',
    `本地运行会准备独立环境：GPTQModel ${GPTQMODEL_VERSION} + CUDA 13 PyTorch（NVIDIA 驱动 580+），与 NInfer 原有 CUDA 12 路线互不影响。`, 'info'));

  const plan: ForgePlan = {
    config, inspection, steps, diagnostics, resources,
    backend: resolvedTarget, processor: processor !== 'none' ? processor : null,
    serving, executable: Boolean(selected),
  };
  return { plan, capabilities, recipes: candidates };
}

// -- main plan assembly ------------------------------------------------------
export function buildPlan(req: PlanRequest): { plan: ForgePlan; capabilities: BackendCapability[]; recipes: RecipeSpec[] } {
  const { inspection, config } = req;
  const diagnostics: Diagnostic[] = [];
  const steps: PlanStep[] = [];
  const sources = Object.fromEntries(
    Object.entries(config.sources ?? {}).filter(([, v]) => typeof v === 'string' && v.trim()),
  );
  const providedSources = Object.keys(sources);

  diagnostics.push(diag('local-build-required',
    '此网页在浏览器内完成识别、配方匹配与规划，不上传模型、不修改权重、不执行 CUDA 转换。下载的配置需在本地用 TurboForge CLI（turboforge run-config）配合 NInfer 源码树与 torch 运行。',
    'info'));

  const candidates = availableRecipes(inspection, req.hiddenSize);
  const capabilities = candidates.map((rec) => toCapability(rec, providedSources));

  // HF native route dispatch (planner.py: is_hf(target) -> hf_quantization.plan;
  // packed AWQ/GPTQ with auto target resolves to the native import route).
  const qm = hfQuantMethod(inspection.config ?? {});
  const packed = qm === 'awq' || qm === 'gptq';
  const autoTarget = !config.target || config.target === 'auto';
  const hasRunnableNinfer = candidates.some((rec) => rec.engine === 'ninfer'
    && rec.extraSources.every((source) => providedSources.includes(source)));
  const autoHf = autoTarget && !hasRunnableNinfer
    ? candidates.find((rec) => rec.recipe === 'hf_gptq_4') ?? candidates.find((rec) => rec.engine === 'gptqmodel')
    : null;
  if (isHfTarget(config.target) || (packed && autoTarget) || autoHf) {
    return buildHfPlan({ ...req, config: { ...config, target: autoHf?.recipe ?? config.target } }, candidates, capabilities);
  }
  if (packed || inspection.weight_precision.endsWith('_packed')) {
    const plan: ForgePlan = {
      config, inspection, steps: [],
      diagnostics: [...inspection.diagnostics, diag('packed-needs-hf',
        '已有 AWQ/GPTQ 请选择 HF 原生保留路线（hf_packed_import），不能直接交给 NInfer。', 'error',
        ['hf_packed_import'])],
      resources: null, backend: null, processor: null, serving: null, executable: false,
    };
    return { plan, capabilities, recipes: candidates };
  }

  // preflight: inspection diagnostics + secondary-source refusals
  diagnostics.push(...inspection.diagnostics);
  diagnostics.push(...secondarySourceDiagnostics(inspection));

  const processor = planJailbreak(config, inspection, steps, diagnostics);

  // target selection
  let recipe: RecipeSpec | null = null;
  if (!candidates.length) {
    diagnostics.push(diag('no-verified-recipe',
      `没有针对 input=${inspection.input_kind} architecture=${inspection.architecture} 的已验证配方。锁定版转换器（revision ${'6eb311f'}）仅接受 Qwen3.5 dense/MoE、Qwen3.8-Flash-Next、Gemma 4、Flint 与 DeepSeek-V4.1。NInfer 能「服务」的模型不一定是本转换器能「生产」的。`,
      'error', ['使用受支持架构的检查点', '以已验证配方能读取的格式发布权重']));
  } else {
    recipe = selectTarget(config.target, inspection, candidates, sources, diagnostics);
  }

  let serving: ServingProfile | null = null;
  let resources: ResourceEstimate | null = null;
  let specStep: PlanStep;

  if (recipe) {
    const retained = new Set((retainedComponents(recipe, inspection, sources, req.ggufSource?.inspection) ?? 'text').split(','));
    for (const name of ['mtp', 'dflash2']) {
      const detected = Boolean((inspection.speculative_components?.[name] as { detected?: boolean } | undefined)?.detected) || Boolean(sources[name]);
      if (detected && !retained.has(name)) {
        diagnostics.push(diag('speculative-would-be-dropped',
          `当前路线不保留输入自带的 ${name.toUpperCase()}，产物将不含该组件；需要保留请改选能封装它的路线（如 GGUF 桥接/独立导入）。不会静默丢弃：此处明确告知。`, 'warning'));
      }
    }
    const missing = recipe.extraSources.filter((s) => !providedSources.includes(s));
    if (missing.length) {
      diagnostics.push(diag('recipe-source-missing',
        `${recipe.recipe} 需要 --source ${missing.join(', ')}；配方不会合成这些权重。下载配置已用占位路径标出，运行前替换为本机真实文件。`, 'warning',
        missing.map((m) => `--source ${m}=<路径>`)));
    }
    const imported = recipe.extraSources.filter((s) => ['quantized', 'gguf', 'ternary'].includes(s));
    if (imported.length && config.jailbreak !== 'none') {
      diagnostics.push(diag('jailbreak-not-applied-to-imported-weights',
        recipe.customFunction === 'standalone_qwen35'
          ? `${recipe.recipe} 解码 GGUF 后重编码：越狱编辑必须在解码后的高精度权重上、重编码之前完成，产物才真正越狱；二次有损叠加，质量以本地验收为准。`
          : `${recipe.recipe} 从 --source ${imported.join(', ')} 逐字节导入权重；越狱处理器对 HF 基座的编辑不会到达导入张量。要越狱生效请改选独立导入（解码后编辑）或先对原始 HF 权重越狱。计划照常产出与下载，越狱是否生效以本地验收为准。`,
        'warning', ['使用 jailbreak=none 并导入已处理的发布检查点', '改选独立导入或对原始 BF16/FP16 检查点越狱']));
    }
    steps.push({
      name: 'quantize+compile',
      implementation: recipe.recipe,
      status: 'planned',
      details: {
        label: recipe.label,
        nominal_bits: recipe.nominalBits,
        typical_bpw: recipe.typicalBpw,
        storage_formats: recipe.storageFormats,
        extra_sources: recipe.extraSources,
        components: retainedComponents(recipe, inspection, sources, req.ggufSource?.inspection),
        device: config.device,
        needs_gpu: needsGpu(recipe),
        gpu_note: gpuSchemeNote(recipe, req.hardware.computeCap),
        notes: recipe.notes,
      },
    });

    // speculative step
    const comps = (retainedComponents(recipe, inspection, sources, req.ggufSource?.inspection) ?? 'text').split(',');
    let hasMtp = comps.includes('mtp');
    let hasDflash2 = comps.includes('dflash2');
    const requestedSpec = String(config.runtime?.speculative ?? 'auto');
    if (requestedSpec === 'mtp') hasDflash2 = false;
    if (requestedSpec === 'dflash2') hasMtp = false;
    if (requestedSpec === 'none') {
      specStep = { name: 'speculative', implementation: '已保留组件，服务时关闭推测解码以节省显存', status: 'skipped', details: { mtp: false, dflash2: false } };
    } else if (hasMtp || hasDflash2) {
      specStep = { name: 'speculative', implementation: 'import detected components', status: 'planned', details: {
        mtp: hasMtp, dflash2: hasDflash2, training: 'never; only existing components are imported',
        note: 'TurboForge 只检测已有组件；几何兼容性由上游转换器在导入时检查，不在此独立复核。' } };
    } else {
      specStep = { name: 'speculative', implementation: 'none detected', status: 'skipped', details: {
        note: '检查点旁未发现 MTP 或 DFlash2 权重，此阶段跳过而非训练。' } };
    }

    if (requestedSpec === 'mtp' && !hasMtp) diagnostics.push(diag('speculative-component-missing', '模型没有兼容的 MTP 组件，请选择自动或关闭；程序不会自行训练或替换。', 'warning', ['使用自动选择', '关闭推测解码']));
    if (requestedSpec === 'dflash2' && !hasDflash2) diagnostics.push(diag('speculative-component-missing', '模型没有兼容的 DFlash2 组件，请选择自动或关闭；程序不会自行训练或替换。', 'warning', ['使用自动选择', '关闭推测解码']));

    serving = servingSummary(recipe, req.hiddenSize, req.linearValueHeads, config.runtime ?? {}, hasMtp, hasDflash2);
    const streaming = !UPSTREAM_AVAILABLE || !needsGpu(recipe);
    resources = estimateResources(inspection, recipe, req, config.jailbreak, streaming);
    diagnostics.push(...resources.diagnostics);

    if (needsGpu(recipe) && config.device === 'cpu') {
      diagnostics.push(diag('device-unverified-cpu',
        `${recipe.recipe} 在所选 --device 上量化；存在 CPU 路径，但本机没有实测计时，预计远慢于 CUDA。`, 'warning', ['--device cuda']));
    }
    const ceiling = servingContextCeiling(recipe, req.hiddenSize, req.linearValueHeads);
    if (ceiling !== null) {
      const requestedCtx = Number(config.runtime?.max_context ?? 32768);
      if (requestedCtx > ceiling) {
        diagnostics.push(diag('context-capped-gdn-geometry',
          `此 GDN 桥接几何的服务上下文上限为 ${ceiling}（请求 ${requestedCtx}）。本地引擎的分块因果注意力 split-capacity 画像仅移植到 1024 可见 key；超过则引擎拒绝启动。上限内原生 MTP 推测解码仍然生效。`,
          'warning', [`max_context=${ceiling}`]));
      }
    }
  } else {
    specStep = { name: 'speculative', implementation: 'none detected', status: 'skipped', details: { note: '未选择配方。' } };
  }

  steps.push(specStep);
  steps.push({
    name: 'validate', implementation: 'ninfer load + bench', status: config.run_validation ? 'planned' : 'skipped',
    details: {
      checks: ['产物可被 NInfer reader 读取', 'ninfer.exe 在 GPU 上冒烟生成', 'ninfer_bench 解码与预填充吞吐'],
      note: '在这些工具真正运行前，任何结果都不会被标记为已实测。',
    },
  });

  const plan: ForgePlan = {
    config,
    inspection,
    steps,
    diagnostics,
    resources,
    backend: recipe ? recipe.recipe : null,
    processor: processor !== 'none' ? processor : null,
    serving,
    // A plan always produces downloadable artifacts once a recipe matches;
    // risk diagnostics are warnings for the local run, not download gates.
    executable: Boolean(recipe),
  };
  return { plan, capabilities, recipes: candidates };
}

export { RECIPES, ALL_RECIPE_NAMES };
