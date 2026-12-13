// Client-side mirror of precheck.py choices() for the static planner.
// Produces the PrecheckResult the original guided UI consumes (targets,
// speculation, optional/detected components, advisory engine hints). GPU cannot
// be detected in a browser, so gpu=null and the advisory uses its honest
// "not detected" branch (Strata covers every platform; Basalt needs RTX 50).

import type { ModelInspection, PrecheckResult, PrecheckTarget, MoeEngineRecommendation } from '../api/types';
import { availableRecipes } from './planner';
import { RecipeSpec, gpuSchemeNote, gpuSchemeOrder, servingContextCeiling, QWEN35_DENSE, QWEN35_MOE, FLASH_NEXT, GEMMA4, FLINT, DEEPSEEK_V41 } from './recipes';

const SOURCE_FIELDS: Record<string, { label: string; kind: 'file' | 'directory' }> = {
  quantized: { label: 'NVFP4 量化检查点', kind: 'directory' },
  gguf: { label: 'GGUF 权重', kind: 'file' },
  ternary: { label: 'PQ2_0 三值 GGUF', kind: 'file' },
  imatrix: { label: '重要性矩阵（imatrix）', kind: 'file' },
  engram: { label: 'Engram 表 GGUF', kind: 'file' },
};

const STRATA_URL = 'https://github.com/Niko1221/Strata';
const BASALT_URL = 'https://github.com/jesdga95/basalt';
const FUSION_URL = 'https://github.com/1314521gjy/ninfer-fusion-kvmem';
const MOE_ADVISORY = '选型建议，不集成引擎；TurboForge 产出 .ninfer 供配套 NInfer 引擎，Strata 用 GGUF、Basalt 用 .basalt，需各自来源/转换，不能直接互喂。';

function textConfig(config: Record<string, unknown>): Record<string, unknown> {
  const t = config.text_config;
  return t && typeof t === 'object' && !Array.isArray(t) ? (t as Record<string, unknown>) : config;
}
function archNames(config: Record<string, unknown>): string[] {
  const v = config.architectures;
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}
function archKind(config: Record<string, unknown>): 'moe' | 'dense' | 'unknown' {
  const names = archNames(config);
  const MOE = new Set<string>([...QWEN35_MOE, ...FLASH_NEXT, ...GEMMA4, ...FLINT, ...DEEPSEEK_V41]);
  const DENSE = new Set<string>([...QWEN35_DENSE]);
  if (names.some((a) => MOE.has(a))) return 'moe';
  if (names.some((a) => DENSE.has(a))) return 'dense';
  const text = textConfig(config);
  if (['num_experts', 'num_local_experts', 'moe_intermediate_size'].some((k) => typeof text[k] === 'number' && (text[k] as number) > 0)) return 'moe';
  return 'unknown';
}

const STRATA_STEPS = '已核对的只有 strata launch、--family、--model、--plan；没有核对 --context 或并发旗标。上下文/并发以引擎 --help 为准，不要发明参数。';
const FUSION_STEPS = 'Releases 选 engine-v0.11.0-kvmem；RTX 50 用 ninfer-serve-120a.exe、40 系 -89、30 系 -86，核对 SHA256；把 .ninfer 与引擎放英文路径，按文档设 KV 环境变量后启动。';

function denseRuntime(): MoeEngineRecommendation {
  return {
    engine: 'fusion-kvmem', label: 'ninfer-fusion-kvmem',
    reason: '未检测到 NVIDIA 显卡（浏览器无法查询本机 GPU）。Dense 模型建议用 ninfer-fusion-kvmem 单独运行本页产出的 .ninfer：按显存把 KV 窗口放 GPU、其余放内存，适合长上下文。',
    requirements: 'Windows x64 预编译包按架构分：RTX 50 用 sm_120a、RTX 40 用 sm_89、RTX 30 用 sm_86；其他显卡先看仓库 README。实验分支，首次以引擎日志为准。',
    format: '.ninfer（与本页产物相同，不需要另下 GGUF/.basalt）',
    models: '仓库说明覆盖的 Dense NInfer 几何，含 Qwen3.5 / Bonsai 27B 三值',
    alternative: '配套 NInfer 引擎即可运行本页产物，不依赖这个仓库',
    url: FUSION_URL, steps: FUSION_STEPS,
    advisory: '选型建议，不集成。fusion-kvmem 单独下载运行；无 LICENSE 的 ninfer-kvmem-actkv 不推荐。',
  };
}

function moeRuntime(config: Record<string, unknown>): MoeEngineRecommendation {
  const names = archNames(config);
  const inBasalt = names.some((a) => (FLASH_NEXT as readonly string[]).includes(a) || (DEEPSEEK_V41 as readonly string[]).includes(a));
  const inStrata = inBasalt || names.some((a) => (QWEN35_MOE as readonly string[]).includes(a));
  // gpu is null in the browser → not RTX 50 → Strata branch.
  let reason = '未检测到 NVIDIA 显卡（浏览器无法查询本机 GPU；可能为 AMD/Intel/Apple 或无独显）；Strata 支持 NVIDIA RTX 20/30/40/50、AMD、Intel Arc（Linux）、Apple Silicon，Basalt 只限 RTX 50';
  if (!inStrata) reason += '；该架构不在两引擎已发布模型列表，运行前以官方仓库为准';
  return {
    engine: 'strata', label: 'Strata', reason,
    requirements: '12GB 级显存起；内存按档位；GPU→RAM→SSD 三级专家缓存；NVIDIA 需 CUDA 13/驱动 580+',
    format: 'GGUF（标准量化，ISTA-DASLab / Unsloth 等）',
    models: 'Qwen3.8-Flash-Next、Qwen3.6-35B-A3B、DeepSeek-V4.1-Flash',
    alternative: inBasalt ? 'Basalt 已发布的 MoE 只有 Flash-Next 与 DeepSeek-V4.1-Flash（RTX 50）；自行确认兼容后再换' : 'Basalt 只限 NVIDIA RTX 50（sm_120）；换用 RTX 50 系才可选',
    url: STRATA_URL, steps: STRATA_STEPS, advisory: MOE_ADVISORY,
    ...(inBasalt ? { compat_check: `Basalt（${BASALT_URL}）在 RTX 50 上通常更快，且本模型在其已发布 MoE 列表内；本页无法检测你的显卡，请自行核对。` } : {}),
  };
}

export interface PrecheckInput {
  inspection: ModelInspection;
  declaredSources: Record<string, string>;
  hidden: number | null;
  linearValueHeads: number | null;
  // precheck.py:336 — on GGUF/ternary import routes the detected components
  // come from the secondary source's header, not from the HF config.
  secondarySpeculative?: Record<string, unknown> | null;
}

export function clientPrecheck(input: PrecheckInput): PrecheckResult {
  const { inspection, declaredSources, hidden, linearValueHeads } = input;
  const config = inspection.config ?? {};
  const provided = Object.keys(declaredSources).filter((k) => (declaredSources[k] ?? '').trim());
  const candidates: RecipeSpec[] = availableRecipes(inspection, hidden);

  const targets: PrecheckTarget[] = candidates
    .map((r) => ({
      engine: r.engine, value: r.recipe, label: r.label, bits: r.nominalBits, bpw: r.typicalBpw,
      formats: [...r.storageFormats], available: true, required_sources: [...r.extraSources],
      missing_sources: r.extraSources.filter((s) => !provided.includes(s)),
      gpu_note: gpuSchemeNote(r, null),
    }))
    .sort((a, b) => {
      const ra = candidates.find((r) => r.recipe === a.value)!;
      const rb = candidates.find((r) => r.recipe === b.value)!;
      const oa = gpuSchemeOrder(ra, null), ob = gpuSchemeOrder(rb, null);
      return oa[0] - ob[0] || oa[1] - ob[1];
    });

  const spec = input.secondarySpeculative ?? inspection.speculative_components ?? {};
  const detected = (['mtp', 'dflash2'] as const).filter((n) => Boolean((spec[n] as { detected?: boolean } | undefined)?.detected));
  const names = archNames(config);
  const optional: Record<string, { label: string; kind: 'file' | 'directory' | 'model' }> = {};
  if (names.some((a) => ([...QWEN35_DENSE, ...QWEN35_MOE, ...FLASH_NEXT, ...GEMMA4] as string[]).includes(a))) optional.mtp = { label: '外部 MTP 组件', kind: 'model' };
  if (names.some((a) => ([...QWEN35_DENSE, ...QWEN35_MOE] as string[]).includes(a))) optional.dflash2 = { label: '外部 DFlash2 检查点', kind: 'directory' };
  if (names.some((a) => (FLASH_NEXT as readonly string[]).includes(a))) optional.ngram = { label: 'n-gram 表', kind: 'file' };

  const kind = archKind(config);
  const recommendation = kind === 'dense' ? denseRuntime() : kind === 'moe' ? moeRuntime(config) : null;
  const explicit = inspection.input_kind === 'nvfp4' && candidates.length > 1;

  const ceilingRecipe = candidates.find((r) => r.recipe === 'qwen3_5_gguf_standalone');
  const recommended = ceilingRecipe ? servingContextCeiling(ceilingRecipe, hidden, linearValueHeads) : null;

  const ready = inspection.usable && candidates.length > 0;
  let message = '模型已识别，请选择处理方案。';
  if (!inspection.usable) message = '模型元数据不足以匹配已验证配方，请检查上传的文件。';
  else if (!candidates.length) message = '此模型尺寸/架构没有已验证的转换配方；请更换受支持的模型或补充来源。';
  else if (inspection.input_kind === 'gguf') message = 'GGUF 是次级来源：请补充原始 HF 目录作为 --model，或用满足独立导入条件的 Qwen3.5 Q8_0 单文件。';

  return {
    ready, message, targets,
    provided_sources: provided,
    source_fields: SOURCE_FIELDS,
    optional_sources: optional,
    detected_components: detected as string[],
    speculation: ['auto', 'none', ...detected],
    architecture_kind: kind,
    gpu: null,
    scheme_order: 'bits-per-weight',
    runtime_engine: recommendation,
    moe_engine: kind === 'moe' ? recommendation : null,
    requires_explicit_target: explicit,
    can_edit_weights: ['bf16', 'fp16', 'fp32'].includes(inspection.weight_precision),
    input_candidates: [],
    unsupported: [{ name: '运行格式与位宽', reason: 'AWQ/GPTQ 使用独立 HF 引擎，本静态规划器只覆盖 NInfer 已验证配方；任意位宽、厂商重排格式仍不支持。' }],
    quality_note: '质量门禁仅覆盖同语料 PPL；不等同于所有任务能力保证。',
    ...(recommended ? { recommended_max_context: recommended } : {}),
  };
}
