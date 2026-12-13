// Structure detection + user-declared GPU generation -> engine advisory and
// Basalt eligibility. The output mode is chosen by the user, never auto-routed:
// a browser conversion runs on the visitor's CPU regardless of GPU. Port of the
// desktop precheck's engine advisory (precheck._moe_engine_recommendation).
// Advisory only; it never executes an engine or invents a measurement.

import type { GgufInspection } from './gguf';
import { FLASH_NEXT, DEEPSEEK_V41 } from './recipes';

export type GpuTier = 'rtx50' | 'rtx40' | 'rtx30' | 'rtx20' | 'other';
export type ModelKind = 'dense' | 'moe' | 'unknown';
// browser: this site converts GGUF in-browser CPU and outputs a real .gguf.
// plan:    downloadable TurboForge local-build config producing .ninfer.
// guide:   Basalt weight preparation must follow its official flow.
export type ExecutionMode = 'browser' | 'plan' | 'guide';

export const GPU_TIERS: { value: GpuTier; label: string; computeCap: number | null; description: string }[] = [
  { value: 'rtx50', label: 'NVIDIA RTX 50 系', computeCap: 12.0, description: 'Blackwell · compute capability 12.0 · Basalt 仅支持此代' },
  { value: 'rtx40', label: 'NVIDIA RTX 40 系', computeCap: 8.9, description: 'Ada Lovelace · compute capability 8.9' },
  { value: 'rtx30', label: 'NVIDIA RTX 30 系', computeCap: 8.6, description: 'Ampere · compute capability 8.6' },
  { value: 'rtx20', label: 'NVIDIA RTX 20 系', computeCap: 7.5, description: 'Turing · compute capability 7.5' },
  { value: 'other', label: '其他 / 无 NVIDIA 独显', computeCap: null, description: 'AMD、Intel、Apple Silicon 或无独显；浏览器无法自动检测显卡，请自行确认' },
];

export function gpuTier(value: GpuTier) {
  return GPU_TIERS.find((g) => g.value === value) ?? GPU_TIERS[GPU_TIERS.length - 1];
}

const EXPERT_SUFFIXES = ['.ffn_gate_exps.weight', '.ffn_up_exps.weight', '.ffn_down_exps.weight', '.ffn_gate_up_exps.weight'];
const DENSE_GGUF_ARCHITECTURES = new Set(['llama', 'qwen2', 'qwen3', 'mistral', 'gemma', 'gemma2', 'gemma3', 'phi3', 'phi4']);

// Weight-name evidence first (expert tensors), then the self-reported
// architecture name. Anything else stays unknown and asks the user instead of
// guessing.
export function detectGgufKind(insp: GgufInspection, tensorNames: string[]): ModelKind {
  if (tensorNames.some((n) => EXPERT_SUFFIXES.some((s) => n.endsWith(s)))) return 'moe';
  const arch = insp.architecture.toLowerCase();
  if (arch.includes('moe')) return 'moe';
  if (arch === 'qwen35' || DENSE_GGUF_ARCHITECTURES.has(arch)) return 'dense';
  if (arch === 'gemma4' || arch === 'qwen4exp' || arch === 'flint' || arch === 'deepseek41') return 'moe';
  return 'unknown';
}

export const BASALT_ARCHITECTURES: readonly string[] = [...FLASH_NEXT, ...DEEPSEEK_V41];

export function basaltEligible(hfArchitecture: string | null): boolean {
  return hfArchitecture !== null && BASALT_ARCHITECTURES.includes(hfArchitecture);
}

export const ENGINE_URLS = {
  ninfer: 'https://github.com/1314521gjy/ninfer-fusion-kvmem',
  basalt: 'https://github.com/jesdga95/basalt',
  strata: 'https://github.com/Niko1221/Strata',
};

export interface EngineRoute {
  engine: 'ninfer' | 'basalt' | 'strata';
  engineLabel: string;
  outputFile: '.ninfer' | '.basalt' | '.gguf';
  url: string;
  reason: string;
  requirements: string;
  steps: string;
  notes: string[];
}

const FUSION_STEPS = 'Releases 选 engine-v0.11.0-kvmem；RTX 50 用 ninfer-serve-120a.exe、40 系 -89、30 系 -86，核对 SHA256；把 .ninfer 与引擎放英文路径，按文档设 KV 环境变量后启动。';
const STRATA_STEPS = '已核对的只有 strata launch、--family、--model、--plan；没有核对 --context 或并发旗标。上下文/并发以引擎 --help 为准，不要发明参数。';

export function routeModel(kind: 'dense' | 'moe', hfArchitecture: string | null, gpu: GpuTier): EngineRoute {
  if (kind === 'dense') {
    return {
      engine: 'ninfer', engineLabel: 'NInfer（ninfer-fusion-kvmem）', outputFile: '.ninfer', url: ENGINE_URLS.ninfer,
      reason: 'Dense 稠密模型适合 NInfer：产物为 .ninfer，配合 ninfer-fusion-kvmem 可按显存把 KV 窗口放 GPU、其余放内存，适合长上下文。',
      requirements: 'Windows x64 预编译包按架构分：RTX 50 用 sm_120a、RTX 40 用 sm_89、RTX 30 用 sm_86；其他显卡先看仓库 README。.ninfer 由本地 TurboForge 构建生成，需要 NInfer 源码树与 torch。',
      steps: FUSION_STEPS,
      notes: [
        '浏览器不能执行 CUDA 编译：本站生成可执行的本地构建配置（turboforge run-config），.ninfer 在你的电脑上产出。',
        'GGUF、.ninfer 与 .basalt 不能靠改扩展名互换。',
      ],
    };
  }
  if (gpu === 'rtx50') {
    const architectureConfirmed = basaltEligible(hfArchitecture);
    return {
      engine: 'basalt', engineLabel: 'Basalt', outputFile: '.basalt', url: ENGINE_URLS.basalt,
      reason: architectureConfirmed
        ? 'MoE + RTX 50 系（compute 12.0）且架构在 Basalt 已发布列表（Qwen3.8-Flash-Next / DeepSeek-V4.1-Flash）：符合 Basalt 官方原生 NVFP4 路线，产物为 .basalt v2。'
        : '已按你的结构/显卡声明路由为 MoE + RTX 50 系，推荐 Basalt 官方流程；当前架构未能从输入确认属于 Basalt 已发布列表，请先核对官方兼容模型。',
      requirements: 'NVIDIA RTX 50（sm_120）+ CUDA 13 + 驱动 R580+；Linux x64 或 Win10 1903+ x64。量化必须使用 Basalt 官方原生 NVFP4；.basalt v2 自包含权重、分词器、MTP 与视觉投影，release 包不含 CUDA/Python。',
      steps: 'Basalt 权重必须走其官方支持的准备流程；本站不生成 .basalt。准备好格式与配置后，参考未实测模板：basalt serve --config <json> --max-context <值>（尖括号必须替换）。',
      notes: [
        ...(architectureConfirmed ? [] : ['当前架构未确认为 Basalt 已发布 MoE（已核对列表为 Flash-Next / DeepSeek-V4.1-Flash）；本指导只表示 MoE + RTX 50 路由建议，实际可用性以官方列表为准。']),
        '.basalt 不接受 GGUF；本站浏览器转换输出的 GGUF 不能直接喂给 Basalt。',
        'MTP 与视觉投影必须按 Basalt 官方打包流程保留，不能只转主权重后丢弃。',
        '越狱等权重编辑需在原始高精度 HF 权重上、Basalt 官方转换之前完成。',
      ],
    };
  }
  return {
    engine: 'strata', engineLabel: 'Strata', outputFile: '.gguf', url: ENGINE_URLS.strata,
    reason: 'MoE + 非 RTX 50 显卡：Basalt 只限 RTX 50（sm_120），建议 Strata。Strata 支持 NVIDIA RTX 20/30/40/50、AMD、Intel Arc（Linux）、Apple Silicon。',
    requirements: '12GB 级显存起；内存按档位；GPU→RAM→SSD 三级专家缓存；NVIDIA 需 CUDA 13/驱动 580+（本地文档记载的 0.2.13 版本要求，最新版以官方为准）。',
    steps: STRATA_STEPS,
    notes: [
      'Strata 使用标准量化 GGUF：本站浏览器 CPU 转换可直接产出 Q4_0/Q5_0/Q8_0 的 .gguf。',
      'Strata 仅适用于其明确支持的特定 MoE 模型族；运行前核对官方模型列表与档位。',
    ],
  };
}

export interface RoutingReportMeta {
  modelName: string;
  architecture: string;
  kind: 'dense' | 'moe';
  gpuLabel: string;
  sourceLabel: string;
  generatedAt: string;
}

// Human-readable routing report for the guide mode (Basalt) download. It is a
// plan, not a weight file; nothing here claims a conversion was executed.
export function buildRoutingReport(route: EngineRoute, meta: RoutingReportMeta): string {
  return [
    '# TurboForge 选型与部署报告',
    '',
    `> 生成时间：${meta.generatedAt} · 由 TurboForge 网页版在浏览器内规划`,
    '> 本报告是选型与部署指导，不是模型权重；未上传模型、未执行转换或推理。',
    '',
    '## 模型与硬件',
    `- 模型：${meta.modelName}`,
    `- 架构：${meta.architecture} · 结构：${meta.kind === 'moe' ? 'MoE 混合专家' : 'Dense 稠密'}`,
    `- 来源精度：${meta.sourceLabel}`,
    `- 显卡（用户声明）：${meta.gpuLabel}`,
    '',
    '## 选型结论',
    `- 运行引擎：${route.engineLabel}`,
    `- 目标产物：${route.outputFile}`,
    `- 官方仓库：${route.url}`,
    `- 理由：${route.reason}`,
    '',
    '## 要求与步骤',
    `- 硬件/环境：${route.requirements}`,
    `- 步骤：${route.steps}`,
    ...route.notes.map((n) => `- 注意：${n}`),
    '',
    '## 边界',
    '- GGUF、.ninfer、.basalt 是不同引擎的产物，不能互换或改扩展名。',
    '- 越狱（heretic/abliteration）需要原始 BF16/FP16/FP32 HF 权重，在本地执行；GGUF 块输入不适用。',
    '- 本报告中的命令模板未在本站实测；以引擎官方文档与本机验收为准。',
  ].join('\n');
}