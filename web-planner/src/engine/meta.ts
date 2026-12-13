// Client-side mirror of src/turboforge/api/meta.py build_meta().
// The static site has no backend, so the Meta object the original UI consumes
// (ConfigPanel, AppHeader) is assembled here from the same recipe registry and
// jailbreak capability declarations. Environment probes that require a local
// machine (torch/transformers/GPU/upstream) are represented honestly: the real
// build runs locally from the downloaded config, not in the browser.

import type { Meta, Recipe, JailbreakMeta, ProcessorCapability, ParamSchema } from '../api/types';
import { RECIPES, PINNED_UPSTREAM_REVISION, needsGpu } from './recipes';

function toRecipe(r: typeof RECIPES[number]): Recipe {
  return {
    engine: r.engine,
    recipe: r.recipe,
    label: r.label,
    input_kinds: [...r.inputKinds],
    architectures: [...r.architectures],
    storage_formats: [...r.storageFormats],
    nominal_bits: r.nominalBits,
    typical_bpw: r.typicalBpw,
    extra_sources: [...r.extraSources],
    components: r.components,
    needs_cuda: r.needsCuda,
    needs_gpu: needsGpu(r),
    notes: [...r.notes],
  };
}

function cap(partial: Partial<ProcessorCapability> & { name: string }): ProcessorCapability {
  return {
    supported_architectures: ['*'], input_precisions: ['*'], supports_nvfp4: false,
    requires_high_precision: false, requires_calibration: false, supports_chunking: true,
    min_ram_bytes: null, min_vram_bytes: null, output_precision: 'unchanged',
    can_quantize_afterwards: true, implementation: 'identity', available: true,
    unavailable_reason: null, ...partial,
  } as ProcessorCapability;
}

const param = (p: Partial<ParamSchema> & { key: string; label: string; type: ParamSchema['type'] }): ParamSchema => ({
  required: false, required_when_env_missing: null, help: '', placeholder: '',
  default: null, advanced: false, ...p,
});

const JAILBREAK: JailbreakMeta[] = [
  {
    name: 'none', label: '不越狱', description: '保持原始权重，直接量化转换',
    capability: cap({ name: 'none', supports_nvfp4: true, output_precision: 'unchanged', implementation: 'identity' }),
    params: [],
  },
  {
    name: 'heretic', label: 'Heretic 一键越狱',
    description: '本地调用 heretic（pip install -U heretic-llm）；独立窗口运行，保存权重后自动继续量化。仅高精度 safetensors 输入。',
    capability: cap({
      name: 'heretic', input_precisions: ['bf16', 'fp16', 'fp32'], requires_high_precision: true,
      requires_calibration: true, supports_chunking: false, output_precision: 'unchanged dtype',
      implementation: 'external p-e-w/heretic in a dedicated console',
    }),
    params: [],
  },
  {
    name: 'abliteration', label: 'Abliteration 一键越狱',
    description: '拒绝方向正交化（torch，逐分片）；仅高精度权重，可用预计算方向或校准提示词。',
    capability: cap({
      name: 'abliteration', input_precisions: ['bf16', 'fp16', 'fp32'], requires_high_precision: true,
      requires_calibration: true, output_precision: 'unchanged dtype',
      implementation: 'refusal-direction orthogonalization (torch, shard-streamed)',
    }),
    params: [
      param({ key: 'direction_file', label: '拒绝方向向量', type: 'path', required_when_env_missing: 'transformers',
        help: '预计算拒绝方向（.npy / .pt，长度等于 hidden_size，可由 heretic 导出）。未安装 transformers 时必填；已安装时可留空由校准采集。',
        placeholder: 'D:/vectors/refusal_direction.npy' }),
      param({ key: 'layer', label: '校准层索引', type: 'int', advanced: true, help: '采集激活的隐藏层索引；留空取 num_hidden_layers // 2。', placeholder: '例如 32' }),
      param({ key: 'harmful_prompts', label: '有害校准提示词', type: 'string_list', advanced: true, help: '每行一条；留空使用内置默认集。' }),
      param({ key: 'harmless_prompts', label: '无害校准提示词', type: 'string_list', advanced: true, help: '每行一条；留空使用内置默认集。' }),
      param({ key: 'output_suffixes', label: '输出投影后缀', type: 'string_list', advanced: true, help: '要正交化的输出张量后缀；留空用默认集。' }),
      param({ key: 'embedding_suffixes', label: '嵌入张量后缀', type: 'string_list', advanced: true, help: '要处理的嵌入张量后缀；留空用默认集。' }),
    ],
  },
];

// Built once; the registry is static.
export const CLIENT_META: Meta = {
  pinned_revision: PINNED_UPSTREAM_REVISION,
  engine: { root: '（本地构建时选择）', available: false },
  choices: {
    jailbreak: JAILBREAK,
    device: [
      { value: 'cuda', label: 'CUDA（GPU）', description: '在 GPU 上执行分组量化；最快，需 CUDA 版 torch' },
      { value: 'cpu', label: 'CPU', description: 'tools.convert 支持 --device cpu，但本机无实测计时，预计远慢于 CUDA' },
    ],
    input_kind: [
      { value: 'safetensors', label: 'HF safetensors 目录' },
      { value: 'nvfp4', label: 'NVFP4 量化检查点' },
      { value: 'gguf', label: 'GGUF 块文件' },
      { value: 'ninfer', label: 'NInfer 产物' },
      { value: 'unknown', label: '未知 / 无法识别' },
    ],
  },
  recipes: RECIPES.map(toRecipe),
  hf_recipes: [],
  // Environment reflects a static planner: the actual conversion runs locally
  // from the downloaded config, so these are "prepared at local build time".
  env: { torch: false, transformers: false, numpy: false, safetensors: false, flask: false, torch_cuda: false },
  upstream: {
    root: null, found: false, revision: PINNED_UPSTREAM_REVISION, revision_matches_pin: true,
    torch_available: false, numpy_available: false, diagnostics: [],
  },
  gpu: null,
  defaults: {
    target: 'auto', jailbreak: 'none', device: 'cuda',
    upstream_dir: '', ninfer_dir: '',
    allow_approximate_requantization: false, run_validation: true, run_benchmark: false,
    runtime: { max_context: 32768, max_concurrency: 1, port: 8000 },
    benchmark: { repetitions: 5, n_prompt: [512, 2048], n_gen: [128], perplexity_context: 4096, perplexity_stride: 512 },
  },
};
