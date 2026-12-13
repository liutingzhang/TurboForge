// Browser-side Hugging Face config.json classifier. Port of the config-reading
// parts of src/turboforge/architecture.py and adapters/safetensors.py. Only the
// JSON metadata is used; no weight tensors are read (they are not uploaded).

import { MOE_ARCHITECTURES, DENSE_ARCHITECTURES, HF_ARCHITECTURES } from './recipes';

export interface HfConfigFacts {
  architectures: string[];
  architecture: string;          // architectures[0] or model_type or 'unknown'
  modelType: string;
  hiddenSize: number | null;
  maxPositionEmbeddings: number | null;
  linearNumValueHeads: number | null;
  numHiddenLayers: number | null;
  kind: 'moe' | 'dense' | 'unknown';
  quantMethod: string | null;    // 'nvfp4' | 'awq' | 'gptq' | 'compressed-tensors' | ... | null
  nvfp4Detected: boolean;
  torchDtype: string | null;
  mtpHint: boolean;              // config declares nextn/mtp layers
  license: string | null;
  raw: Record<string, unknown>;
}

function asRecord(v: unknown): Record<string, unknown> | null {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function textConfig(config: Record<string, unknown>): Record<string, unknown> {
  const t = asRecord(config.text_config);
  return t ?? config;
}

function posInt(v: unknown): number | null {
  return typeof v === 'number' && Number.isInteger(v) && v > 0 ? v : null;
}

// Recursively search an object for a substring in any key or string value.
function containsSubstring(node: unknown, needle: string, depth = 0): boolean {
  if (depth > 8 || node === null || node === undefined) return false;
  const lower = needle.toLowerCase();
  if (typeof node === 'string') return node.toLowerCase().includes(lower);
  if (Array.isArray(node)) return node.some((x) => containsSubstring(x, needle, depth + 1));
  const rec = asRecord(node);
  if (rec) {
    for (const [k, v] of Object.entries(rec)) {
      if (k.toLowerCase().includes(lower)) return true;
      if (containsSubstring(v, needle, depth + 1)) return true;
    }
  }
  return false;
}

export function classifyHfConfig(config: Record<string, unknown>): HfConfigFacts {
  const text = textConfig(config);
  const archRaw = config.architectures;
  const architectures = Array.isArray(archRaw) ? archRaw.filter((x): x is string => typeof x === 'string') : [];
  const modelType = typeof config.model_type === 'string' ? config.model_type
    : typeof text.model_type === 'string' ? (text.model_type as string) : '';
  const architecture = architectures[0] ?? modelType ?? 'unknown';

  const kind: 'moe' | 'dense' | 'unknown' =
    architectures.some((a) => MOE_ARCHITECTURES.has(a)) ? 'moe'
    : architectures.some((a) => DENSE_ARCHITECTURES.has(a) || (HF_ARCHITECTURES as readonly string[]).includes(a)) ? 'dense'
    : (['num_experts', 'num_local_experts', 'moe_intermediate_size'].some((k) => posInt(text[k]) !== null) ? 'moe' : 'unknown');

  // Quantization config may live under several keys.
  const qcfg =
    asRecord(config.quantization_config) ??
    asRecord(config.quantize_config) ??
    asRecord(config.quant_config) ??
    asRecord(config.hf_quant_config) ??
    null;
  let quantMethod: string | null = null;
  if (qcfg) {
    const m = qcfg.quant_method ?? qcfg.name;
    if (typeof m === 'string') quantMethod = m.toLowerCase();
  }
  const nvfp4Detected = containsSubstring(qcfg ?? {}, 'nvfp4');
  if (nvfp4Detected) quantMethod = 'nvfp4';

  const mtpHint =
    posInt(text.num_nextn_predict_layers) !== null ||
    asRecord(text.mtp_config) !== null ||
    posInt(text.num_mtp_layers) !== null ||
    posInt(config.num_nextn_predict_layers) !== null;

  return {
    architectures,
    architecture,
    modelType,
    hiddenSize: posInt(text.hidden_size),
    maxPositionEmbeddings: posInt(text.max_position_embeddings),
    linearNumValueHeads: posInt(text.linear_num_value_heads),
    numHiddenLayers: posInt(text.num_hidden_layers),
    kind,
    quantMethod,
    nvfp4Detected,
    torchDtype: typeof config.torch_dtype === 'string' ? config.torch_dtype
      : typeof text.torch_dtype === 'string' ? (text.torch_dtype as string) : null,
    mtpHint,
    license: typeof config.license === 'string' ? config.license : null,
    raw: config,
  };
}

// Map GGUF short architecture names to the HF architecture classes used by the
// verified recipe registry. Unknown names stay unmapped and require user input.
export function ggufArchToHf(arch: string): string | null {
  const map: Record<string, string> = {
    qwen35: 'Qwen3_5ForCausalLM',
    qwen4exp: 'Qwen4ExpForCausalLM',
    gemma4: 'Gemma4ForCausalLM',
    flint: 'FlintForCausalLM',
    deepseek41: 'DeepseekV41ForCausalLM',
  };
  return map[arch] ?? null;
}
