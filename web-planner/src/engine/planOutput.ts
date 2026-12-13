// Build the downloadable artifacts: a ForgeConfig JSON that feeds the local
// TurboForge CLI (`turboforge run-config <file>`), the full ForgePlan JSON, and
// a human-readable Markdown summary. Nothing here invents a measurement.

import type { ForgeConfig, ForgePlan, Diagnostic } from '../api/types';
import { humanBytes } from '../utils/format';

// The exact shape ForgeConfig.from_dict accepts (domain.py). Unknown keys are
// rejected locally, so we emit only known fields and keep `_`-prefixed comments.
export function buildDownloadableConfig(plan: ForgePlan, opts: {
  inputPath: string;
  outputDir: string;
  sources: Record<string, string>;
}): ForgeConfig {
  const c = plan.config;
  const cfg: Record<string, unknown> = {
    _comment: 'TurboForge Web Planner 生成。在本地运行：turboforge run-config <此文件>。'
      + '本文件由浏览器根据上传的元数据规划，未上传模型、未修改权重、未执行转换。',
    input_path: opts.inputPath,
    output_dir: opts.outputDir,
    target: c.target || 'auto',
    jailbreak: c.jailbreak || 'none',
    jailbreak_params: c.jailbreak_params ?? {},
    runtime: c.runtime ?? {},
    quantization: c.quantization ?? {},
    allow_approximate_requantization: Boolean(c.allow_approximate_requantization),
    sources: Object.fromEntries(Object.entries(opts.sources).filter(([, v]) => typeof v === 'string' && v.trim())),
    device: c.device || 'cuda',
    run_validation: c.run_validation !== false,
    run_benchmark: Boolean(c.run_benchmark),
    benchmark: c.benchmark ?? {},
  };
  return cfg as unknown as ForgeConfig;
}

const SEV_ORDER: Record<string, number> = { error: 0, warning: 1, info: 2 };

function diagLines(diagnostics: Diagnostic[]): string[] {
  const sorted = [...diagnostics].sort((a, b) => SEV_ORDER[a.severity] - SEV_ORDER[b.severity]);
  return sorted.map((d) => {
    const tag = d.severity === 'error' ? '错误' : d.severity === 'warning' ? '警告' : '信息';
    const alts = d.alternatives.length ? `\n  - 备选：${d.alternatives.join('；')}` : '';
    return `- [${tag}] ${d.code}：${d.message}${alts}`;
  });
}

export function buildMarkdownPlan(plan: ForgePlan, meta: {
  inputPath: string; outputDir: string; sources: Record<string, string>; generatedAt: string;
}): string {
  const insp = plan.inspection;
  const hfRoute = Boolean(plan.backend?.startsWith('hf_'));
  const compile = plan.steps.find((s) => s.name === 'quantize+compile');
  const d = compile?.details ?? {};
  const r = plan.resources;
  const s = plan.serving;
  const lines: string[] = [];
  lines.push('# TurboForge 转换计划');
  lines.push('');
  lines.push(`> 生成时间：${meta.generatedAt}　·　由 TurboForge Web Planner 在浏览器内规划`);
  lines.push(hfRoute
    ? '> 本计划未上传模型、未修改权重、未执行转换。下载的配置在本地用 turboforge run-config 运行，自动准备独立 GPTQModel + CUDA 13 环境。'
    : '> 本计划未上传模型、未修改权重、未执行 CUDA 转换。下载的配置需在本地用 TurboForge CLI 配合 NInfer 源码树与 torch 运行。');
  lines.push('');
  lines.push(`**状态**：${plan.executable ? '已规划（可下载配置与计划；符合条件的 Qwen3.5 0.8B Q8_0 GGUF 还可在网页第四步直出真实 .ninfer，其余最终模型由本地运行产出）' : '无可用配方（见诊断）'}`);
  lines.push('');
  lines.push('## 模型识别');
  lines.push(`- 架构：\`${insp.architecture}\`　·　输入类型：\`${insp.input_kind}\`　·　权重精度：\`${insp.weight_precision}\``);
  if (insp.element_count) lines.push(`- 元素数：${insp.element_count.toLocaleString()}　·　张量数：${insp.tensor_count}`);
  if (insp.tensor_bytes) lines.push(`- 源体积：${humanBytes(insp.tensor_bytes)}`);
  const spec = insp.speculative_components ?? {};
  const mtpDetected = Boolean((spec.mtp as { detected?: boolean } | undefined)?.detected);
  const dflashDetected = Boolean((spec.dflash2 as { detected?: boolean } | undefined)?.detected);
  // The plan's decision is the retained --components string (GGUF header
  // evidence included); reporting inspection alone would contradict the
  // speculative step and serving flags on import routes.
  const comps = String(d.components ?? 'text').split(',');
  const viaImport = ((d.extra_sources ?? []) as string[]).some((s) => s === 'gguf' || s === 'ternary');
  const state = (retained: boolean, detected: boolean) =>
    retained ? (detected || viaImport ? '已检测 · 自动随附' : '来源已声明 · 自动随附')
      : detected ? '已检测 · 当前路线不保留（见诊断）' : '未检测';
  lines.push(`- MTP：${state(comps.includes('mtp'), mtpDetected)}　·　DFlash2：${state(comps.includes('dflash2'), dflashDetected)}`);
  lines.push('');
  lines.push('## 转换目标');
  if (compile) {
    lines.push(`- 配方：\`${plan.backend}\`（${d.label}）`);
    lines.push(`- 标称位宽：${d.nominal_bits ?? '由源决定'} bit　·　典型 bpw：${d.typical_bpw ?? '由源决定'}`);
    lines.push(`- 存储格式：${(d.storage_formats ?? []).join(', ')}`);
    lines.push(`- 组件：${d.components ?? 'text'}　·　设备：${d.device}${d.gpu_note ? `　·　${d.gpu_note}` : ''}`);
    if (d.engine === 'gptqmodel') {
      const o = (d.options ?? {}) as Record<string, unknown>;
      lines.push(`- 引擎：GPTQModel（HF 原生检查点，非 .ninfer）　·　分组：${o.group_size ?? 128}　·　后端：${o.backend ?? 'auto'}`);
      lines.push(`- 校准：${o.samples ?? 128} 条样本 × ${o.sequence_length ?? 512} token；${d.calibration ?? ''}`);
    }
    if (d.extra_sources?.length) lines.push(`- 需要来源：${d.extra_sources.map((x: string) => `--source ${x}=`).join(' ')}`);
    if (d.notes?.length) { lines.push('- 说明：'); d.notes.forEach((n: string) => lines.push(`  - ${n}`)); }
  } else {
    lines.push('- 未选择配方（见诊断）。');
  }
  lines.push('');
  lines.push('## 处理步骤');
  const stepTitle: Record<string, string> = { jailbreak: '越狱处理', 'quantize+compile': '量化 + 编译', speculative: 'MTP/DFlash2 随附', validate: '验证' };
  const stepStatus: Record<string, string> = { planned: '已规划', blocked: '被阻止', skipped: '跳过' };
  plan.steps.forEach((st) => {
    lines.push(`- ${stepTitle[st.name] ?? st.name}　[${stepStatus[st.status] ?? st.status}]　\`${st.implementation}\``);
  });
  lines.push('');
  if (s) {
    lines.push('## 服务参数（自动，不改变产物）');
    lines.push(`- KV 精度：${s.kv_dtype}　·　投机解码：${s.spec ? `${s.spec}（draft ${s.draft_tokens}）` : '无'}`);
    lines.push(`- 服务上下文：${s.max_context}${s.context_ceiling ? `（上限 ${s.context_ceiling}）` : ''}　·　并发/端口：${s.max_concurrency}/${s.port}${hfRoute ? '' : `　·　嵌入 Q4：${s.embedding_q4 ? '启用' : '省略'}`}`);
    if (s.launcher_flags.length) lines.push(`- 启动旗标：\`${s.launcher_flags.join(' ')}\``);
    lines.push('');
  }
  if (r) {
    lines.push('## 资源预估（非实测）');
    lines.push(`- 临时磁盘：${humanBytes(r.temporary_disk_bytes)}${r.available_disk_bytes ? ` / 可用 ${humanBytes(r.available_disk_bytes)}` : ''}`);
    lines.push(`- 服务显存：${r.peak_vram_bytes !== null ? humanBytes(r.peak_vram_bytes) : '未建模'}${r.available_vram_bytes !== null ? ` / 可用 ${humanBytes(r.available_vram_bytes)}` : ''}`);
    lines.push(`- 峰值内存：${r.peak_ram_bytes !== null ? humanBytes(r.peak_ram_bytes) : '未建模'}${r.available_ram_bytes !== null ? ` / 可用 ${humanBytes(r.available_ram_bytes)}` : ''}`);
    if (r.estimated_output_bytes !== null) lines.push(`- 预计产物：${humanBytes(r.estimated_output_bytes)}`);
    lines.push('- 估算假设：');
    r.assumptions.forEach((a) => lines.push(`  - ${a}`));
    lines.push('');
  }
  lines.push('## 诊断与风险');
  const dl = diagLines(plan.diagnostics);
  lines.push(dl.length ? dl.join('\n') : '- 无');
  lines.push('');
  lines.push('## 本地运行');
  lines.push('```bash');
  lines.push('# 1) 把配置中的占位路径（<…>）替换为本机真实路径，准备好模型与来源文件');
  lines.push('# 2) 运行：');
  lines.push('turboforge run-config turboforge-config.json');
  lines.push('```');
  if (hfRoute) {
    lines.push('');
    lines.push('HF 原生路线首次运行会自动准备独立 GPTQModel + CUDA 13 PyTorch 环境（需 NVIDIA 驱动 580+），不改动已有 NInfer 环境；产物为 HF 原生检查点，用 GPTQModel 引擎服务。');
  }
  lines.push('');
  lines.push('### 对应配置');
  lines.push('```json');
  lines.push(JSON.stringify({
    input_path: meta.inputPath,
    output_dir: meta.outputDir,
    target: plan.config.target || 'auto',
    jailbreak: plan.config.jailbreak || 'none',
    sources: meta.sources,
    device: plan.config.device || 'cuda',
    runtime: plan.config.runtime ?? {},
    quantization: plan.config.quantization ?? {},
  }, null, 2));
  lines.push('```');
  return lines.join('\n');
}

export function download(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
