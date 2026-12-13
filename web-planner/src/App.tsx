import { useEffect, useMemo, useRef, useState } from 'react';
import { Button, Checkbox, Collapse, InputNumber, Select, Space, Spin, Steps, Upload } from 'antd';
import { ArrowLeftOutlined, ArrowRightOutlined, CloudUploadOutlined, DownloadOutlined, FileTextOutlined, ReloadOutlined, RobotOutlined, StopOutlined } from '@ant-design/icons';
import AppHeader from './components/AppHeader';
import AssistantDrawer from './components/AssistantDrawer';
import DownloadPanel from './components/DownloadPanel';
import Field from './components/Field';
import JailbreakPanel from './components/JailbreakPanel';
import PlanPreview from './components/PlanPreview';
import RoutingPanel from './components/RoutingPanel';
import { Chip, EmptyHint, Fact, Notice, Panel, StepHeader } from './components/ui';
import { analyzeGguf, type ConversionInfo, type QuantTarget } from './engine/ggufConversion';
import { supportsNinferStandalone } from './engine/ninferConversion';
import { inspectGgufHeader, readGgufHeader, type GgufHeader, type GgufInspection } from './engine/gguf';
import { classifyHfConfig, ggufArchToHf, type HfConfigFacts } from './engine/config';
import { inspectionFromGguf, inspectionFromHfConfig } from './engine/inspect';
import { availableRecipes, buildPlan, type Hardware } from './engine/planner';
import { CLIENT_META } from './engine/meta';
import { buildRoutingReport, detectGgufKind, gpuTier, routeModel, ENGINE_URLS, type ExecutionMode, type GpuTier } from './engine/routing';
import { buildDownloadableConfig, buildMarkdownPlan, download } from './engine/planOutput';
import { downloadZip } from './engine/zip';
import type { BackendCapability, ForgeConfig, ForgePlan, ModelInspection } from './api/types';
import type { RecipeSpec } from './engine/recipes';
import { humanBytes } from './utils/format';

const STORAGE_KEY = 'turboforge-pending-output';

async function removeTemporary(key: string) {
  if (!/^tf-[a-f0-9-]+$/.test(key) || !navigator.storage?.getDirectory) return;
  const directory = await (await navigator.storage.getDirectory()).getDirectoryHandle('turboforge-transient').catch(() => null);
  await directory?.removeEntry(key).catch(() => {});
}

const SOURCE_LABELS: Record<string, string> = {
  gguf: 'GGUF 权重文件', ternary: '已发布三值 PQ2_0 GGUF', quantized: 'NVFP4 检查点目录',
  imatrix: 'imatrix 校准文件', mtp: 'MTP 组件目录', dflash2: 'DFlash2 组件目录', ngram: 'ngram 组件目录',
  engram: 'Engram 表 GGUF', dspark: 'DSpark GGUF / STQ 目录', dflash: 'DFlash 组件目录', vision: '视觉 mmproj GGUF', bias_vl: '旧版视觉 bias 文件',
};

export default function App() {
  const [stage, setStage] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [ggufShards, setGgufShards] = useState<File[]>([]);
  const [ggufUploadKey, setGgufUploadKey] = useState(0);
  const [inputKind, setInputKind] = useState<'gguf' | 'hf' | null>(null);
  const [convInfo, setConvInfo] = useState<ConversionInfo | null>(null);
  const [ggufHeader, setGgufHeader] = useState<GgufHeader | null>(null);
  const [ggufInsp, setGgufInsp] = useState<GgufInspection | null>(null);
  const [hfFacts, setHfFacts] = useState<HfConfigFacts | null>(null);
  const [hfTotalBytes, setHfTotalBytes] = useState<number | null>(null);
  const [kindOverride, setKindOverride] = useState<'auto' | 'dense' | 'moe'>('auto');
  const [gpu, setGpu] = useState<GpuTier>('other');
  const [modeChoice, setModeChoice] = useState<ExecutionMode | null>(null);
  const [choice, setChoice] = useState<QuantTarget | 'auto'>('auto');
  const [allowRequantization, setAllowRequantization] = useState(false);
  const [targetRecipe, setTargetRecipe] = useState('auto');
  const [jailbreak, setJailbreak] = useState('none');
  const [jailbreakParams, setJailbreakParams] = useState<Record<string, unknown>>({});
  const [companionFiles, setCompanionFiles] = useState<Record<string, File>>({});
  const [hfOpts, setHfOpts] = useState<{ group_size: number; backend: string; samples: number; sequence_length: number }>(
    { group_size: 128, backend: 'auto', samples: 128, sequence_length: 512 });
  const [runtimeOpts, setRuntimeOpts] = useState<{ speculative: string; max_context: number; max_concurrency: number; port: number }>(
    { speculative: 'auto', max_context: 32768, max_concurrency: 1, port: 8000 });
  const [device, setDevice] = useState<'cuda' | 'cpu'>('cuda');
  const [planResult, setPlanResult] = useState<{ plan: ForgePlan; capabilities: BackendCapability[]; recipes: RecipeSpec[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [produceError, setProduceError] = useState<string | null>(null);
  const [reading, setReading] = useState(false);
  const [running, setRunning] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [progress, setProgress] = useState<{ phase: string; completedBytes: number; totalBytes: number } | null>(null);
  const [output, setOutput] = useState<{
    url: string; name: string; bytes: number; kind: 'gguf' | 'ninfer';
    converted: number; preserved: number; objects?: number; parameters?: number;
  } | null>(null);
  const [aiContext, setAiContext] = useState<string[]>([]);
  const [aiOpen, setAiOpen] = useState(false);
  const worker = useRef<Worker | null>(null);
  const outputUrl = useRef<string | null>(null);
  const storageKey = useRef<string | null>(null);

  // -- identification ---------------------------------------------------------
  const detectedKind = inputKind === 'gguf' && ggufInsp
    ? detectGgufKind(ggufInsp, ggufHeader?.tensors.map((t) => t.name) ?? [])
    : hfFacts?.kind ?? 'unknown';
  const kind = kindOverride === 'auto' ? detectedKind : kindOverride;
  const hfArch = hfFacts && hfFacts.architecture !== 'unknown'
    ? hfFacts.architecture
    : ggufInsp ? ggufArchToHf(ggufInsp.architecture) : null;
  const route = kind !== 'unknown' ? routeModel(kind, hfArch, gpu) : null;
  const browserAvailable = inputKind === 'gguf' && ggufShards.length <= 1 && Boolean(convInfo?.supported);
  const ninferEligible = inputKind === 'gguf' && ggufShards.length <= 1 && supportsNinferStandalone(ggufInsp);
  const guideAvailable = route?.engine === 'basalt';

  const hfInspection = useMemo(() => hfFacts
    ? inspectionFromHfConfig({ fileName: file?.name ?? 'config.json', facts: hfFacts, totalSizeBytes: hfTotalBytes })
    : null, [hfFacts, hfTotalBytes, file]);

  const ggufPlanData = useMemo(() => inputKind === 'gguf' && ggufInsp && file
    ? inspectionFromGguf({ fileName: file.name, bytes: file.size, g: ggufInsp, hfArchitecture: hfArch })
    : null, [inputKind, ggufInsp, file, hfArch]);

  const planInspection: ModelInspection | null = inputKind === 'hf' ? hfInspection
    : ggufPlanData ? (ggufPlanData.standaloneModel ?? { ...ggufPlanData.ggufKind, architecture: hfArch ?? ggufPlanData.ggufKind.architecture })
    : null;
  const hiddenSize = hfFacts?.hiddenSize ?? ggufInsp?.hiddenSize ?? null;
  const linearValueHeads = hfFacts?.linearNumValueHeads ?? null;
  const recipeCandidates = useMemo(() => planInspection ? availableRecipes(planInspection, hiddenSize) : [], [planInspection?.architecture, planInspection?.input_kind, planInspection?.weight_precision, hiddenSize]);
  // 路由只给默认推荐；没有本地 NInfer 配方的 Dense GGUF 默认走可用的浏览器转换。
  // 用户一旦显式选择产出方式，后续路由变化不再覆盖该选择。
  const recommendedMode: ExecutionMode = !route ? 'plan'
    : kind === 'dense' ? (inputKind === 'gguf' && browserAvailable && !recipeCandidates.some((r) => r.engine === 'ninfer') ? 'browser' : 'plan')
    : route.engine === 'basalt' ? 'guide'
    : 'browser';
  const requestedMode = modeChoice ?? recommendedMode;
  const effectiveMode: ExecutionMode = requestedMode === 'browser' && !browserAvailable ? 'plan'
    : requestedMode === 'guide' && !guideAvailable ? 'plan'
    : requestedMode;
  const highPrecisionInput = planInspection ? ['bf16', 'fp16', 'fp32'].includes(planInspection.weight_precision) : false;
  const packedInput = hfFacts?.quantMethod === 'awq' || hfFacts?.quantMethod === 'gptq';
  const hfTargetChosen = targetRecipe.startsWith('hf_') || (packedInput && targetRecipe === 'auto');

  const sourceLabel = convInfo?.sourceLabel ?? '';
  const mtpDetected = inputKind === 'gguf' ? Boolean(ggufInsp?.hasMtp) : Boolean(hfFacts?.mtpHint);
  const dflashDetected = inputKind === 'gguf' ? Boolean(ggufInsp?.hasDflash2) : false;
  const mtpHintOnly = inputKind === 'hf' && mtpDetected;
  const mtpAvailable = mtpDetected || Boolean(companionFiles.mtp);
  const dflash2Available = dflashDetected || Boolean(companionFiles.dflash2);

  // -- local-build plan -------------------------------------------------------
  useEffect(() => {
    if (effectiveMode !== 'plan' || !planInspection || !file) { setPlanResult(null); return; }
    const sources: Record<string, string> = {};
    if (inputKind === 'gguf') sources.gguf = file.name;
    for (const [name, companion] of Object.entries(companionFiles)) sources[name] = companion.name;
    const secondary = planInspection.input_kind === 'gguf';
    // 自动目标会落到 HF 原生路线时（没有可运行的 NInfer 配方），必须同步把
    // 推测解码关闭、并发设为 1、验证开启，避免界面选项与计划参数互相矛盾。
    const localCandidates = availableRecipes(planInspection, hiddenSize);
    const providedNow = Object.keys(sources);
    const hfResolved = targetRecipe.startsWith('hf_') || (targetRecipe === 'auto'
      && localCandidates.length > 0
      && !localCandidates.some((r) => r.engine === 'ninfer' && r.extraSources.every((s) => providedNow.includes(s))));
    const config: ForgeConfig = {
      input_path: secondary ? '<原始 HF 目录>' : inputKind === 'gguf' ? `<请填写本机路径：${file.name}>` : '<本机 HF 模型目录>',
      output_dir: './turboforge-output',
      target: targetRecipe,
      jailbreak,
      jailbreak_params: jailbreakParams,
      runtime: hfResolved ? { ...runtimeOpts, speculative: 'none', max_concurrency: 1 } : { ...runtimeOpts },
      quantization: hfResolved ? { ...hfOpts } : {},
      allow_approximate_requantization: false,
      sources,
      device,
      run_validation: true,
      run_benchmark: false,
      benchmark: {},
    };
    const tier = gpuTier(gpu);
    const hardware: Hardware = {
      vramFreeBytes: null,
      ramFreeBytes: null, diskFreeBytes: null,
      computeCap: tier.computeCap, gpuName: tier.label,
    };
    try {
      setPlanResult(buildPlan({
        inspection: planInspection, config, hardware, hiddenSize, linearValueHeads,
        ggufSource: inputKind === 'gguf' && ggufInsp ? { inspection: ggufInsp, bytes: file.size } : null,
      }));
    } catch (e) {
      setPlanResult(null);
      setError(e instanceof Error ? e.message : '规划失败。');
    }
    // planInspection is derived from the memoized inputs below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveMode, planInspection?.architecture, planInspection?.input_kind, planInspection?.weight_precision, planInspection?.element_count,
      file, inputKind, targetRecipe, jailbreak, jailbreakParams, companionFiles, gpu, hfOpts, hfTargetChosen, hiddenSize, linearValueHeads, ggufInsp,
      runtimeOpts, device]);

  const activeRecipe = recipeCandidates.find((r) => r.recipe === (targetRecipe !== 'auto' ? targetRecipe : planResult?.plan.backend));
  const neededSources = activeRecipe?.extraSources ?? [];
  const hfActive = hfTargetChosen || activeRecipe?.engine === 'gptqmodel';
  const optionalCompanions = activeRecipe?.recipe === 'gemma4_gguf' ? ['mtp', 'vision']
    : activeRecipe?.recipe === 'qwen3_8_27b_gguf' ? ['mtp', 'vision']
    : activeRecipe?.recipe === 'deepseek_v41_gguf' ? ['dspark', 'vision', 'bias_vl']
    : activeRecipe?.recipe.startsWith('qwen3_8_flash_next') ? ['ngram', 'mtp', 'vision']
    : activeRecipe?.architectures.some((architecture) => architecture === 'Qwen3_5ForCausalLM' || architecture === 'Qwen3_5ForConditionalGeneration') ? ['mtp', 'dflash2'] : [];
  const companionKeys = [...new Set([...neededSources.filter((source) => source !== 'gguf'), ...optionalCompanions])];

  // 自动推荐只给建议；用户手动选择时 effectiveTarget 始终以用户选择为准。
  const autoTarget: QuantTarget = sourceLabel === 'Q8_0' ? 'Q8_0'
    : sourceLabel === 'Q5_0' ? 'Q5_0'
    : sourceLabel === 'Q4_0' ? 'Q4_0'
    : /\bQ[234]/.test(sourceLabel) ? 'Q4_0' : 'Q5_0';
  const effectiveTarget: QuantTarget = choice === 'auto' ? autoTarget : choice;
  const needsConsent = Boolean(convInfo?.quantized && effectiveTarget !== convInfo.sourceLabel);

  // HF 原生路线不支持 Heretic（交互式保存不适用）；自动切到 HF 路线时必须
  // 把已选的 heretic 复位，避免界面上显示被过滤掉的选项、计划仍带 heretic。
  useEffect(() => {
    if (hfActive && jailbreak === 'heretic') { setJailbreak('none'); setJailbreakParams({}); }
  }, [hfActive, jailbreak]);

  // -- uploads ------------------------------------------------------------------
  const resetIdentification = () => {
    setConvInfo(null); setGgufHeader(null); setGgufInsp(null); setGgufShards([]); setGgufUploadKey((key) => key + 1); setHfFacts(null); setHfTotalBytes(null);
    setKindOverride('auto'); setModeChoice(null); setChoice('auto'); setAllowRequantization(false);
    setTargetRecipe('auto'); setJailbreak('none'); setJailbreakParams({}); setCompanionFiles({}); setPlanResult(null);
    setHfOpts({ group_size: 128, backend: 'auto', samples: 128, sequence_length: 512 });
    setRuntimeOpts({ speculative: 'auto', max_context: 32768, max_concurrency: 1, port: 8000 });
    setDevice('cuda');
    setError(null); setProgress(null);
  };

  const onGgufFiles = async (files: File[]) => {
    if (running || !files.length) return;
    const f = files[0];
    if (output) await resetOutput();
    resetIdentification();
    setGgufShards(files);
    setFile(f); setInputKind('gguf'); setReading(true);
    try {
      const info = await analyzeGguf(f);
      setConvInfo(info);
      try {
        const header = await readGgufHeader(f);
        setGgufHeader(header);
        setGgufInsp(inspectGgufHeader(header));
      } catch (e) {
        setError(e instanceof Error ? e.message : '无法读取 GGUF 头部。');
      }
      if (!info.supported) setError(`浏览器转换不可用：${info.reason ?? '编码不支持'}。仍可继续规划本地 .ninfer 构建。`);
      setAiContext([
        files.length > 1 ? `已选择 ${files.length} 个 GGUF 分片，首片用于识别：${f.name}` : `已选择 GGUF：${f.name}，${humanBytes(f.size)}`,
        `来源编码 ${info.sourceLabel}，首片张量 ${info.tensorCount} 个`,
        info.hasMtp ? '检测到 MTP 组件，将按来源保留' : '未检测到 MTP',
        info.hasDflash2 ? '检测到 DFlash2 组件，将按来源保留' : '未检测到 DFlash2',
      ]);
    } catch (e) {
      setConvInfo(null);
      setError(e instanceof Error ? e.message : '无法识别此 GGUF。');
    } finally { setReading(false); }
  };

  const onHfFile = async (f: File) => {
    if (running) return;
    if (output) await resetOutput();
    setReading(true); setError(null);
    try {
      const parsed = JSON.parse(await f.text()) as Record<string, unknown>;
      const metadata = parsed.metadata as Record<string, unknown> | undefined;
      if (metadata && typeof metadata.total_size === 'number' && parsed.weight_map) {
        setHfTotalBytes(metadata.total_size);
        setAiContext((prev) => [...prev, `safetensors index：total_size ${humanBytes(metadata.total_size as number)}`]);
        return;
      }
      resetIdentification();
      const facts = classifyHfConfig(parsed);
      setFile(f); setInputKind('hf'); setHfFacts(facts);
      setAiContext([
        `已上传 HF 配置：${f.name}`,
        `架构 ${facts.architecture}，结构 ${facts.kind}`,
        facts.torchDtype ? `torch_dtype ${facts.torchDtype}` : '未声明 torch_dtype',
        '元数据规划模式：权重未上传，实际转换在本地执行',
      ]);
    } catch (e) {
      setError(e instanceof Error ? `无法解析 ${f.name}：${e.message}` : '无法解析 JSON。');
    } finally { setReading(false); }
  };

  // -- browser conversion ---------------------------------------------------------
  const startConversion = () => {
    if (!file || !convInfo?.supported || running || (needsConsent && !allowRequantization)) return;
    if (output) void resetOutput();
    setError(null); setProduceError(null); setProgress(null); setRunning(true); setCancelling(false);
    const key = `tf-${crypto.randomUUID()}`;
    storageKey.current = key;
    localStorage.setItem(STORAGE_KEY, key);
    const instance = new Worker(new URL('./engine/conversion.worker.ts', import.meta.url), { type: 'module' });
    worker.current = instance;
    instance.onmessage = async (event: MessageEvent<any>) => {
      const message = event.data;
      if (message.type === 'progress') setProgress(message);
      if (message.type === 'done') {
        const url = URL.createObjectURL(message.output);
        outputUrl.current = url;
        storageKey.current = message.storageKey;
        if (!message.storageKey) localStorage.removeItem(STORAGE_KEY);
        const base = file.name.replace(/\.gguf$/i, '').replace(/[^\w.-]+/g, '-').slice(0, 120) || 'model';
        setOutput({ url, name: `${base}-${effectiveTarget}.gguf`, bytes: message.output.size, kind: 'gguf',
          converted: message.result.convertedTensors, preserved: message.result.preservedTensors });
        setRunning(false); setCancelling(false); instance.terminate(); worker.current = null;
        setAiContext((prev) => [...prev, `浏览器转换完成：${effectiveTarget}，输出 ${humanBytes(message.output.size)}`]);
      }
      if (message.type === 'cancelled' || message.type === 'error') {
        if (message.type === 'error') setProduceError(message.message);
        localStorage.removeItem(STORAGE_KEY); storageKey.current = null;
        setRunning(false); setCancelling(false); setProgress(null); instance.terminate(); worker.current = null;
      }
    };
    instance.onerror = () => {
      void removeTemporary(key); localStorage.removeItem(STORAGE_KEY); storageKey.current = null;
      setProduceError('浏览器转换线程异常终止，未生成模型文件。'); setRunning(false); setCancelling(false);
      instance.terminate(); worker.current = null;
    };
    instance.postMessage({ type: 'start', file, target: effectiveTarget, allowRequantization, storageKey: key });
    setAiContext((prev) => [...prev, `开始浏览器 CPU 转换：目标 ${effectiveTarget}`]);
  };

  const startNinferConversion = () => {
    if (!file || !ninferEligible || running) return;
    if (output) void resetOutput();
    setError(null); setProduceError(null); setProgress(null); setRunning(true); setCancelling(false);
    const key = `tf-${crypto.randomUUID()}`;
    storageKey.current = key;
    localStorage.setItem(STORAGE_KEY, key);
    const instance = new Worker(new URL('./engine/ninfer.worker.ts', import.meta.url), { type: 'module' });
    worker.current = instance;
    instance.onmessage = (event: MessageEvent<any>) => {
      const message = event.data;
      if (message.type === 'progress') setProgress(message);
      if (message.type === 'done') {
        const url = URL.createObjectURL(message.output);
        outputUrl.current = url;
        storageKey.current = message.storageKey;
        if (!message.storageKey) localStorage.removeItem(STORAGE_KEY);
        const base = file.name.replace(/\.gguf$/i, '').replace(/[^\w.-]+/g, '-').slice(0, 120) || 'model';
        setOutput({ url, name: `${base}.ninfer`, bytes: message.output.size, kind: 'ninfer',
          converted: 0, preserved: 0, objects: message.result.objects, parameters: message.result.parameters });
        setRunning(false); setCancelling(false); instance.terminate(); worker.current = null;
        setAiContext((prev) => [...prev, `NInfer v3 模型文件生成完成：${humanBytes(message.output.size)}`]);
      }
      if (message.type === 'cancelled' || message.type === 'error') {
        if (message.type === 'error') setProduceError(message.message);
        localStorage.removeItem(STORAGE_KEY); storageKey.current = null;
        setRunning(false); setCancelling(false); setProgress(null); instance.terminate(); worker.current = null;
      }
    };
    instance.onerror = () => {
      void removeTemporary(key); localStorage.removeItem(STORAGE_KEY); storageKey.current = null;
      setProduceError('NInfer 转换线程异常终止，未生成模型文件。'); setRunning(false); setCancelling(false);
      instance.terminate(); worker.current = null;
    };
    instance.postMessage({ type: 'start', file, storageKey: key });
    setAiContext((prev) => [...prev, '开始浏览器 CPU 生成 NInfer v3 .ninfer 模型文件']);
  };

  const cancelConversion = () => {
    if (!worker.current || cancelling) return;
    setCancelling(true); worker.current.postMessage({ type: 'cancel' });
  };

  const resetOutput = async () => {
    if (outputUrl.current) URL.revokeObjectURL(outputUrl.current);
    outputUrl.current = null;
    const key = storageKey.current ?? localStorage.getItem(STORAGE_KEY);
    if (key) await removeTemporary(key);
    localStorage.removeItem(STORAGE_KEY); storageKey.current = null; setOutput(null); setProduceError(null);
  };

  const resetAll = async () => {
    worker.current?.terminate(); worker.current = null;
    await resetOutput();
    resetIdentification();
    setFile(null); setInputKind(null); setStage(0); setRunning(false); setCancelling(false); setAiContext([]);
  };

  useEffect(() => {
    const pending = localStorage.getItem(STORAGE_KEY);
    if (pending) void removeTemporary(pending).finally(() => localStorage.removeItem(STORAGE_KEY));
    const ask = () => setAiOpen(true);
    window.addEventListener('tf:ask', ask);
    return () => { window.removeEventListener('tf:ask', ask); worker.current?.terminate(); if (outputUrl.current) URL.revokeObjectURL(outputUrl.current); };
  }, []);

  useEffect(() => {
    const beforeUnload = (event: BeforeUnloadEvent) => { if (running) event.preventDefault(); };
    window.addEventListener('beforeunload', beforeUnload);
    return () => window.removeEventListener('beforeunload', beforeUnload);
  }, [running]);

  // -- downloads ------------------------------------------------------------------
  const baseName = (file?.name ?? 'model').replace(/\.(gguf|json)$/i, '').replace(/[^\w.-]+/g, '-').slice(0, 100) || 'model';
  const planArtifactData = () => {
    if (!planResult) return null;
    const sources: Record<string, string> = {};
    if (inputKind === 'gguf') sources.gguf = `<请填写本机路径：${file?.name ?? '模型.gguf'}>`;
    const selected = planResult.recipes.find((r) => r.recipe === planResult.plan.backend);
    for (const s of new Set([...(selected?.extraSources ?? []), ...Object.keys(companionFiles)])) {
      if (!sources[s]) sources[s] = `<请填写本机路径：${companionFiles[s]?.name ?? SOURCE_LABELS[s] ?? s}>`;
    }
    const opts = { inputPath: planResult.plan.config.input_path, outputDir: planResult.plan.config.output_dir, sources };
    return {
      opts,
      config: JSON.stringify(buildDownloadableConfig(planResult.plan, opts), null, 2),
      markdown: buildMarkdownPlan(planResult.plan, { ...opts, generatedAt: new Date().toLocaleString('zh-CN') }),
    };
  };
  const downloadPlanArtifacts = () => {
    const artifacts = planArtifactData();
    if (!artifacts) return;
    download(`${baseName}-turboforge-config.json`, artifacts.config, 'application/json');
    download(`${baseName}-plan.md`, artifacts.markdown, 'text/markdown');
  };
  const downloadLocalBundle = () => {
    const artifacts = planArtifactData();
    if (!artifacts) return;
    const encoder = new TextEncoder();
    const bat = `@echo off\r\nchcp 65001 >nul\r\nsetlocal EnableExtensions\r\ncd /d "%~dp0"\r\nwhere turboforge >nul 2>nul\r\nif errorlevel 1 (\r\n  echo [ERROR] turboforge CLI not found. Install TurboForge first.\r\n  pause\r\n  exit /b 1\r\n)\r\nturboforge run-config "turboforge-config.json"\r\nif errorlevel 1 (\r\n  echo [ERROR] Conversion failed. Check plan.md and diagnostics.\r\n  pause\r\n  exit /b 1\r\n)\r\necho [OK] Finished. Check output_dir in turboforge-config.json.\r\npause\r\n`;
    const sh = `#!/usr/bin/env sh\nset -eu\ncd "$(dirname "$0")"\nif ! command -v turboforge >/dev/null 2>&1; then\n  echo "[ERROR] turboforge CLI not found. Install TurboForge first." >&2\n  exit 1\nfi\nturboforge run-config turboforge-config.json\necho "[OK] Finished. Check output_dir in turboforge-config.json."\n`;
    const shardNote = ggufShards.length > 1
      ? `\n\n## GGUF 分片\n\n本地转换时必须保留以下全部分片，并与配置中的 gguf 首片路径放在同一目录：\n${ggufShards.map((shard) => `- ${shard.name}`).join('\n')}\n`
      : '';
    downloadZip(`${baseName}-turboforge-local.zip`, [
      { name: 'turboforge-config.json', data: encoder.encode(artifacts.config) },
      { name: 'plan.md', data: encoder.encode(artifacts.markdown + shardNote) },
      { name: 'run-turboforge.bat', data: encoder.encode(bat) },
      { name: 'run-turboforge.sh', data: encoder.encode(sh) },
      ...(ggufShards.length > 1 ? [{ name: 'GGUF_SHARDS.txt', data: encoder.encode(ggufShards.map((shard) => shard.name).join('\n') + '\n') }] : []),
    ]);
  };
  const downloadRoutingReport = () => {
    if (!route || kind === 'unknown') return;
    download(`${baseName}-routing-report.md`, buildRoutingReport(route, {
      modelName: file?.name ?? '未命名模型',
      architecture: hfArch ?? ggufInsp?.architecture ?? 'unknown',
      kind, gpuLabel: gpuTier(gpu).label,
      sourceLabel: convInfo?.sourceLabel ?? hfFacts?.torchDtype ?? '未知',
      generatedAt: new Date().toLocaleString('zh-CN'),
    }), 'text/markdown');
  };

  const canContinue = stage === 0
    ? Boolean(file && (inputKind === 'gguf' ? (convInfo || ggufInsp) : hfFacts))
    : stage === 1 ? true
    : stage === 2 ? true
    : false;

  const modeLabel = effectiveMode === 'browser' ? '浏览器 CPU 转换' : effectiveMode === 'plan' ? '本地构建计划' : 'Basalt 部署指导';
  const hfPlan = Boolean(planResult?.plan.backend?.startsWith('hf_'));

  const ggufOutput = output?.kind === 'gguf' ? output : null;
  const ninferOutput = output?.kind === 'ninfer' ? output : null;

  const produceBlock = inputKind === 'gguf' && convInfo?.supported ? (
    <div className="produce-block">
      <h3>模型文件 · 浏览器直出</h3>
      {needsConsent && (
        <div className="consent-box">
          <Checkbox checked={allowRequantization} onChange={(e) => setAllowRequantization(e.target.checked)}>
            我确认二次量化会积累精度损失，仍要从 {convInfo?.sourceLabel} 转为 {effectiveTarget}
          </Checkbox>
          <p className="muted">升位宽不能恢复已丢失的信息；转换后请用实际任务评估质量。</p>
        </div>
      )}
      {!running && !ggufOutput && (
        <Button type="primary" size="large" icon={<ArrowRightOutlined />} disabled={needsConsent && !allowRequantization} onClick={startConversion}>
          生成模型文件 · {effectiveTarget}
        </Button>
      )}
      {running && progress && (
        <div className="fade">
          <div className="meter">
            <div className="meter-head"><span><Spin size="small" /> <strong>{progress.phase}</strong></span><span className="muted">{humanBytes(progress.completedBytes)} / {humanBytes(progress.totalBytes)}</span></div>
            <div className="meter-track"><div className="meter-fill" style={{ width: `${progress.totalBytes ? Math.min(100, progress.completedBytes / progress.totalBytes * 100) : 0}%` }} /></div>
          </div>
          <Button danger icon={<StopOutlined />} loading={cancelling} onClick={cancelConversion}>取消转换</Button>
          <p className="muted">请保持此标签页打开。取消会清理临时输出，不提供不完整文件。</p>
        </div>
      )}
      {produceError && !running && <Notice tone="bad" title="产出提示">{produceError}</Notice>}
      {ggufOutput && <DownloadPanel output={ggufOutput} onReset={() => void resetOutput()} />}
      <p className="muted" style={{ fontSize: 12, marginTop: 10 }}>
        浏览器 CPU 分块量化，嵌入、输出头与 MTP/DFlash2 按源保留；产物为可直接下载运行的 GGUF（llama.cpp 等引擎）。
      </p>
    </div>
  ) : null;

  const ninferBlock = effectiveMode === 'plan' && inputKind === 'gguf' ? (
    <div className="produce-block">
      <h3>{ninferEligible ? '模型文件 · 浏览器直出 .ninfer' : '模型文件 · 本地构建'}</h3>
      {ninferEligible ? (
        <>
          <p className="muted" style={{ fontSize: 12 }}>
            当前来源属于已验证的 Qwen3.5 0.8B Q8_0 独立路线。浏览器用 CPU 写入真实 NInfer v3 容器与内嵌分词器资源；不执行 GPU 推理，也不改名伪装。直出路线不执行越狱，需要越狱请使用下方配置本地构建。
          </p>
          {!running && !ninferOutput && (
            <Button type="primary" size="large" icon={<ArrowRightOutlined />} onClick={startNinferConversion}>
              生成 .ninfer 模型文件
            </Button>
          )}
          {running && progress && (
            <div className="fade">
              <div className="meter">
                <div className="meter-head"><span><Spin size="small" /> <strong>{progress.phase}</strong></span><span className="muted">{humanBytes(progress.completedBytes)} / {humanBytes(progress.totalBytes)}</span></div>
                <div className="meter-track"><div className="meter-fill" style={{ width: `${progress.totalBytes ? Math.min(100, progress.completedBytes / progress.totalBytes * 100) : 0}%` }} /></div>
              </div>
              <Button danger icon={<StopOutlined />} loading={cancelling} onClick={cancelConversion}>取消转换</Button>
              <p className="muted">请保持此标签页打开。取消会清理临时输出，不提供不完整文件。</p>
            </div>
          )}
          {produceError && !running && <Notice tone="bad" title="产出提示">{produceError}</Notice>}
          {ninferOutput && <DownloadPanel output={ninferOutput} onReset={() => void resetOutput()} />}
        </>
      ) : (
        <Notice tone="info" title={ggufInsp?.hasMtp ? '检测到 MTP：直出路线不静默丢弃' : '此来源不在浏览器 .ninfer 直出验证范围'}>
          {ggufInsp?.hasMtp
            ? '浏览器 .ninfer 直出尚未验证 MTP 张量导入，因此不生成缺头文件。下方本地构建计划会按第二步选择的 MTP/DFlash2 设置保留并校验组件。'
            : '浏览器 .ninfer 直出当前仅开放给 Qwen3.5 dense 0.8B、Q8_0、hidden_size=1024、24 层、完整内嵌 Qwen2 BPE 且无 MTP/DFlash2 张量的单文件 GGUF。其他来源仍可下载构建配置，在本地按配方生成 .ninfer。'}
        </Notice>
      )}
    </div>
  ) : null;

  return (
    <div className="shell">
      <AppHeader />
      <main className="workspace wizard-workspace">
        <section className="col">
          <Steps
            className="wizard-flow"
            current={stage}
            onChange={(next) => { if (!running && next <= stage) setStage(next); }}
            items={[
              { title: '选择模型', description: 'GGUF 或 HF 配置', icon: <span className="flow-number">1</span> },
              { title: '产出方式', description: '结构 · 显卡 · 自选产物', icon: <span className="flow-number">2</span> },
              { title: '越狱与确认', description: '可选权重编辑', icon: <span className="flow-number">3</span> },
              { title: '生成产出', description: '模型文件 / 配置 / 指导', icon: <span className="flow-number">4</span> },
            ]}
          />

          <Panel>
            {stage === 0 && (
              <>
                <StepHeader aiId="workflow.model" index={1} title="选择模型" note="上传完整 GGUF 直接转换；或上传 HF config.json 规划本地构建（.ninfer / AWQ / GPTQ，可含越狱）。" />
                <Upload.Dragger key={ggufUploadKey} className="model-upload" accept=".gguf" multiple showUploadList={false} disabled={running || reading}
                  beforeUpload={() => false}
                  onChange={(info) => {
                    const files = info.fileList.map((item) => item.originFileObj).filter((item): item is NonNullable<typeof item> => Boolean(item));
                    if (files.length) void onGgufFiles(files);
                  }}>
                  <p className="ant-upload-drag-icon"><CloudUploadOutlined /></p>
                  <p className="ant-upload-text">点击或拖入完整 GGUF 模型（可分多选）</p>
                  <p className="ant-upload-hint">单文件可在支持范围内浏览器转换；多分片用于识别并生成本地转换包 · 权重只在本机处理</p>
                </Upload.Dragger>
                <div style={{ marginTop: 12 }}>
                  <Upload accept=".json,application/json" multiple={false} showUploadList={false} disabled={running || reading}
                    beforeUpload={(f) => { void onHfFile(f); return false; }}>
                    <Button icon={<FileTextOutlined />} disabled={running || reading}>或上传 HF 元数据（config.json / safetensors index）</Button>
                  </Upload>
                  <p className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                    config.json 用于识别架构并规划本地构建与越狱；index.json 补充 total_size 用于体积估算。元数据不含权重。
                  </p>
                </div>
                {reading && <div style={{ marginTop: 18 }}><Spin size="small" /> <span className="muted">正在读取模型头部或元数据…</span></div>}
                {error && <div data-ai-id="diagnostic.conversion"><Notice tone="warn" title="识别提示">{error}</Notice></div>}
                {convInfo && (
                  <div className="facts">
                    <Fact label="架构" value={convInfo.architecture} />
                    <Fact label="来源编码" value={convInfo.sourceLabel} />
                    <Fact label="张量" value={String(convInfo.tensorCount)} />
                    <Fact label="文件大小" value={humanBytes(convInfo.inputBytes)} />
                    <Fact label="MTP" value={convInfo.hasMtp ? '检测到 · 保留' : '未检测到'} />
                    <Fact label="DFlash2" value={convInfo.hasDflash2 ? '检测到 · 保留' : '未检测到'} />
                  </div>
                )}
                {hfFacts && (
                  <div className="facts">
                    <Fact label="架构" value={hfFacts.architecture} />
                    <Fact label="结构" value={hfFacts.kind === 'moe' ? 'MoE' : hfFacts.kind === 'dense' ? 'Dense' : '未知'} />
                    <Fact label="精度" value={hfFacts.torchDtype ?? '未声明'} />
                    <Fact label="hidden_size" value={hfFacts.hiddenSize ? String(hfFacts.hiddenSize) : '未知'} />
                    <Fact label="源体积" value={hfTotalBytes ? humanBytes(hfTotalBytes) : '未提供'} />
                    <Fact label="量化方法" value={hfFacts.quantMethod ?? '无'} />
                  </div>
                )}
                {file && <p className="muted" style={{ marginTop: 14 }}>已选择：{file.name} · {humanBytes(file.size)} · 原始文件不会被修改{ggufShards.length > 1 ? ` · ${ggufShards.length} 个 GGUF 分片（首片用于识别）` : ''}</p>}
              </>
            )}

            {stage === 1 && (
              <>
                <StepHeader aiId="workflow.quantization" index={2} title="产出方式" note="按结构与显卡推荐默认引擎：Dense 优先 NInfer（无本地配方且浏览器可转时用 GGUF），MoE+RTX50→Basalt，其余 MoE→Strata GGUF；你最终选择什么就只产出什么。" />
                <RoutingPanel
                  detectedKind={detectedKind} kindOverride={kindOverride} onKindOverride={setKindOverride}
                  gpu={gpu} onGpu={setGpu} route={route} inputIsGguf={inputKind === 'gguf'} multiShard={ggufShards.length > 1}
                  browserAvailable={browserAvailable} guideAvailable={guideAvailable} hfActive={hfActive}
                  onModeChoice={setModeChoice} modeChoice={modeChoice} effectiveMode={effectiveMode} recommendedMode={recommendedMode}
                />
                {effectiveMode === 'browser' && convInfo && (
                  <>
                    <h3>量化目标</h3>
                    <Field label="目标编码" required tooltip="来源已是单一 Q4_0/Q5_0/Q8_0 时保持原编码（无需二次量化确认）；其他来源 Q2/Q3/Q4 推荐 Q4_0，其余推荐 Q5_0。需要更高保真时可手动选 Q8_0。">
                      <Select value={choice} onChange={setChoice} options={[
                        { value: 'auto', label: `自动推荐 · ${autoTarget}` },
                        { value: 'Q4_0', label: 'Q4_0 · 更小文件' },
                        { value: 'Q5_0', label: 'Q5_0 · 体积与精度折中' },
                        { value: 'Q8_0', label: 'Q8_0 · 保留更多精度' },
                      ]} />
                    </Field>
                    <Notice tone="info" title="实际目标与保留规则">
                      主权重转换为 {effectiveTarget}；嵌入、输出头、一维参数、MTP/DFlash2 保留原字节。Strata 使用标准 GGUF，下载后按其官方模型列表核对支持情况。
                    </Notice>
                  </>
                )}
                {effectiveMode === 'plan' && (
                  <>
                    <h3>本地构建选项</h3>
                    <Field label="量化配方" required tooltip="auto 按已提供来源与最低 bpw 策略选择；候选来自已验证配方注册表（NInfer + HF 原生 AWQ/GPTQ），不会扩大选择。">
                      <Select value={targetRecipe} onChange={(v) => {
                        setTargetRecipe(v);
                        if (v.startsWith('hf_') && jailbreak === 'heretic') { setJailbreak('none'); setJailbreakParams({}); }
                      }} options={[
                        { value: 'auto', label: '自动选择（按来源与 bpw 策略）' },
                        ...recipeCandidates.map((r) => ({
                          value: r.recipe,
                          label: `${r.label}${r.typicalBpw ? ` · ~${r.typicalBpw} bpw` : ''} · ${r.engine === 'gptqmodel' ? 'HF AWQ/GPTQ 检查点' : '.ninfer'}`,
                        })),
                      ]} />
                    </Field>
                    {companionKeys.length > 0 && (
                      <div className="companion-sources">
                        <h3>附加组件与来源</h3>
                        <p className="muted" style={{ fontSize: 12 }}>
                          用于 MTP、视觉、ngram/Engram 等配套权重。文件只在本机读取，不上传服务器；目录类来源可在下载配置中填写真实路径。
                        </p>
                        {companionKeys.map((source) => (
                          <Field key={source} label={`${SOURCE_LABELS[source] ?? source}（--source ${source}=）`}
                            required={neededSources.includes(source)} tooltip="选择配套文件；必填来源缺失时计划会给出警告与占位路径。">
                            <Upload accept=".gguf,.safetensors,.json,.trellis,.suh,.svh" multiple={false} showUploadList={false}
                              beforeUpload={(companion) => {
                                setCompanionFiles((previous) => ({ ...previous, [source]: companion }));
                                return false;
                              }}>
                              <Button icon={<FileTextOutlined />}>{companionFiles[source]?.name ?? '选择配套文件'}</Button>
                            </Upload>
                          </Field>
                        ))}
                      </div>
                    )}
                    <div data-ai-id="workflow.speculation">
                      <Field label="推测头（MTP / DFlash2）" tooltip="选择本地服务使用哪种已有推测头；不会训练新头。未检测到的组件不可选，HF 原生路线不支持推测解码。">
                        <Select value={hfActive ? 'none' : runtimeOpts.speculative} disabled={hfActive}
                          onChange={(v) => setRuntimeOpts((o) => ({ ...o, speculative: v }))}
                          options={[
                            { value: 'auto', label: '自动启用检测到的头（推荐）' },
                            { value: 'mtp', label: 'MTP', disabled: !mtpAvailable },
                            { value: 'dflash2', label: 'DFlash2', disabled: !dflash2Available },
                            { value: 'none', label: '关闭推测解码' },
                          ]} />
                      </Field>
                      <div className="chip-row" style={{ marginBottom: 12 }}>
                        <Chip tone={mtpAvailable ? 'ok' : 'default'}>{companionFiles.mtp ? 'MTP 来源已提供' : mtpDetected ? (mtpHintOnly ? 'MTP 配置声明 · 待本地核实' : 'MTP 已检测') : 'MTP 未检测'}</Chip>
                        <Chip tone={dflash2Available ? 'ok' : 'default'}>{companionFiles.dflash2 ? 'DFlash2 来源已提供' : dflashDetected ? 'DFlash2 已检测' : 'DFlash2 未检测'}</Chip>
                      </div>
                    </div>
                    {recipeCandidates.length === 0 && (
                      <Notice tone="warn" title="没有已验证配方">
                        当前架构/输入类型没有已验证的量化配方。计划会给出明确诊断与备选；不会伪造可用路线。
                      </Notice>
                    )}
                    {hfActive && (
                      <div data-ai-id="workflow.scope">
                        <Field label="分组大小（group_size）" tooltip="AWQ/GPTQ 量化分组；桌面版仅支持 32、64、128。">
                          <Select value={hfOpts.group_size} onChange={(v) => setHfOpts((o) => ({ ...o, group_size: v }))}
                            options={[32, 64, 128].map((v) => ({ value: v, label: `${v}` }))} />
                        </Field>
                        <Field label="推理后端" tooltip="GPTQModel 推理后端；auto 由引擎按硬件选择。">
                          <Select value={hfOpts.backend} onChange={(v) => setHfOpts((o) => ({ ...o, backend: v }))}
                            options={[{ value: 'auto', label: 'auto · 引擎自选' }, { value: 'torch', label: 'torch' }]} />
                        </Field>
                        <Field label="校准样本数（samples）" tooltip="1–4096；默认 128。未提供校准文本时本地自动下载 WikiText-2。">
                          <InputNumber style={{ width: '100%' }} min={1} max={4096} value={hfOpts.samples}
                            onChange={(v) => setHfOpts((o) => ({ ...o, samples: v ?? 128 }))} />
                        </Field>
                        <Field label="校准序列长度（sequence_length）" tooltip="32–4096；默认 512，不能超过模型声明的上下文上限。">
                          <InputNumber style={{ width: '100%' }} min={32} max={4096} value={hfOpts.sequence_length}
                            onChange={(v) => setHfOpts((o) => ({ ...o, sequence_length: v ?? 512 }))} />
                        </Field>
                        <Notice tone="info" title="HF 原生路线">
                          产物为 HF 原生 AWQ/GPTQ 检查点（不是 .ninfer），由独立 GPTQModel 引擎服务；不执行 MTP/DFlash2（推测解码已明确关闭，头随归档保留），需要 MTP 加速请改选 NInfer 配方。本地服务为单请求并发。首次运行自动准备 CUDA 13 环境（NVIDIA 驱动 580+）。
                        </Notice>
                      </div>
                    )}
                    <p className="muted" style={{ fontSize: 12 }}>
                      运行与服务参数只写入下载配置、在你本地运行 turboforge run-config 时生效；站点托管在云端、无 GPU，不运行推理或测试。默认值即可用，需要时展开调整。
                    </p>
                    <div data-ai-id="plan.technical">
                    <Collapse ghost size="small" style={{ marginBottom: 12 }} items={[{
                      key: 'runtime', label: <span className="muted">高级：本地运行与服务参数（可选）</span>, children: (
                        <>
                          <Field label="服务上下文" tooltip={`本地服务的最大上下文；GDN 桥接几何有上限（当前 ${planResult?.plan.serving?.context_ceiling ?? '按配方决定'}），超过会在诊断中提示。`}>
                            <InputNumber style={{ width: '100%' }} min={512} max={262144} step={512} value={runtimeOpts.max_context}
                              onChange={(v) => setRuntimeOpts((o) => ({ ...o, max_context: v ?? 32768 }))} />
                          </Field>
                          <Field label="最大并发" tooltip={hfActive ? 'HF 原生路线目前支持单请求并发。' : '本地服务并发请求数。'}>
                            <InputNumber style={{ width: '100%' }} min={1} max={64} value={hfActive ? 1 : runtimeOpts.max_concurrency} disabled={hfActive}
                              onChange={(v) => setRuntimeOpts((o) => ({ ...o, max_concurrency: v ?? 1 }))} />
                          </Field>
                          <Field label="服务端口" tooltip="本地 OpenAI 兼容服务端口。">
                            <InputNumber style={{ width: '100%' }} min={1} max={65535} value={runtimeOpts.port}
                              onChange={(v) => setRuntimeOpts((o) => ({ ...o, port: v ?? 8000 }))} />
                          </Field>
                          <Field label="转换设备" tooltip="CUDA 最快；CPU 路径存在但无实测计时，预计远慢于 CUDA。">
                            <Select value={device} onChange={setDevice} options={[
                              { value: 'cuda', label: 'CUDA（GPU）' }, { value: 'cpu', label: 'CPU · 无实测计时' }]} />
                          </Field>
                          <p className="muted" style={{ fontSize: 12 }}>
                            转换后冒烟验证在本地配置中默认启用（由你本机 GPU 执行）；站点不提供测试开关，也不在站内运行推理。
                          </p>
                        </>
                      ),
                    }]} />
                    </div>
                    {neededSources.filter((s) => !(inputKind === 'gguf' && s === 'gguf')).length > 0 && (
                      <Notice tone="warn" title="此配方需要额外来源文件">
                        {neededSources.filter((s) => !(inputKind === 'gguf' && s === 'gguf')).map((s) => `${SOURCE_LABELS[s] ?? s}（--source ${s}=）`).join('、')}。
                        下载配置中已用占位路径标出，运行前请替换为本机真实路径；配方不会合成这些权重。
                      </Notice>
                    )}
                    <Notice tone="info" title="路径在下载配置里填写">
                      网页不收集本机路径。下载的配置用占位符标出输入模型目录、输出目录与来源文件，运行前在 JSON 里替换为真实路径即可。
                    </Notice>
                  </>
                )}
                {effectiveMode === 'guide' && route && (
                  <Notice tone="info" title="Basalt 官方流程">
                    {route.requirements} {route.steps}
                  </Notice>
                )}
              </>
            )}

            {stage === 2 && (
              <>
                <StepHeader index={3} title="越狱与确认" note="越狱只改变本地构建产物；浏览器转换与 Basalt 指导不执行权重编辑。" />
                <JailbreakPanel
                  choices={hfActive ? CLIENT_META.choices.jailbreak.filter((c) => c.name !== 'heretic') : CLIENT_META.choices.jailbreak}
                  value={jailbreak} params={jailbreakParams}
                  onChange={(name) => { setJailbreak(name); setJailbreakParams({}); }}
                  onParam={(key, value) => setJailbreakParams((p) => ({ ...p, [key]: value }))}
                  active={effectiveMode === 'plan'}
                  inactiveReason={effectiveMode === 'browser'
                    ? '浏览器 GGUF 转换只做块量化，不执行越狱。改选「本地构建计划」即可把越狱步骤写入配置，由本地 CLI 执行。'
                    : 'Basalt 权重走其官方准备流程；越狱需在原始高精度 HF 权重上、官方转换之前于本地完成。'}
                  highPrecisionInput={highPrecisionInput}
                />
                {ggufInsp && (
                  <div className="chip-row" style={{ marginTop: 14 }}>
                    <Chip tone={ggufInsp.hasMtp ? 'ok' : 'default'}>{ggufInsp.hasMtp ? 'MTP 已检测 · 保留' : 'MTP 未检测'}</Chip>
                    <Chip tone={ggufInsp.hasDflash2 ? 'ok' : 'default'}>{ggufInsp.hasDflash2 ? 'DFlash2 已检测 · 保留' : 'DFlash2 未检测'}</Chip>
                    <Chip>不训练新推测头</Chip>
                  </div>
                )}
              </>
            )}

            {stage === 3 && (
              <>
                <StepHeader aiId="plan.download" index={4} title="生成产出" note={`${modeLabel} · ${effectiveMode === 'browser' ? `CPU 量化 → ${kind === 'moe' ? 'Strata ' : ''}GGUF ${effectiveTarget}` : effectiveMode === 'plan' ? (hfPlan ? 'GPTQModel → HF AWQ/GPTQ 检查点' : ninferEligible ? '浏览器直出 .ninfer + 本地构建配置' : 'NInfer → .ninfer（本地构建计划）') : route ? `${route.engineLabel} → ${route.outputFile}（官方流程）` : '未路由'}`} />
                {effectiveMode === 'browser' && (
                  <>
                    {produceBlock}
                    {!convInfo?.supported && (
                      <Notice tone="warn" title="浏览器转换不可用">{convInfo?.reason ?? '编码不支持'}。可改选本地构建计划下载配置。</Notice>
                    )}
                  </>
                )}
                {effectiveMode === 'plan' && (
                  <>
                    {ninferBlock}
                    <PlanPreview plan={planResult?.plan ?? null} capabilities={planResult?.capabilities ?? []} loading={false} error={null} />
                    {planResult && (
                      <Space wrap style={{ marginTop: 14 }}>
                        <Button type="primary" icon={<DownloadOutlined />} onClick={downloadLocalBundle}>下载本地转换包（配置 + 计划 + 一键脚本）</Button>
                        <Button icon={<DownloadOutlined />} onClick={downloadPlanArtifacts}>仅配置与计划文档</Button>
                      </Space>
                    )}
                    <Notice tone="info" title="本地执行">
                      下载后把配置中的占位路径替换为本机真实路径；使用本地转换包时可双击 <span className="mono">run-turboforge.bat</span>，单独配置则运行 <span className="mono">turboforge run-config &lt;配置文件名&gt;</span>。
                      {planResult?.plan.backend?.startsWith('hf_')
                        ? 'HF 原生路线会自动准备独立 GPTQModel + CUDA 13 环境，产物为 HF 原生 AWQ/GPTQ 检查点，由 GPTQModel 引擎服务。'
                        : ninferEligible
                        ? '上方可直接生成并下载真实 .ninfer；构建配置仍可用于本地重建、越狱或其他配方。'
                        : '.ninfer 在你的电脑产出，需要 NInfer 源码树与 torch；网页不执行 CUDA 转换。'}
                      {jailbreak !== 'none' ? `越狱（${jailbreak}）按计划门禁在本地执行。` : ''}
                    </Notice>
                    {effectiveMode === 'plan' && hfPlan ? (
                      <p className="muted" style={{ fontSize: 12 }}>
                        运行引擎：GPTQModel（HF 原生检查点） · <a href="https://pypi.org/project/gptqmodel/" target="_blank" rel="noreferrer">pypi.org/project/gptqmodel</a>。
                        turboforge run-config 会自动准备独立环境并验证 GPU 加载与生成；服务为单请求并发，不执行 MTP/DFlash2。
                      </p>
                    ) : (
                      <p className="muted" style={{ fontSize: 12 }}>
                        运行引擎：NInfer（ninfer-fusion-kvmem） · <a href={ENGINE_URLS.ninfer} target="_blank" rel="noreferrer">{ENGINE_URLS.ninfer}</a>。
                        按显卡选 sm_120a/89/86 预编译包；.ninfer 由本地 turboforge run-config 生成，网页不执行 CUDA 转换。
                      </p>
                    )}
                  </>
                )}
                {effectiveMode === 'guide' && route && (
                  <>
                    <Notice tone="warn" title=".basalt 不由本站生成">
                      Basalt 只支持 RTX 50（sm_120）与其已发布模型族，权重必须走官方准备流程。本站提供选型报告与指导，不伪造 .basalt 文件。
                    </Notice>
                    <Space wrap>
                      <Button type="primary" icon={<DownloadOutlined />} onClick={downloadRoutingReport}>下载选型报告</Button>
                      {inputKind === 'gguf' && <Button icon={<ReloadOutlined />} disabled={!browserAvailable} onClick={() => { setModeChoice('browser'); }}>改用浏览器 GGUF 转换</Button>}
                      <Button href={route.url} target="_blank" rel="noreferrer">Basalt 官方仓库</Button>
                    </Space>
                    <p className="muted" style={{ fontSize: 12, marginTop: 10 }}>{route.requirements} {route.steps}</p>
                  </>
                )}
              </>
            )}

            <div className="wizard-actions">
              <Button icon={<ArrowLeftOutlined />} disabled={stage === 0 || running} onClick={() => setStage((s) => Math.max(0, s - 1))}>上一步</Button>
              {stage < 3 && <Button type="primary" disabled={!canContinue || reading} onClick={() => setStage((s) => s + 1)}>下一步 <ArrowRightOutlined /></Button>}
              {stage === 3 && <Button icon={<ReloadOutlined />} disabled={running} onClick={() => void resetAll()}>重新开始</Button>}
            </div>
          </Panel>
        </section>

        <aside className="col wizard-aside">
          <Panel title="本次处理路线" icon={<RobotOutlined />}>
            {route ? (
              <>
                <div className="chip-row">
                  <Chip tone="ember">{kind === 'moe' ? 'MoE' : 'Dense'}</Chip>
                  <Chip>{gpuTier(gpu).label}</Chip>
                </div>
                <p style={{ margin: '10px 0 6px' }}>
                  {effectiveMode === 'browser'
                    ? <><strong>{kind === 'moe' ? 'Strata（标准 GGUF）' : '浏览器 CPU 量化'}</strong> → <span className="mono">GGUF {effectiveTarget}</span></>
                    : effectiveMode === 'plan'
                    ? (hfActive
                      ? <><strong>GPTQModel（HF 原生）</strong> → <span className="mono">HF AWQ/GPTQ 检查点</span></>
                      : <><strong>{ninferEligible ? '浏览器直出 NInfer v3' : 'NInfer（ninfer-fusion-kvmem）'}</strong> → <span className="mono">.ninfer</span></>)
                    : <><strong>{route.engineLabel}</strong> → <span className="mono">{route.outputFile}</span></>}
                </p>
                <p className="muted" style={{ fontSize: 12, margin: 0 }}>产出方式：{modeLabel}{jailbreak !== 'none' ? ` · 越狱 ${jailbreak}` : ''}</p>
              </>
            ) : <EmptyHint>选择模型并确认结构后，这里显示你选定的产出方式与产物。</EmptyHint>}
          </Panel>
          <Panel title="你的设备，你的模型">
            <p className="muted" style={{ fontSize: 13 }}>浏览器转换在独立线程用 CPU 分块处理权重；规划模式只读取元数据。模型不上传服务器，原文件不变，输出不在 Sites 保存。</p>
            <div className="chip-row"><Chip tone="ok">不上传权重</Chip><Chip tone="ok">不修改原文件</Chip><Chip>无 GPU 要求（浏览器转换）</Chip></div>
          </Panel>
          <div data-ai-id="guide.serving">
            <Panel title="下载后如何运行">
              <p className="muted" style={{ fontSize: 13 }}>
                GGUF 用 llama.cpp 等引擎；.ninfer 用 ninfer-fusion-kvmem；HF 原生 AWQ/GPTQ 检查点用 GPTQModel 引擎；.basalt 走 Basalt 官方流程；Strata 仅支持其列表内的 MoE。点右下角 AI 助手可查离线部署知识。
              </p>
            </Panel>
          </div>
        </aside>
      </main>
      <Button className="ai-launcher" type="primary" shape="circle" size="large" icon={<RobotOutlined />} aria-label="AI 助手" data-ai-id="assistant.connection" onClick={() => setAiOpen(true)} />
      <AssistantDrawer open={aiOpen} onClose={() => setAiOpen(false)} context={aiContext.join('\n')} />
    </div>
  );
}