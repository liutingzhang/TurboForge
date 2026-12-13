import { Radio, Select } from 'antd';
import Field from './Field';
import { Chip, Notice } from './ui';
import { ENGINE_URLS, GPU_TIERS, type EngineRoute, type ExecutionMode, type GpuTier, type ModelKind } from '../engine/routing';

interface Props {
  detectedKind: ModelKind;
  kindOverride: 'auto' | 'dense' | 'moe';
  onKindOverride: (v: 'auto' | 'dense' | 'moe') => void;
  gpu: GpuTier;
  onGpu: (v: GpuTier) => void;
  route: EngineRoute | null;
  inputIsGguf: boolean;
  multiShard: boolean;
  browserAvailable: boolean;
  guideAvailable: boolean;
  hfActive: boolean;
  onModeChoice: (v: ExecutionMode) => void;
  modeChoice: ExecutionMode | null;
  recommendedMode: ExecutionMode;
  effectiveMode: ExecutionMode;
}

const MODE_LABEL: Record<ExecutionMode, string> = {
  browser: '浏览器转换 · Strata / GGUF 模型文件',
  plan: '本地构建计划 · NInfer .ninfer / HF AWQ·GPTQ',
  guide: 'Basalt 官方流程 · .basalt 适配',
};

export default function RoutingPanel({
  detectedKind, kindOverride, onKindOverride, gpu, onGpu, route,
  inputIsGguf, multiShard, browserAvailable, guideAvailable, hfActive, onModeChoice, modeChoice, recommendedMode, effectiveMode,
}: Props) {
  const kind = kindOverride === 'auto' ? detectedKind : kindOverride;
  const browserBlockReason = !inputIsGguf ? '需上传完整 GGUF' : multiShard ? '多分片 GGUF 仅支持本地转换包' : '来源编码不在浏览器支持范围';
  return (
    <div data-ai-id="workflow.routing" data-ai-code="smart-routing">
      <h3>模型结构与显卡</h3>
      <Field label="模型结构" required tooltip="优先按专家张量与架构名自动识别；识别不了时请手动确认，不会替你猜。">
        <Select value={kindOverride} onChange={onKindOverride} options={[
          { value: 'auto', label: detectedKind === 'unknown' ? '自动识别 · 未能确认，请手动选择' : `自动识别 · ${detectedKind === 'moe' ? 'MoE 混合专家' : 'Dense 稠密'}` },
          { value: 'dense', label: 'Dense 稠密模型' },
          { value: 'moe', label: 'MoE 混合专家模型' },
        ]} />
      </Field>
      {kind === 'unknown' && (
        <Notice tone="warn" title="需要确认模型结构">
          当前输入无法自动判断 dense/MoE。请在上方手动选择；结构确认前不会给出配方与产物指导。
        </Notice>
      )}
      <Field label="你的显卡" tooltip="浏览器转换不使用 GPU。显卡代数由你自行声明，仅作本地构建（sm 预编译包）与 Basalt 兼容参考；浏览器无法探测本机 GPU。">
        <Select value={gpu} onChange={onGpu} options={GPU_TIERS.map((g) => ({ value: g.value, label: g.label, g }))}
          optionRender={(opt: any) => (
            <div className="opt">
              <span className="opt-name">{opt.data.g.label}</span>
              <span className="opt-meta">{opt.data.g.description}</span>
            </div>
          )} />
      </Field>
      <Field label="产出方式" required tooltip="推荐标记与选项顺序始终由路由决定，不随你的改选变化；下游量化、MTP 与最终产出只使用你选定的方式。">
        <Radio.Group value={effectiveMode} onChange={(e) => onModeChoice(e.target.value)}>
          {(['plan', 'browser', 'guide'] as ExecutionMode[])
            .sort((a, b) => Number(b === recommendedMode) - Number(a === recommendedMode))
            .map((mode) => (
              <Radio key={mode} value={mode} disabled={mode === 'browser' ? !browserAvailable : mode === 'guide' ? !guideAvailable : false}
                onClick={() => { if (mode === 'plan' || (mode === 'browser' && browserAvailable) || (mode === 'guide' && guideAvailable)) onModeChoice(mode); }}>
                {MODE_LABEL[mode]}{mode === recommendedMode && <Chip tone="ember">推荐</Chip>}
                {mode === 'browser' && !browserAvailable && <span className="muted">（{browserBlockReason}）</span>}
                {mode === 'guide' && !guideAvailable && <span className="muted">（需 MoE + RTX 50；官方模型列表需核对）</span>}
              </Radio>
            ))}
        </Radio.Group>
      </Field>
      {!modeChoice && recommendedMode === 'browser' && !browserAvailable && (
        <Notice tone="info" title="MoE 推荐 Strata GGUF，但当前没有可转换权重">
          {inputIsGguf
            ? multiShard
              ? '当前是多分片 GGUF。首片已用于架构识别，浏览器不拼接权重；请下载本地转换包，并保持全部分片在同一目录。'
              : '当前 GGUF 的编码不在浏览器转换支持范围。请换用受支持的完整 GGUF，或改选本地构建计划。'
            : 'HF config.json 只含元数据，不能在本站产出 GGUF。请上传完整 GGUF，或改选本地构建计划。'}
        </Notice>
      )}
      {modeChoice === 'guide' && !guideAvailable && (
        <Notice tone="warn" title="Basalt 指导暂不可用，你的选择已保留">
          当前模型结构/显卡组合不在 Basalt 适配范围（需 MoE + RTX 50 系），页面暂时按本地构建计划展示。调整上方结构或显卡后会自动恢复你选的 Basalt 指导，不会替你改选其他方式；具体模型能否使用 Basalt 仍需核对官方发布列表。
        </Notice>
      )}
      {effectiveMode === 'browser' && (
        <div className="route-card" data-ai-id="plan.route" data-ai-code="smart-routing">
          <div className="chip-row" style={{ marginBottom: 10 }}>
            <Chip tone="ember">{kind === 'moe' ? 'MoE' : 'Dense'}</Chip>
            <span>→</span>
            <Chip tone="ok">{kind === 'moe' ? 'Strata（标准 GGUF）' : 'GGUF（llama.cpp）'}</Chip>
            <span>→</span>
            <Chip mono>Q4_0 / Q5_0 / Q8_0</Chip>
          </div>
          <p style={{ margin: '0 0 8px' }}>转换在浏览器独立线程用你设备的 CPU 分块完成，不需要 GPU，模型不上传服务器。</p>
          <p className="muted" style={{ margin: '0 0 6px', fontSize: 12 }}>下载后用 llama.cpp 等支持该架构与编码的引擎运行；Strata 仅适用于其官方列表内的特定 MoE。</p>
          <p className="muted" style={{ margin: 0, fontSize: 12 }}>
            运行引擎参考：<a href="https://github.com/ggml-org/llama.cpp" target="_blank" rel="noreferrer">github.com/ggml-org/llama.cpp</a>
          </p>
        </div>
      )}
      {effectiveMode === 'plan' && (
        <div className="route-card" data-ai-id="plan.route" data-ai-code="smart-routing">
          <div className="chip-row" style={{ marginBottom: 10 }}>
            <Chip tone="ember">{kind === 'moe' ? 'MoE' : 'Dense'}</Chip>
            <span>→</span>
            <Chip tone="ok">{hfActive ? 'GPTQModel（HF 原生）' : 'NInfer（ninfer-fusion-kvmem）'}</Chip>
            <span>→</span>
            <Chip mono>{hfActive ? 'HF AWQ/GPTQ 检查点' : '.ninfer'}</Chip>
          </div>
          {hfActive ? (
            <>
              <p style={{ margin: '0 0 8px' }}>HF 原生 AWQ/GPTQ 路线：产物为 HF 原生检查点（不是 .ninfer），由独立 GPTQModel 引擎服务；本地运行自动准备 CUDA 13 环境。</p>
              <p className="muted" style={{ margin: 0, fontSize: 12 }}>
                引擎：<a href="https://pypi.org/project/gptqmodel/" target="_blank" rel="noreferrer">pypi.org/project/gptqmodel</a>
              </p>
            </>
          ) : (
            <>
              <p style={{ margin: '0 0 8px' }}>浏览器不能执行 CUDA 编译：本站生成可执行的本地构建配置（turboforge run-config），.ninfer 在你的电脑上产出；配合 ninfer-fusion-kvmem 可按显存把 KV 窗口放 GPU、其余放内存。</p>
              <p className="muted" style={{ margin: '0 0 6px', fontSize: 12 }}>GGUF、.ninfer 与 .basalt 不能靠改扩展名互换。</p>
              <p className="muted" style={{ margin: 0, fontSize: 12 }}>
                官方仓库：<a href={ENGINE_URLS.ninfer} target="_blank" rel="noreferrer">{ENGINE_URLS.ninfer}</a>
              </p>
            </>
          )}
        </div>
      )}
      {effectiveMode === 'guide' && route && (
        <div className="route-card" data-ai-id="plan.route" data-ai-code="smart-routing">
          <div className="chip-row" style={{ marginBottom: 10 }}>
            <Chip tone="ember">MoE</Chip>
            <span>→</span>
            <Chip tone="ok">{route.engineLabel}</Chip>
            <span>→</span>
            <Chip mono>{route.outputFile}</Chip>
          </div>
          <p style={{ margin: '0 0 8px' }}>{route.reason}</p>
          {route.notes.map((n, i) => <p key={i} className="muted" style={{ margin: '0 0 6px', fontSize: 12 }}>{n}</p>)}
          <p className="muted" style={{ margin: 0, fontSize: 12 }}>
            官方仓库：<a href={route.url} target="_blank" rel="noreferrer">{route.url}</a>
          </p>
        </div>
      )}
      {!inputIsGguf && effectiveMode === 'plan' && (
        <Notice tone="info" title="元数据规划模式">
          上传的是 HF 配置元数据，没有权重可在浏览器转换。本站生成本地构建计划（NInfer .ninfer 或 HF 原生 AWQ/GPTQ，含量化配方与越狱）；实际转换在你的电脑执行。
        </Notice>
      )}
      {effectiveMode === 'guide' && (
        <Notice tone="warn" title=".basalt 不由本站生成">
          Basalt 权重必须走其官方准备流程。你可以下载选型报告，或改选浏览器 GGUF 转换 / 本地 .ninfer 构建计划。
        </Notice>
      )}
    </div>
  );
}