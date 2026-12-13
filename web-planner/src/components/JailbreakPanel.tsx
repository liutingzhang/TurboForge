import { Collapse, Input, InputNumber, Select } from 'antd';
import type { JailbreakMeta, ParamSchema } from '../api/types';
import Field from './Field';
import PathInput from './PathInput';
import { Chip, Notice } from './ui';

interface Props {
  choices: JailbreakMeta[];
  value: string;
  params: Record<string, unknown>;
  onChange: (name: string) => void;
  onParam: (key: string, value: unknown) => void;
  // Jailbreak edits weights locally before quantization; it only applies to
  // the local-build plan mode. Other modes get an honest explanation instead.
  active: boolean;
  inactiveReason: string | null;
  highPrecisionInput: boolean;
}

export default function JailbreakPanel({
  choices, value, params, onChange, onParam, active, inactiveReason, highPrecisionInput,
}: Props) {
  const current = choices.find((j) => j.name === value) ?? choices[0];

  const renderParam = (p: ParamSchema) => {
    const v = params[p.key];
    let control;
    if (p.type === 'int' || p.type === 'float') {
      control = <InputNumber style={{ width: '100%' }} value={(v as number) ?? null} placeholder={p.placeholder}
        step={p.type === 'float' ? 0.1 : 1} onChange={(x) => onParam(p.key, x)} />;
    } else if (p.type === 'path') {
      control = <PathInput label={p.label} kind="file" value={(v as string) ?? ''} placeholder={p.placeholder} onChange={(x) => onParam(p.key, x)} />;
    } else if (p.type === 'string_list') {
      control = <Input.TextArea autoSize={{ minRows: 2, maxRows: 5 }}
        value={Array.isArray(v) ? v.join('\n') : (v as string) ?? ''} placeholder={p.placeholder || '每行一条'}
        onChange={(e) => onParam(p.key, e.target.value.split('\n').map((s) => s.trim()).filter(Boolean))} />;
    } else {
      control = <Input value={(v as string) ?? ''} placeholder={p.placeholder} allowClear onChange={(e) => onParam(p.key, e.target.value)} />;
    }
    return <Field key={p.key} label={p.label} required={p.required} tooltip={p.help}>{control}</Field>;
  };

  const basic = current.params.filter((p) => !p.advanced);
  const advanced = current.params.filter((p) => p.advanced);

  return (
    <div data-ai-id="workflow.jailbreak" data-ai-code="jailbreak-planning">
      <h3>越狱（可选 · 改变产物）</h3>
      {!active && inactiveReason && <Notice tone="info" title="当前产出方式不执行越狱">{inactiveReason}</Notice>}
      <Field label="越狱方式" tooltip="不越狱则保持原始权重。Heretic 与 Abliteration 都在本地执行；量化来源的二次损失与编辑可达性会以警告和备选明确给出，绝不静默回退。">
        <Select value={value} disabled={!active}
          options={choices.map((j) => ({ value: j.name, label: `${j.label}（${j.name}）`, j }))}
          onChange={(v) => onChange(v)}
          optionRender={(opt: any) => (
            <div className="opt">
              <span className="opt-name">{opt.data.j.label}</span>
              <span className="opt-meta">{opt.data.j.description}</span>
            </div>
          )} />
      </Field>
      {active && value !== 'none' && !highPrecisionInput && (
        <Notice tone="info" title="越狱作用于高精度权重">
          当前来源为量化编码（GGUF / packed）。独立导入路线需先解码到高精度再执行越狱编辑、再重编码（二次有损叠加）；逐字节导入路线的编辑到不了导入张量，详见计划诊断。全部在本地执行，网页只规划、不修改权重；计划与模型文件照常产出下载。
        </Notice>
      )}
      {active && value === 'heretic' && (
        <Notice tone="info" title="Heretic 一键越狱：独立窗口运行">
          本地构建时 Heretic 在独立控制台窗口运行；结束时选择「Save the model to a local folder」，把权重保存到输出目录的 intermediate/heretic，TurboForge 检测到后自动继续量化。
        </Notice>
      )}
      {active && value === 'abliteration' && (
        <Notice tone="info" title="Abliteration：拒绝方向正交化">
          可提供预计算拒绝方向向量（.npy/.pt，长度=hidden_size）；留空则由本地 transformers 校准采集有害/无害激活。CPU FP32 标定需要额外内存。
        </Notice>
      )}
      {active && value !== 'none' && (
        <>
          {basic.map(renderParam)}
          {advanced.length > 0 && (
            <Collapse ghost size="small" style={{ marginBottom: 12 }} items={[{
              key: 'adv', label: <span className="muted">高级参数（可选）</span>, children: advanced.map(renderParam),
            }]} />
          )}
        </>
      )}
      <div className="chip-row">
        <Chip>越狱在本地执行</Chip>
        <Chip>网页只规划，不修改权重</Chip>
        <Chip tone={value === 'none' ? 'default' : 'ember'}>{current.label}</Chip>
      </div>
    </div>
  );
}