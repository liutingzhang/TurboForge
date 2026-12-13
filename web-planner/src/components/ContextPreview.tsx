import { Alert, Button, Checkbox, Collapse, Input, Space } from 'antd';
import { redact, type SelectionBlock } from '../utils/assistantContext';

export default function ContextPreview({ blocks, setBlocks, summary, includeSummary, setIncludeSummary, capturedAt, disabled }: {
  blocks: SelectionBlock[]; setBlocks: (blocks: SelectionBlock[]) => void; summary: string;
  includeSummary: boolean; setIncludeSummary: (value: boolean) => void; capturedAt: string; disabled: boolean;
}) {
  return <div className="ai-context">
    <Collapse size="small" items={[{ key: 'context', label: `发送内容预览 · ${blocks.length} 个选区`, children: <>
      {blocks.map((block, index) => <div key={`${block.id}-${index}`} className="ai-context-block">
        <Space><strong>{block.title}</strong><Button size="small" type="text" disabled={disabled} onClick={() => setBlocks(blocks.filter((_, i) => i !== index))}>移除</Button></Space>
        <Input.TextArea aria-label={`选区内容 ${index + 1}`} value={block.text} autoSize={{ minRows: 2, maxRows: 6 }} disabled={disabled}
          onChange={e => setBlocks(blocks.map((b, i) => i === index ? { ...b, text: e.target.value } : b))} />
      </div>)}
      <Checkbox checked={includeSummary} disabled={disabled} onChange={e => setIncludeSummary(e.target.checked)}>附带当前模型与计划摘要</Checkbox>
      {includeSummary && summary && <details><summary>页面摘要（辅助材料）</summary><pre>{redact(summary)}</pre></details>}
      {capturedAt && <small>选取于 {new Date(capturedAt).toLocaleTimeString()}；页面变化后请重新选取。</small>}
      <Alert type="info" showIcon message="发送问题、确认选区、勾选摘要和列出的相关知识。常见密钥与路径会脱敏，但不能识别所有敏感信息；请自行检查，可取消摘要或移除选区。" />
    </> }]} />
  </div>;
}