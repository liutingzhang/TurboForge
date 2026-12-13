import { Button, Space } from 'antd';
import { DownloadOutlined } from '@ant-design/icons';
import { Notice } from './ui';
import { humanBytes } from '../utils/format';

interface Props {
  output: {
    url: string; name: string; bytes: number; kind: 'gguf' | 'ninfer';
    converted: number; preserved: number; objects?: number; parameters?: number;
  };
  onReset: () => void;
}

export default function DownloadPanel({ output, onReset }: Props) {
  const ninfer = output.kind === 'ninfer';
  return <>
    <Notice tone="ok" title="转换完成，可以下载模型">
      {ninfer
        ? `已写入 ${output.objects ?? 0} 个对象、${output.parameters ?? 0} 个参数；NInfer v3 容器长度已校验。`
        : `已转换 ${output.converted} 个张量，原样保留 ${output.preserved} 个张量；输出长度已校验。`}
      {ninfer
        ? '这是实际 NInfer v3 .ninfer 权重文件，不是配置或运行脚本；未执行 GPU 推理与质量评测。'
        : '这是实际 GGUF 权重文件，不是配置或运行脚本；未执行推理与质量评测。'}
    </Notice>
    <p className="mono path-wrap" data-ai-ignore>{output.name}</p>
    <p>文件大小：{humanBytes(output.bytes)}</p>
    <Space wrap>
      <Button type="primary" icon={<DownloadOutlined />} href={output.url} download={output.name}>下载模型 {ninfer ? '.ninfer' : '.gguf'}</Button>
      <Button onClick={onReset}>清空并转换另一个模型</Button>
      <Button onClick={() => window.dispatchEvent(new CustomEvent('tf:ask', { detail: { code: 'serving-overview' } }))}>下载后如何运行</Button>
    </Space>
    <p className="muted">请确认下载完成后再清空页面，清空将释放浏览器中的临时输出。原文件未被修改。</p>
  </>;
}
