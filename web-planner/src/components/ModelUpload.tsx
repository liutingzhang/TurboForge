import { Upload } from 'antd';
import { InboxOutlined } from '@ant-design/icons';

interface Props {
  onFile: (file: File) => void;
  fileName?: string | null;
  disabled?: boolean;
}

export default function ModelUpload({ onFile, fileName, disabled }: Props) {
  return (
    <Upload.Dragger
      className="model-upload"
      accept=".gguf"
      showUploadList={false}
      disabled={disabled}
      beforeUpload={(file) => { onFile(file as unknown as File); return false; }}
    >
      <p className="ant-upload-drag-icon"><InboxOutlined /></p>
      <p className="ant-upload-text">拖入模型，或点击选择</p>
      <p className="ant-upload-hint">完整 .gguf 文件 · 本地读取 · 原文件不变</p>
      {fileName && <p className="upload-filename mono" data-ai-ignore>已选择：{fileName}</p>}
    </Upload.Dragger>
  );
}
