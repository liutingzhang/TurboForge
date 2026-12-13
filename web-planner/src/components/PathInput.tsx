import { useRef } from 'react';
import { Button, Input, Space } from 'antd';
import { FolderOpenOutlined } from '@ant-design/icons';

interface Props {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  label: string;
  kind?: 'file' | 'directory' | 'model';
  // Optional: receive the picked File (used to parse an uploaded GGUF source).
  onFile?: (file: File) => void;
}

// Static-site replacement for the original server-backed PathInput. There is no
// backend file dialog in the browser, so the button opens a native file picker;
// the chosen file's name fills the text field (editable to a full local path
// for the downloaded config), and onFile receives the File when parsing is needed.
export default function PathInput({ value, onChange, placeholder, label, kind = 'directory', onFile }: Props) {
  const ref = useRef<HTMLInputElement>(null);
  const pick = () => ref.current?.click();
  const onPick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onChange(file.name);
      onFile?.(file);
    }
    e.target.value = '';
  };
  return (
    <>
      <input
        ref={ref}
        type="file"
        style={{ display: 'none' }}
        accept={kind === 'model' ? '.gguf,.json,application/json' : kind === 'file' ? '.gguf,.npy,.pt,.txt,.json' : undefined}
        {...(kind === 'directory' ? { webkitdirectory: '', directory: '' } : {})}
        onChange={onPick}
      />
      <Input data-ai-ignore value={value} aria-label={label} placeholder={placeholder} allowClear onChange={(e) => onChange(e.target.value)} />
      <Space className="path-actions">
        <Button size="small" icon={<FolderOpenOutlined />} onClick={pick}>
          {kind === 'directory' ? '选择文件夹' : '选择文件'}
        </Button>
        <span className="muted">
          {kind === 'directory'
            ? '选择文件夹，或手动填写本机目录路径（写入下载的配置）'
            : '选择文件，或手动填写本机文件路径（写入下载的配置）'}
        </span>
      </Space>
    </>
  );
}
