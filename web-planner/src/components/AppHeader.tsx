import { Tooltip } from 'antd';

export default function AppHeader() {
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-glyph">TF</div>
        <div><div className="brand-name">TurboForge</div><div className="brand-tag">GGUF 转换 · .ninfer / AWQ / GPTQ 构建计划</div></div>
      </div>
      <div className="topbar-spacer" />
      <div className="env">
        <Tooltip title="dense/MoE 自动识别；显卡代数由你声明；产出方式自选：浏览器 GGUF、本地 .ninfer / HF AWQ·GPTQ 计划、Basalt 指导。"><span className="env-item"><span className="env-dot ok" />结构识别 · 产出自选</span></Tooltip>
        <span className="env-item"><span className="env-dot ok" />模型不上传</span>
        <span className="env-item">Q4_0 / Q5_0 / Q8_0 · 越狱规划</span>
      </div>
    </header>
  );
}
