import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, App, Button, Drawer, Input, Space, Spin, Tabs, Tag } from 'antd';
import { SendOutlined, RobotOutlined, SelectOutlined } from '@ant-design/icons';
import { Notice } from './ui';
import HelpCenter from './HelpCenter';
import ContextPreview from './ContextPreview';
import { usePageSelection } from '../hooks/usePageSelection';
import { locateTopic, readable, redact, textSelection, validateSelections, type SelectionBlock } from '../utils/assistantContext';
import { searchHelp, type HelpEntry } from '../engine/knowledge';

interface Msg { role: 'user' | 'assistant'; text: string }

interface Props {
  open: boolean;
  onClose: () => void;
  context: string; // current plan summary, sent server-side with each question
}

// AI assistant. The browser NEVER sees any API key: it only posts the question +
// confirmed selections + plan context to the same-origin Sites Function.
export default function AssistantDrawer({ open, onClose, context }: Props) {
  const { message } = App.useApp();
  const [messages, setMessages] = useState<Msg[]>([]);
  const [draft, setDraft] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState('');
  const [tab, setTab] = useState('chat');
  const [helpId, setHelpId] = useState('');
  const [helpAttachment, setHelpAttachment] = useState<HelpEntry | null>(null);
  const [blocks, setBlocks] = useState<SelectionBlock[]>([]);
  const [capturedAt, setCapturedAt] = useState('');
  const [includeSummary, setIncludeSummary] = useState(true);
  const [selecting, setSelecting] = useState(false);
  const [configured, setConfigured] = useState<boolean | null>(null);
  const [healthError, setHealthError] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const relatedHelp = draft.trim() ? searchHelp(draft, '', 3).filter(entry => entry.id !== helpAttachment?.id) : [];
  const helpContext = (entry: HelpEntry) => `【知识库 · ${entry.title}】\n${entry.body}\n${(entry.links ?? []).map(link => `${link.label}：${link.url}`).join('\n')}`;

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, loading]);
  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setHealthError(false); setConfigured(null);
    fetch('/functions/v1/app/health', { signal: AbortSignal.timeout(10000) }).then(async response => {
      if (!response.ok) throw new Error('health_unavailable');
      const data = await response.json();
      if (!data || typeof data.configured !== 'boolean') throw new Error('health_unavailable');
      if (!cancelled) setConfigured(data.configured);
    }).catch(() => { if (!cancelled) setHealthError(true); });
    return () => { cancelled = true; };
  }, [open]);

  const addBlocks = useCallback((selected: SelectionBlock[]) => {
    const next = [...blocks, ...selected.filter(item => !blocks.some(old => old.id === item.id && old.text === item.text))];
    validateSelections(next);
    setBlocks(next); setCapturedAt(new Date().toISOString()); setSelecting(false); setTab('chat');
    setDraft(value => value || '请用简单的话解释这里，并告诉我下一步。');
  }, [blocks]);
  const selectionError = useCallback((value: string) => { message.info(value); }, [message]);
  const cancelSelection = useCallback(() => { setSelecting(false); }, []);
  const rectangle = usePageSelection(selecting, addBlocks, selectionError, cancelSelection);

  useEffect(() => {
    // rc-trigger closes Portal dropdowns on outside pointerdown. Capture before
    // its listener so an already opened list can be selected without changing it.
    const preserveDropdown = (event: PointerEvent) => {
      if (!(event.target instanceof Element) || !event.target.closest('.ai-launcher')) return;
      if (!Array.from(document.querySelectorAll('.ant-select-dropdown,.ant-dropdown')).some(readable)) return;
      event.preventDefault(); event.stopImmediatePropagation();
      setSelecting(true);
    };
    window.addEventListener('pointerdown', preserveDropdown, true);
    return () => window.removeEventListener('pointerdown', preserveDropdown, true);
  }, []);

  useEffect(() => {
    const ask = (event: Event) => {
      const value = (event as CustomEvent<SelectionBlock & { text?: string }>).detail;
      if (!value) return;
      if (value.code && !value.text) { setHelpId(value.code); setTab('help'); return; }
      try {
        if (value.id && value.text) {
          addBlocks([value]);
          if (value.code) { setHelpId(value.code); setTab('help'); }
        } else if (value.text) { setDraft(value.text); setTab('chat'); }
      } catch (err) { message.warning((err as Error).message); }
    };
    window.addEventListener('tf:ask', ask);
    return () => window.removeEventListener('tf:ask', ask);
  }, [addBlocks, message]);

  const selectPage = () => {
    try { const selected = textSelection(); if (selected) { addBlocks([selected]); return; } }
    catch (err) { message.warning((err as Error).message); return; }
    setSelecting(true);
  };

  const send = async () => {
    const question = draft.trim();
    if (!question || loading) return;
    try { validateSelections(blocks); } catch (err) { setError((err as Error).message); return; }
    setError(null); setLoading(true);
    setMessages((m) => [...m, { role: 'user', text: question }]);
    setDraft('');
    const parts: string[] = [];
    if (includeSummary && context) parts.push(context);
    for (const b of blocks) parts.push(`【选区 · ${b.title}】\n${redact(b.text)}`);
    if (helpAttachment) parts.push(helpContext(helpAttachment));
    for (const entry of relatedHelp) parts.push(helpContext(entry));
    try {
      const res = await fetch('/functions/v1/app/ai/explain', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ question: redact(question), context: redact(parts.join('\n\n')).slice(0, 24000) }),
        signal: AbortSignal.timeout(50000),
      });
      const raw = await res.text();
      let data: { answer?: unknown; error?: string; message?: string } = {};
      try { data = raw ? JSON.parse(raw) : {}; } catch { data = {}; }
      if (!res.ok || typeof data.answer !== 'string') {
        const msg = data.error === 'llm_not_configured'
          ? 'AI 尚未启用：站长需在 Sites Settings 配置服务端 Secret。请勿在聊天框输入密钥；离线帮助中心仍可使用。'
          : data.error === 'llm_access_denied' ? '密钥被上游拒绝（401/403），请在 Sites Settings 核对 TURBOFORGE_AI_API_KEY。'
          : data.error === 'llm_rate_limited' ? '上游限流（429），请稍后再试。'
          : data.error === 'llm_upstream_unreachable' ? '服务端连不上 LLM 上游，请核对 Sites Settings 的 TURBOFORGE_AI_BASE_URL。'
          : data.error === 'llm_timeout' ? 'AI 响应超时，请稍后重试。'
          : data.error === 'llm_bad_response' ? '上游未返回完整回答，请稍后重试。'
          : data.error === 'request_too_large' ? '问题或上下文过长，请缩短后重试。'
          : res.status === 401 || res.status === 403 ? '需要登录本站或获得访问权限后才能使用 AI。'
          : 'AI 服务暂不可用，请稍后重试。';
        setError(msg); setDraft(question);
        setMessages((m) => m.slice(0, -1));
      } else {
        setMessages((m) => [...m, { role: 'assistant', text: data.answer as string }]);
      }
    } catch {
      setError('AI 请求失败或超时，请检查网络后重试。'); setDraft(question);
      setMessages((m) => m.slice(0, -1));
    } finally { setLoading(false); }
  };

  const newConversation = () => {
    if (loading) return;
    setMessages([]); setBlocks([]); setCapturedAt(''); setHelpAttachment(null);
    setDraft(''); setError(null); setNotice(''); setTab('chat'); setHelpId('');
  };
  const askHelp = (entry: HelpEntry) => {
    setHelpAttachment(entry); setTab('chat');
    setDraft(`请结合我当前的情况解释：${entry.title}`);
  };
  const locate = (topic: string) => {
    if (!locateTopic(topic)) message.info('当前步骤未显示该区域，请先切换到相关步骤。');
  };

  return <>
    {selecting && <>
      <div className="ai-selection-toolbar" data-ai-ignore data-ai-selection-control>
        <span>点选区域，拖动可框选，Esc 取消；可滚动后重新选择。</span>
        <Button data-ai-selection-control onClick={cancelSelection}>取消选取</Button>
      </div>
      {rectangle && <div className="ai-selection-rectangle" data-ai-ignore style={{ left: rectangle.x, top: rectangle.y, width: rectangle.width, height: rectangle.height }} />}
    </>}
    <Drawer
      title={<Space><RobotOutlined /> AI 助手 · 解释计划与诊断
        <Tag color={configured ? 'green' : 'default'}>{healthError ? '服务不可达' : configured === null ? '检测中' : configured ? '已配置' : '未配置'}</Tag></Space>}
      placement="right" width={480} open={open && !selecting} onClose={onClose} mask={false} rootClassName="ai-drawer-root"
      extra={<Button size="small" disabled={loading} onClick={newConversation}>新开对话</Button>}
    >
      <div className="ai-drawer-content" data-ai-ignore>
        <Tabs activeKey={tab} onChange={setTab} items={[{ key: 'chat', label: '问 AI' }, { key: 'help', label: '帮助中心' }]} />
        {tab === 'help' ? <HelpCenter initialId={helpId} onAsk={askHelp} /> : <>
          <Notice tone="info" title="密钥不离开服务器">
            模型权重不会发送给 AI。提问与确认的选区经本站 Function 发给 AI 提供方，请勿包含敏感信息；LLM 密钥仅保存在 Sites 服务端。
          </Notice>
          {healthError && <Alert type="warning" showIcon message="AI 服务暂不可达，模型转换与离线帮助仍可使用。" />}
          {configured === false && <Alert type="info" showIcon message="服务端尚未配置密钥：请在 Sites Settings 以 Secret 名 TURBOFORGE_AI_API_KEY 录入；帮助中心离线可用。" />}
          {notice && <Alert type="info" message={notice} closable onClose={() => setNotice('')} />}
          {helpAttachment && <Notice tone="info" title={`已附带知识库条目：${helpAttachment.title}`}>
            <Button size="small" onClick={() => setHelpAttachment(null)}>移除附带</Button>
          </Notice>}
          {relatedHelp.length > 0 && <details className="ai-related-help"><summary>将附带 {relatedHelp.length} 条相关离线知识</summary>{relatedHelp.map(entry => <div key={entry.id}><strong>{entry.title}</strong><p className="ai-prose">{helpContext(entry)}</p></div>)}</details>}
          <ContextPreview blocks={blocks} setBlocks={value => { setBlocks(value); }} summary={context}
            includeSummary={includeSummary} setIncludeSummary={setIncludeSummary} capturedAt={capturedAt} disabled={loading} />
          <div className="ai-conversation">
            {messages.map((m, i) => (
              <div key={i} className={m.role === 'user' ? 'ai-question' : 'ai-answer'}>
                <div className="ai-prose">{m.text}</div>
              </div>
            ))}
            {loading && <Spin size="small" />}
            {error && <div className="ai-error">{error}</div>}
            <div ref={bottomRef} />
          </div>
          <div className="ai-composer">
            <Space wrap>
              <Button icon={<SelectOutlined />} onClick={selectPage} disabled={loading}>选取页面</Button>
              <Button size="small" disabled={loading} onClick={() => setDraft('当前问题为什么发生，我应该怎么处理？')}>为什么失败</Button>
              <Button size="small" disabled={loading} onClick={() => setDraft('根据当前状态，我下一步应该做什么？')}>下一步</Button>
              <Button size="small" disabled={loading} onClick={() => locate('errors')}>定位诊断</Button>
            </Space>
            <Input.TextArea
              autoSize={{ minRows: 2, maxRows: 5 }}
              value={draft}
              maxLength={4000}
              placeholder="例如：Q4_0 和 Q5_0 如何选择？为什么再次量化需要确认？"
              onChange={(e) => setDraft(e.target.value)}
              onPressEnter={(e) => { if (!e.shiftKey) { e.preventDefault(); send(); } }}
            />
            <div className="ai-composer-actions">
              <small>Enter 发送 · Shift+Enter 换行 · 将发给本站服务端 Function</small>
              <Button type="primary" icon={<SendOutlined />} loading={loading} onClick={send}>发送</Button>
            </div>
          </div>
        </>}
      </div>
    </Drawer>
  </>;
}