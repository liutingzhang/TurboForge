import { convertGgufToNinfer } from './ninferConversion.ts';

interface StartMessage { type: 'start'; file: File; storageKey: string }
let cancelled = false;
const scope = globalThis as unknown as {
  onmessage: ((event: MessageEvent<StartMessage | { type: 'cancel' }>) => void) | null;
  postMessage: (message: unknown) => void;
};

scope.onmessage = (event) => {
  if (event.data.type === 'cancel') { cancelled = true; return; }
  cancelled = false;
  void run(event.data);
};

async function run({ file, storageKey }: StartMessage) {
  let completed = false;
  try {
    let last = 0;
    const { output, result } = await convertGgufToNinfer(file, storageKey, (completedBytes, totalBytes) => {
      if (cancelled) throw new DOMException('已取消转换', 'AbortError');
      if (Date.now() - last > 120 || completedBytes === totalBytes) {
        scope.postMessage({ type: 'progress', phase: '写入 NInfer v3 容器', completedBytes, totalBytes });
        last = Date.now();
      }
    }, () => cancelled, (phase) => {
      scope.postMessage({ type: 'progress', phase, completedBytes: 0, totalBytes: 0 });
    });
    if (cancelled) throw new DOMException('已取消转换', 'AbortError');
    completed = true;
    scope.postMessage({ type: 'done', kind: 'ninfer', output, result, storageKey });
  } catch (error) {
    scope.postMessage(cancelled ? { type: 'cancelled' } : {
      type: 'error', message: error instanceof Error ? error.message : 'NInfer 转换失败，未生成模型文件。',
    });
  } finally {
    if (!completed && navigator.storage?.getDirectory) {
      const root = await (await navigator.storage.getDirectory()).getDirectoryHandle('turboforge-transient').catch(() => null);
      await root?.removeEntry(storageKey).catch(() => {});
    }
  }
}
