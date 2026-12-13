import { convertGguf, planGguf, type QuantTarget } from './ggufConversion.ts';

interface StartMessage {
  type: 'start'; file: File; target: QuantTarget; allowRequantization: boolean; storageKey: string;
}

let cancelled = false;
const MEMORY_LIMIT = 256 * 1024 * 1024;
const scope = globalThis as unknown as {
  onmessage: ((event: MessageEvent<StartMessage | { type: 'cancel' }>) => void) | null;
  postMessage: (message: unknown) => void;
};

scope.onmessage = (event) => {
  if (event.data.type === 'cancel') { cancelled = true; return; }
  void run(event.data);
};

async function run({ file, target, allowRequantization, storageKey }: StartMessage) {
  let directory: FileSystemDirectoryHandle | undefined;
  let stream: FileSystemWritableFileStream | undefined;
  let completed = false;
  cancelled = false;
  try {
    const plan = await planGguf(file, target, allowRequantization);
    const parts: BlobPart[] = [];
    let handle: FileSystemFileHandle | undefined;
    if (navigator.storage?.getDirectory) {
      const estimate = await navigator.storage.estimate();
      if (estimate.quota !== undefined && plan.outputBytes > estimate.quota - (estimate.usage ?? 0)) {
        throw new Error('浏览器可用临时磁盘空间不足，请释放空间或选择更小的模型。');
      }
      directory = await (await navigator.storage.getDirectory()).getDirectoryHandle('turboforge-transient', { create: true });
      handle = await directory.getFileHandle(storageKey, { create: true });
      stream = await handle.createWritable();
    } else if (plan.outputBytes > MEMORY_LIMIT) {
      throw new Error('此浏览器不支持大文件临时磁盘。请使用新版 Chrome / Edge；内存模式仅支持 256 MiB 以下输出。');
    }
    let lastProgress = 0;
    const result = await convertGguf(file, target, allowRequantization, async (bytes) => {
      if (cancelled) throw new DOMException('已取消转换', 'AbortError');
      if (stream) await stream.write(new Uint8Array(bytes));
      else parts.push(bytes.slice().buffer as ArrayBuffer);
    }, (progress) => {
      if (Date.now() - lastProgress > 120 || progress.completedBytes === progress.totalBytes) {
        scope.postMessage({ type: 'progress', ...progress });
        lastProgress = Date.now();
      }
    });
    if (cancelled) throw new DOMException('已取消转换', 'AbortError');
    await stream?.close();
    stream = undefined;
    const output = handle ? await handle.getFile() : new Blob(parts, { type: 'application/octet-stream' });
    if (output.size !== result.outputBytes) throw new Error('输出长度校验失败，未提供下载。');
    if (cancelled) throw new DOMException('已取消转换', 'AbortError');
    completed = true;
    scope.postMessage({ type: 'done', output, result, storageKey: handle ? storageKey : null });
  } catch (error) {
    await stream?.abort().catch(() => {});
    stream = undefined;
    if (directory) await directory.removeEntry(storageKey).catch(() => {});
    directory = undefined;
    scope.postMessage(cancelled ? { type: 'cancelled' } : {
      type: 'error', message: error instanceof Error ? error.message : '转换失败，未生成模型文件。',
    });
  } finally {
    if (!completed && directory) await directory.removeEntry(storageKey).catch(() => {});
  }
}
