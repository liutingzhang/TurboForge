// Optional GPU conversion worker.
//
// Qoder Sites (static + Deno edge functions) has NO GPU and cannot run NInfer's
// CUDA quantization. To offer a true "upload → cloud convert → model download
// link" flow, the Sites frontend calls an external GPU worker that wraps the
// local TurboForge CLI (see server/gpu_worker.py). Set WORKER_URL to that
// worker's base URL (e.g. your GPU box or a rented GPU behind a tunnel). When
// empty, the UI honestly reports that model conversion needs a GPU worker and
// offers the plan/config download instead.

export const WORKER_URL: string = '';

export interface WorkerConvertRequest {
  // The uploaded model file is streamed to the worker; the plan config tells it
  // which recipe/sources to use.
  configJson: string;
}

export interface WorkerConvertResult {
  jobId: string;
  statusUrl: string;
  downloadUrl: string | null;
}

// POST the conversion job to the GPU worker. Throws when no worker is configured.
export async function startWorkerConvert(req: WorkerConvertRequest): Promise<WorkerConvertResult> {
  if (!WORKER_URL) throw new Error('未配置 GPU worker（WORKER_URL 为空）');
  const res = await fetch(`${WORKER_URL.replace(/\/$/, '')}/convert`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error(`worker 拒绝：HTTP ${res.status}`);
  return (await res.json()) as WorkerConvertResult;
}
