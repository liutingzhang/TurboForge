"""GPU conversion worker for the TurboForge Web Planner (reference implementation).

Qoder Sites has no GPU and cannot run NInfer's CUDA quantization. This FastAPI
service is the piece that DOES: it accepts an uploaded model + a planner config,
runs the local TurboForge CLI (`turboforge run-config`) on a machine that has an
NVIDIA GPU + NInfer source tree + torch, and serves the resulting artifact back
as a download link. The Sites frontend calls this via WORKER_URL.

Run on your GPU box (or a rented GPU):
    pip install fastapi uvicorn python-multipart
    uvicorn gpu_worker:app --host 0.0.0.0 --port 8787
Then expose it (tunnel / public IP / serverless GPU) and set the Sites frontend
WORKER_URL (web-planner/src/engine/worker.ts) to e.g. https://<host>:8787.

Security notes (read before exposing):
  * This executes a conversion with the privileges of the running user and writes
    to WORK_ROOT. Only expose it behind auth / a trusted network / a tunnel you control.
  * Uploads are stored under WORK_ROOT/uploads and artifacts under WORK_ROOT/jobs.
  * No path from the client is ever used directly; filenames are sanitized.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

WORK_ROOT = Path(os.environ.get("TURBOFORGE_WORKER_ROOT", "./worker-data")).resolve()
TURBOFORGE_CMD = os.environ.get("TURBOFORGE_CMD", "turboforge")  # console script on PATH
MAX_UPLOAD_BYTES = int(os.environ.get("TURBOFORGE_MAX_UPLOAD", str(64 * 1024**3)))

app = FastAPI(title="TurboForge GPU worker")

_SAFE = re.compile(r"[^A-Za-z0-9._-]")


def _safe(name: str) -> str:
    base = Path(name).name
    return _SAFE.sub("_", base)[:120] or "upload.bin"


@app.get("/health")
def health() -> dict:
    return {"ok": True, "work_root": str(WORK_ROOT)}


@app.post("/convert")
async def convert(
    config: str = Form(...),                 # planner-generated ForgeConfig JSON
    model: UploadFile = File(...),           # the uploaded model file (gguf / config.json / index)
):
    cfg = json.loads(config)
    job = uuid.uuid4().hex
    job_dir = WORK_ROOT / "jobs" / job
    up_dir = WORK_ROOT / "uploads" / job
    job_dir.mkdir(parents=True, exist_ok=True)
    up_dir.mkdir(parents=True, exist_ok=True)

    # Save the uploaded model under a sanitized name; point the config at it.
    fname = _safe(model.filename or "model.bin")
    dest = up_dir / fname
    size = 0
    with dest.open("wb") as fh:
        while chunk := await model.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                shutil.rmtree(up_dir, ignore_errors=True)
                raise HTTPException(413, "upload too large")
            fh.write(chunk)

    # The planner config references local paths; rewrite input_path to the saved upload.
    cfg["input_path"] = str(dest)
    cfg["output_dir"] = str(job_dir / "out")
    cfg_path = job_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Run the real conversion synchronously (a production service would queue this).
    proc = subprocess.run(
        [TURBOFORGE_CMD, "run-config", str(cfg_path)],
        capture_output=True, text=True, cwd=str(job_dir),
    )
    (job_dir / "convert.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise HTTPException(500, f"conversion failed; see log. tail={proc.stderr[-500:]}")

    # Locate the produced artifact (.ninfer or the output dir) to serve.
    out = job_dir / "out"
    artifacts = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".ninfer", ".gguf", ".json")]
    if not artifacts:
        raise HTTPException(500, "conversion produced no artifact")
    primary = max(artifacts, key=lambda p: p.stat().st_size)
    return {
        "jobId": job,
        "statusUrl": f"/status/{job}",
        "downloadUrl": f"/download/{job}/{primary.name}",
    }


@app.get("/status/{job}")
def status(job: str) -> dict:
    job_dir = WORK_ROOT / "jobs" / _safe(job)
    log = job_dir / "convert.log"
    out = job_dir / "out"
    return {
        "job": job,
        "finished": out.is_dir(),
        "log_tail": log.read_text(encoding="utf-8")[-2000:] if log.exists() else "",
    }


@app.get("/download/{job}/{name}")
def download(job: str, name: str) -> FileResponse:
    path = (WORK_ROOT / "jobs" / _safe(job) / "out" / _safe(name)).resolve()
    if not str(path).startswith(str(WORK_ROOT)) or not path.is_file():
        raise HTTPException(404, "artifact not found")
    return FileResponse(path, filename=path.name)
