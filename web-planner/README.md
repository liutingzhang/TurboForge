# TurboForge — Web GUI

A polished, data-driven single-page GUI for the same build pipeline the CLI uses.
Built with a **unified UI library (Ant Design)** on **Vite + React + TypeScript**.

The frontend never hardcodes a choice: every dropdown, required/optional marker
and recipe detail comes from the backend's `GET /api/meta`, which is derived from
the same `registry.py` and `processors.py` the CLI uses. This is what keeps the
frontend and backend from drifting apart.

## Layout

```
web/
├── index.html
├── package.json
├── vite.config.ts        # dev proxy /api -> 127.0.0.1:8090; build -> dist/
├── tsconfig.json
└── src/
    ├── main.tsx          # ConfigProvider (zh_CN + forge theme) + AntApp
    ├── App.tsx           # orchestrator: auto-inspect, auto-plan, build polling
    ├── theme.ts          # Ant Design dark algorithm + forge palette tokens
    ├── styles.css        # layered background, cards, micro-interactions
    ├── api/
    │   ├── types.ts      # TS mirrors of the backend JSON contracts
    │   └── client.ts     # same-origin fetch wrappers
    ├── utils/format.ts   # bytes / bpw / metric formatting
    └── components/
        ├── AppHeader.tsx     # brand + live environment chips
        ├── Field.tsx         # label + Required/Optional tag + help tooltip
        ├── ConfigPanel.tsx   # rich selects, dynamic sources & jailbreak params
        ├── InspectionCard.tsx# architecture / precision / detected components
        ├── PlanPreview.tsx   # route steps, resources, diagnostics, capabilities
        ├── BuildPanel.tsx    # live progress, timeline, log, artifacts, reports
        └── ReportViewer.tsx  # honest performance / quality metric tables
```

## Develop

Two processes, one origin via the Vite proxy:

```bash
# terminal 1 — backend API (from the project root)
pip install flask
python -m turboforge.cli webui --port 8090

# terminal 2 — frontend dev server
cd web
npm install
npm run dev          # http://127.0.0.1:5173, /api proxied to 8090
```

## Build & serve (production)

```bash
cd web
npm install
npm run build        # type-checks then emits web/dist
```

Then `python -m turboforge.cli webui --port 8090` serves the built `web/dist`
**and** the API on the same origin — open http://127.0.0.1:8090. No CORS, no
separate frontend address. If `dist/` is missing the server shows a styled notice
with these build instructions; the API still works.

## Interaction model

A three-step conversion flow — **recognize → quantize/jailbreak → one-click convert** —
with no inference-framework tuning clutter (no optimization/speculative/device knobs):

- **No repeated clicking.** Typing an input path auto-inspects it (HF safetensors,
  NVFP4 layout, or GGUF header); any config change auto-replans (debounced). The route,
  compatibility, resources and risks stay live without pressing a "Plan" button.
  Typing a GGUF/NVFP4 path auto-routes it to `--source` and prompts for the original
  HF directory that stays `--model`.
- **Target quantization grouped by bits**: recommended default (auto, prefers Bonsai 2)
  / Bonsai 2 ternary (2 bit) / groupwise (BF16/FP16) / NVFP4 native import (4.25 bpw) /
  GGUF block import (width decided by the file). Only recipes compatible with the
  recognized input are shown.
- **Jailbreak is only none / heretic / abliteration.** Heretic is a one-click executor
  (separate console window; tagged Unavailable when heretic-llm is absent). Parameter fields
  appear per processor, with `direction_file` required for `abliteration` when
  `transformers` is absent. MTP / DFlash2 are auto-detected and carried — no selector.
- **One Convert button**, enabled only when the plan is executable, with a confirm
  dialog. Progress (jailbreak → convert → validate → benchmark) streams via the
  manifest history, a stage timeline and the live converter log.
- **Required vs optional is explicit** on every field. Source fields appear for
  the selected recipe's `extra_sources`.
- **Honest reports.** Metrics are tagged Measured / Configured / Refused / Not measured; an unrun
  measurement is never shown as a number.

## API surface (served by `turboforge.api`)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/meta` | choices, recipes, jailbreak param schemas, env, upstream, GPU, defaults |
| POST | `/api/inspect` | `{input_path}` → inspection + legal recipes |
| POST | `/api/plan` | `ForgeConfig` → `{plan, capabilities}` |
| POST | `/api/build` | `ForgeConfig` → `{build_id}` (background; 409 if one is running) |
| GET | `/api/build/<id>` | live status + manifest (history/artifacts/measurements) |
| GET | `/api/build/<id>/log` | converter log tail |
| GET | `/api/build/<id>/report?name=performance\|quality` | `{report}`; `report:null` (200) when not yet generated |