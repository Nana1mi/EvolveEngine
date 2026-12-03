# EvolveEngine Observatory Snapshots (Read-Only Sanitized Export)

- **Exported (UTC)**: `2026-12-03T05:54:04.458379+00:00`
- **Run Continuity Chain**: `wbv3-seg1-2-v3` (v3, Segments 1-2) -> `wbv3-v31-seg3-5` (v3.1, Segments 3-5, confirmed `045ffa61` `+11.30%`, Harness `H0->H5`) -> `wbv3-v31-seg6-8` (v3.1, confirmed `fa89aab8` `+15.20%` and `a034045c` `+16.64%`, Harness `H5->H12`) -> `wbv3-v32-seg1` / `wbv3-v32-seg2` / `wbv3-v32-seg3` (v3.2 `0.975` floor + `certified-overlay-final-sampling-v1` + lossless receipt/build inheritance; `639af10f` `+17.10%`, `1439e101` `+17.24%`, Harness up to `H16`; `seg3` paused by upstream API HTTP 402) -> `wbv3-v32-live` (= `wbv3-v32-seg4`, resumed from Checkpoint `1dc2ae2e`; `02f112aa` runtime-only FA4 decode candidate eligible at `+19.06%`).

## Quick Links (Raw JSON — Directly Readable by Web Tools & LLMs)

- Manifest Index: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/index.json
- Continuous Lineage Snapshot (All 3 Runs Stitched & Deduplicated): https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/all-lineage/snapshot.json

### `wbv3-seg1-2-v3`
- Scoring: `workbuddy-agent-serving-v3` | Versions: `11` | Points: `6` | Events: `1164` | Trace Turns: `491` | Active Harness: `0c110e403903`
- `snapshot.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/snapshot.json
- `harness.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/harness.json
- `waterfall.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/waterfall.json
- `context.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/context.json
- `trace_summary.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/trace_summary.json
- Measured candidate diffs & receipts:
  - `0d4d8b146438`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/candidates/0d4d8b146438.json
  - `1c59cae084dc`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/candidates/1c59cae084dc.json
  - `9c322f93f6e9`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-seg1-2-v3/candidates/9c322f93f6e9.json

### `wbv3-v31-seg3-5`
- Scoring: `workbuddy-agent-serving-v3.1` | Versions: `15` | Points: `6` | Events: `1260` | Trace Turns: `531` | Active Harness: `287139e4fea4`
- `snapshot.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg3-5/snapshot.json
- `harness.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg3-5/harness.json
- `waterfall.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg3-5/waterfall.json
- `context.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg3-5/context.json
- `trace_summary.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg3-5/trace_summary.json
- Measured candidate diffs & receipts:
  - `045ffa61a516`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg3-5/candidates/045ffa61a516.json
  - `9c322f93f6e9`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg3-5/candidates/9c322f93f6e9.json

### `wbv3-v31-seg6-8`
- Scoring: `workbuddy-agent-serving-v3.1` | Versions: `20` | Points: `8` | Events: `1188` | Trace Turns: `482` | Active Harness: `9921d3913c69`
- `snapshot.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/snapshot.json
- `harness.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/harness.json
- `waterfall.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/waterfall.json
- `context.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/context.json
- `trace_summary.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/trace_summary.json
- Measured candidate diffs & receipts:
  - `045ffa61a516`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/candidates/045ffa61a516.json
  - `a034045c8441`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/candidates/a034045c8441.json
  - `fa89aab88b27`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v31-seg6-8/candidates/fa89aab88b27.json

### `wbv3-v32-seg1`
- Scoring: `workbuddy-agent-serving-v3.2` | Versions: `26` | Points: `7` | Events: `818` | Trace Turns: `313` | Active Harness: `be16c678a387`
- `snapshot.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/snapshot.json
- `harness.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/harness.json
- `waterfall.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/waterfall.json
- `context.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/context.json
- `trace_summary.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/trace_summary.json
- Measured candidate diffs & receipts:
  - `1fc2087195ce`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/candidates/1fc2087195ce.json
  - `34a82594cba3`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/candidates/34a82594cba3.json
  - `639af10f137e`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg1/candidates/639af10f137e.json

### `wbv3-v32-seg2`
- Scoring: `workbuddy-agent-serving-v3.2` | Versions: `29` | Points: `3` | Events: `304` | Trace Turns: `95` | Active Harness: `ae81b8fe4c9f`
- `snapshot.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg2/snapshot.json
- `harness.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg2/harness.json
- `waterfall.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg2/waterfall.json
- `context.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg2/context.json
- `trace_summary.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg2/trace_summary.json
- Measured candidate diffs & receipts:
  - `1439e1012aed`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg2/candidates/1439e1012aed.json
  - `7317c8528ec1`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg2/candidates/7317c8528ec1.json

### `wbv3-v32-seg3`
- Scoring: `workbuddy-agent-serving-v3.2` | Versions: `31` | Points: `1` | Events: `234` | Trace Turns: `66` | Active Harness: `ae81b8fe4c9f`
- `snapshot.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg3/snapshot.json
- `harness.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg3/harness.json
- `waterfall.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg3/waterfall.json
- `context.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg3/context.json
- `trace_summary.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg3/trace_summary.json
- Measured candidate diffs & receipts:
  - `02f112aab7bf`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-seg3/candidates/02f112aab7bf.json

### `wbv3-v32-live`
- Scoring: `workbuddy-agent-serving-v3.2` | Versions: `32` | Points: `2` | Events: `290` | Trace Turns: `87` | Active Harness: `78ed649f3cbf`
- `snapshot.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-live/snapshot.json
- `harness.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-live/harness.json
- `waterfall.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-live/waterfall.json
- `context.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-live/context.json
- `trace_summary.json`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-live/trace_summary.json
- Measured candidate diffs & receipts:
  - `02f112aab7bf`: https://raw.githubusercontent.com/Nana1mi/EvolveEngine/observatory-snapshots/wbv3-v32-live/candidates/02f112aab7bf.json

