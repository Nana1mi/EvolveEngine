# `wbv3-v32-seg10` 探索摘要（框架补丁上线后首轮运行）

- **导出时间**：2026-12-04 22:10（CST）
- **基线起点**：无缝继承 `wbv3-v32-seg8` 最终 Checkpoint `1862636accb1`（种子引擎 `df34644c83df`，历史 Confirmed Best `1.7814x`）及全部 10 个前序 Run 证据链。
- **本轮上线的新框架机制**（见 `milestones/notice-semantic-dedup-and-harness-guard-seg9.json`）：
  1. `candidate_submit` 运行时配置默认值/基础参数规范化与 Python AST 语义去重（语义重复候选返回 `409 semantic_duplicate_candidate`）；
  2. `harness_submit` 活跃文件防误删门禁（遗漏活跃文件返回 `409 harness_omitted_active_files`）+ `merge_with_active` / `deleted` / `replace_all` / `dry_run` 支持，以及 `harness_status` 活跃文件清单输出。
- **状态**：已放置 `pause-after-segment` 优雅暂停哨兵（导出时位于 Segment 11 收尾阶段），无框架异常或 Harness 丢失。
- **新注册候选（`candidates/`）**：
- `eaad285ac048`（parent `df34644c83df`, ord `488`）：修改/包含 11 个文件（含 `ee_instr.py`、`scheduler.py`、`ngram_worker.py` 等）
- `ade6c4fa16fc`（parent `df34644c83df`, ord `491`）：修改/包含 11 个文件（含 `ee_instr.py`、`scheduler.py`、`ngram_worker.py` 等）
- **导出内容**：`traces/segment-0000..0011.jsonl`、`rpc/rpc-segment-001..011.jsonl`、`milestones/`（提案、轨迹摘要与基础设施升级通知）、`candidates/`。
