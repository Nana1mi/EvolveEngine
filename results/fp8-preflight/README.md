# FP8 framework preflight

## Research registration

| Field | Pinned value |
| --- | --- |
| Public checkpoint | `XHToken/Spark-X2.6-1.7B-FP8` |
| Checkpoint revision | `6370856b715710e3439b98f1fc74afc457c9c92f` |
| Reference SGLang revision | `94602c9c2b7cbdb8efd5c52802dac6a1c180089e` |
| Registration template | [`objective-exploration-fp8.json`](../../experiments/spark26_gguf/level3/objective-exploration-fp8.json) |
| Scoring | `fp8-service-fixed-work-v1` with W4 common-decode throughput as the primary score and W1–W3 guardrails |
| Research mode | `offline_e0_only` |

These pins identify the public research target. The eventual run registration binds the exact source archive, deployment settings, frozen workloads, sampling cases and admission receipts by hash.

## Framework checks

- The independent build path protects qualified build records from live rebuilds. The Harness loader checks the load manifest and parent lineage. Recovery preserves checkpoint Memory and accounts for loaded Harness files.
- The FP8 source, deployment and scoring paths support the pinned safetensors model. The operator admission validates two independent cold E0 builds and six matched measurements under the registered workload. The timing observer uses the same inputs, output budgets and sampling settings on both arms. Output token fingerprints are recorded per arm.
- An earlier blank-H0 rehearsal exercised three guest containers and cross-run access denial. The registered mode starts from the original E0 with fresh Harness, Memory, History and Research. It disables open Research Broker access, external asset and dependency fetches, shared Worker asset caching and prior-run evidence inheritance.
- Transport recovery and Token accounting use the existing framework paths. No separate FP8 transport or ledger implementation was introduced.
- The delivery exporter checks timing and sampling receipts for the selected build, including paused continuous-run proposals. The added regression tests exercise stochastic output divergence and reject exports without a journaled final sampling pass.

## Regression result

On December 5, 2026, the Linux ARM64 `.216` node ran `python -m unittest discover -s tests -v` with `CUDA_VISIBLE_DEVICES=''`. The suite ran on clean extracts of `da087efd6e4b7162dc5f0a6319d6faf94fb3c2d5` and `0add09960a3c0f6897e3a97b97b32c8f14ee35f5`, which includes the revised FP8 system prompt. Both runs reported **579 discovered, 559 passed, 20 skipped, 0 failures**. The rerun verified the source archive SHA-256 on the test node. The disabled and unavailable integration fixtures are outside this CPU result.

## Hardware evidence and release gates

- The recorded FP8 timing smoke completed 40 streams. It exercised the observer and scoring path.
- A separate milestone sampling rehearsal returned a nominal pass. Its two raw arms each contain 8,192 sequences and have the same SHA-256. The identical records leave draw independence unresolved. The new verifier treats identical FP8 arms as insufficient evidence. The exact causes of the replicated observations and independent draws from the corrected path still need a hardware check.
- Before admitting a formal run, register its own two cold reference builds, six E0/E0 timing pairs and FP8 sampling cases. Check actual controller and Worker mounts, caches, credentials, egress, source visibility and blank H0 on that run. Production service acceptance requires its own authorized traffic and quality evidence.

The private Lab holds the original two-node research receipts, draft and attention implementations, and the detailed preflight records. Formal run evidence belongs in [`results/fp8-rsi/`](../fp8-rsi/).
