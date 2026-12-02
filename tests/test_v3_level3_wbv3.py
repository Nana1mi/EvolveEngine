"""Unit tests for Level 3 WorkBuddy v3 (wbv3) architecture upgrades."""
from base64 import b64encode
from contextlib import nullcontext
import gzip
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from evolveengine.journal import Journal
from evolveengine.v3_harness import Lineage, Snapshot, canonical, digest
from evolveengine.v3_level3_artifacts import HarnessAssets
from evolveengine.v3_level3_assets import (
    SCHEMA as ASSET_SCHEMA,
    WorkerAssetStore,
    fetch_huggingface,
    fetch_pypi,
    inspect_and_validate_wheel,
    validate_candidate_bindings,
    wheel_tags_compatible,
)
from evolveengine.v3_level3_build import (
    BF16_REQUIRED_SOURCE,
    BuildLimits,
    NativeBuildBackend,
    _recipe,
)
from evolveengine.v3_level3_components import _commands, changed_components
from evolveengine.v3_level3_deploy import (
    BF16_WORKBUDDY_64K_V3,
    JIT_MIB,
    RUNTIME_ENV,
    runtime_container_args,
    runtime_env_for,
)
from evolveengine.v3_level3_diagnostic import DockerDiagnostic, ENGINEERING_MEMORY_MIB, MEMORY_MIB
from evolveengine.v3_level3_evidence import WORKBUDDY_V2_SCORE_RULE, _measure
from evolveengine.v3_level3_guest import _stage_reference_repos
from evolveengine.v3_level3_run import CORE, EMPTY, Run, WorkerResult, compare_dev, explore
from evolveengine import v3_level3_scoring as business
from evolveengine.v3_level3_source import SourceContract
from evolveengine.v3_level3_startup import (
    PATH as RUNTIME_PATH,
    apply as apply_startup,
    options as parse_startup,
    referenced_asset_aliases,
)
from evolveengine.v3_level3_upload import Upload
from evolveengine.v3_level3_web_research import WebResearch
from evolveengine.v3_level3_worker import _sanitize_build_log
from evolveengine.v3_level3_workload import profile_inputs, synthetic_profile_inputs
from evolveengine.v3_provider import MODEL, THINK, MaxLease, MeteredLimits


def _make_wheel_bytes(pkg_name: str, version: str, modules: dict[str, bytes], *, requires: list[str] = ()) -> bytes:
    dist_info = f'{pkg_name}-{version}.dist-info'
    buf = io.BytesIO()
    with ZipFile(buf, 'w', compression=ZIP_DEFLATED) as zf:
        for rel, content in modules.items():
            zf.writestr(rel, content)
        meta_lines = [
            'Metadata-Version: 2.1',
            f'Name: {pkg_name}',
            f'Version: {version}',
            *(f'Requires-Dist: {req}' for req in requires),
            '',
        ]
        zf.writestr(f'{dist_info}/METADATA', '\n'.join(meta_lines).encode('utf-8'))
        zf.writestr(f'{dist_info}/WHEEL', b'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
        zf.writestr(f'{dist_info}/RECORD', b'')
    return buf.getvalue()


def _make_targz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w') as tf:
            for name, content in files.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


class StartupAndDeployWbv3Tests(TestCase):
    def test_expanded_runtime_flags_and_asset_aliases(self):
        cfg = {
            'prefill-attention-backend': 'flashinfer',
            'decode-attention-backend': 'triton',
            'sampling-backend': 'flashinfer',
            'bf16-gemm-backend': 'cutlass',
            'cuda-graph-backend-decode': 'breakable',
            'cuda-graph-backend-prefill': 'disabled',
            'enable-torch-compile': True,
            'torch-compile-max-bs': 16,
            'enable-hicache': True,
            'hicache-ratio': 1.5,
            'hicache-write-policy': 'write_through',
            'hicache-io-backend': 'kernel',
            'hicache-mem-layout': 'page_first',
            'radix-cache': True,
            'radix-eviction-policy': 'lru',
            'prefill-decode-interval': 2,
            'schedule-policy': 'uniboost',
            'speculative-algorithm': 'CUSTOM_MY_SPEC',
            'speculative-draft-asset': 'draft_weights',
            'speculative-token-map-asset': 'tok_map/fr_map.safetensors',
            'speculative-num-draft-tokens': 6,
        }
        raw = canonical(cfg)
        parse_startup(raw)
        self.assertEqual(referenced_asset_aliases(raw), {'draft_weights', 'tok_map'})
        base = (
            '-m', 'sglang.launch_server', '--model-path', '/model', '--host', '127.0.0.1', '--port', '30000',
            '--dtype', 'bfloat16', '--kv-cache-dtype', 'bfloat16', '--tp-size', '1', '--pp-size', '1',
            '--context-length', '65536', '--attention-backend', 'triton', '--disable-radix-cache',
            '--cuda-graph-max-bs', '4', '--max-running-requests', '24', '--stream-interval', '1',
        )
        argv = apply_startup(base, raw)
        self.assertIn('--prefill-attention-backend', argv)
        self.assertEqual(argv[argv.index('--prefill-attention-backend') + 1], 'flashinfer')
        self.assertEqual(argv[argv.index('--decode-attention-backend') + 1], 'triton')
        self.assertIn('--enable-torch-compile', argv)
        self.assertIn('--enable-hierarchical-cache', argv)
        self.assertEqual(argv[argv.index('--speculative-draft-model-path') + 1], '/ee-assets/draft_weights')
        self.assertEqual(argv[argv.index('--speculative-token-map') + 1], '/ee-assets/tok_map/fr_map.safetensors')
        # Locked invariants remain intact
        self.assertEqual(argv[argv.index('--dtype') + 1], 'bfloat16')
        self.assertEqual(argv[argv.index('--kv-cache-dtype') + 1], 'bfloat16')
        self.assertEqual(argv[argv.index('--model-path') + 1], '/model')

    def test_locked_invariants_and_undeclared_asset_rejected(self):
        with self.assertRaises(ValueError):
            parse_startup(canonical({'hicache-storage-backend': 'mooncake'}))
        with self.assertRaises(ValueError):
            parse_startup(canonical({'kv-cache-dtype': 'fp8_e4m3'}))
        contract = SourceContract({'python/sglang/__init__.py': b''})
        with self.assertRaisesRegex(ValueError, 'undeclared candidate asset alias'):
            contract.from_args({
                'files': {RUNTIME_PATH: canonical({'speculative-draft-asset': 'missing_alias'}).decode()},
            })

    def test_jit_env_and_diagnostic_memory(self):
        self.assertEqual(JIT_MIB, 8192)
        for key in ('FLASHINFER_WORKSPACE_BASE', 'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
                    'CUPY_CACHE_DIR', 'NUMBA_CACHE_DIR', 'TVM_FFI_CACHE_DIR'):
            self.assertTrue(RUNTIME_ENV[key].startswith('/ee-jit/'))
        env_with_deps = runtime_env_for(SimpleNamespace(deps_dir=Path('/tmp/deps')))
        self.assertEqual(env_with_deps['PYTHONPATH'], '/ee-candidate:/opt/spark26-deps:/ee-deps')
        self.assertEqual(MEMORY_MIB, 8192)
        self.assertEqual(ENGINEERING_MEMORY_MIB, 32768)
        self.assertEqual(BF16_WORKBUDDY_64K_V3, 'bf16_workbuddy_64k_v3')


class BuildAndComponentWbv3Tests(TestCase):
    def test_build_args_pruned_and_bf16_required_source_drops_gguf(self):
        self.assertNotIn('python/sglang/kernels/aot/csrc/quantization/gguf/gguf_kernel.cu', BF16_REQUIRED_SOURCE)
        self.assertNotIn('python/sglang/srt/layers/quantization/gguf.py', BF16_REQUIRED_SOURCE)
        cmds, jobs = _recipe({'build_type': 'RelWithDebInfo', 'jobs': 8}, BuildLimits(cpus=12))
        self.assertEqual(jobs, 8)
        self.assertTrue(any('cmake.build-type=RelWithDebInfo' in part for part in cmds[0]))
        with self.assertRaises(ValueError):
            _recipe({'cuda_fast_math': True}, BuildLimits())

    def test_doc_notes_skip_rebuild_and_single_arch_skips_sm90(self):
        base_files = {
            'python/pyproject.toml': b'[project]\nname="sglang"\n',
            'python/setup.py': b'from setuptools import setup\nsetup()\n',
            'rust/Cargo.toml': b'[package]\nname="r"\n',
            'rust/Cargo.lock': b'',
            'python/sglang/kernels/aot/pyproject.toml': b'[project]\nname="sglang_kernel"\n',
            'python/sglang/kernels/aot/CMakeLists.txt': b'project(sgl_kernel)\n',
            'python/sglang/kernels/aot/include/helper.h': b'int f();\n',
            'python/sglang/kernels/aot/csrc/elementwise/act.cu': b'void k(){}\n',
            'python/sglang/srt/server.py': b'x = 1\n',
        }
        from evolveengine.v3_level3_build import BuildRequest, FileHash, SGLANG_ARCHIVE_SHA256, SGLANG_REVISION
        contract = SourceContract(base_files, provenance={'revision': SGLANG_REVISION, 'archive_sha256': SGLANG_ARCHIVE_SHA256})
        e0 = contract.from_args({'files': {}})
        e_note = contract.from_parent(e0, {'files': {'EE_NOTES.md': '# Scratch hypothesis\n'}})
        req0 = BuildRequest.from_contract(contract, e0)
        req_note = BuildRequest.from_contract(contract, e_note)
        srv_bytes = base_files['python/sglang/srt/server.py']
        dep_stub = SimpleNamespace(files=(FileHash('sglang/srt/server.py', digest(srv_bytes), len(srv_bytes), 0o644),))
        changes_note = changed_components(req_note, req0, contract, dep_stub)
        self.assertEqual(changes_note, {'EE_NOTES.md': 'doc'})
        self.assertEqual(_commands(changes_note, {}, single_arch_sm100=True), {})
        e_hdr = contract.from_parent(e0, {'files': {'python/sglang/kernels/aot/include/helper.h': 'int f2();\n'}})
        req_hdr = BuildRequest.from_contract(contract, e_hdr)
        changes_hdr = changed_components(req_hdr, req0, contract, dep_stub)
        self.assertEqual(changes_hdr, {'python/sglang/kernels/aot/include/helper.h': 'native'})
        plan = _commands(changes_hdr, {}, single_arch_sm100=True)
        self.assertIn('common_ops_sm100_build', plan['native'])
        self.assertNotIn('common_ops_sm90_build', plan['native'])
        self.assertNotIn('infllm_ops', plan['native'])

    def test_sanitize_build_log_scrubs_host_paths_and_extracts_error_summary(self):
        raw = (
            b'[1/4] Building CUDA object /var/tmp/ee-l3-secret-host/work/act.cu.o\n'
            b'/home/tier/private/foo.cu(42): error: identifier "bad_sym" is undefined\n'
        )
        sanitized, summary = _sanitize_build_log(raw)
        self.assertNotIn(b'/var/tmp/ee-l3', sanitized)
        self.assertNotIn(b'/home/tier', sanitized)
        self.assertIn('error: identifier "bad_sym" is undefined', summary)


class AssetsAndResearchWbv3Tests(TestCase):
    def test_wheel_tag_compatibility_and_pypi_fetch_validation(self):
        self.assertTrue(wheel_tags_compatible('einops-0.8.0-py3-none-any.whl')[0])
        self.assertTrue(wheel_tags_compatible(' regex-2024.11.6-cp312-cp312-manylinux_2_17_aarch64.whl'.strip())[0])
        self.assertFalse(wheel_tags_compatible('pkg-1.0.0-cp312-cp312-manylinux_2_17_x86_64.whl')[0])
        self.assertFalse(wheel_tags_compatible('pkg-1.0.0-cp311-cp311-manylinux_2_17_aarch64.whl')[0])

        bad_pth = _make_wheel_bytes('evilpkg', '0.1.0', {'evilpkg.pth': b'import os\n'})
        with self.assertRaisesRegex(ValueError, 'pth'):
            inspect_and_validate_wheel(bad_pth)

        good_whl = _make_wheel_bytes('my_helper_lib', '1.2.0', {'my_helper_lib/__init__.py': b'VAL = 42\n'},
                                     requires=['numpy>=1.24', 'custom_subdep>=0.3'])
        whl_sha = digest(good_whl)
        with TemporaryDirectory() as tmp:
            store = HarnessAssets(Path(tmp) / 'assets')
            with self.assertRaisesRegex(ValueError, 'protected core package'):
                fetch_pypi(store, 'torch', '2.14.1')

            meta_doc = {
                'info': {'version': '1.2.0', 'license': 'Apache-2.0'},
                'urls': [{
                    'packagetype': 'bdist_wheel',
                    'yanked': False,
                    'filename': 'my_helper_lib-1.2.0-py3-none-any.whl',
                    'url': 'https://files.pythonhosted.org/packages/my_helper_lib-1.2.0-py3-none-any.whl',
                    'size': len(good_whl),
                    'digests': {'sha256': whl_sha},
                }],
            }
            with patch('evolveengine.v3_level3_assets._https_get_bytes', return_value=canonical(meta_doc)), \
                 patch('evolveengine.v3_level3_assets._https_download_to_file',
                       side_effect=lambda _u, dst, _m, expected_sha256=None: (dst.write_bytes(good_whl), (expected_sha256, len(good_whl)))[1]):
                receipt = fetch_pypi(store, 'my-helper-lib', '1.2.0', preinstalled={'numpy': 'installed'})
            self.assertEqual(receipt['identity'], whl_sha)
            self.assertEqual(receipt['top_level_modules'], ['my_helper_lib'])
            self.assertEqual(receipt['uninstalled_dependencies_hint'], ['custom_subdep>=0.3'])

            # Materialize in WorkerAssetStore
            worker_store = WorkerAssetStore(Path(tmp) / 'worker-assets')
            worker_store.put_chunk(whl_sha, len(good_whl), 0, b64encode(good_whl).decode('ascii'), sidecar=receipt)
            deps_dir = worker_store.materialize_deps((whl_sha,))
            self.assertTrue((deps_dir / 'my_helper_lib' / '__init__.py').is_file())

    def test_hf_silent_host_cache_and_bundle_materialization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            host_cache = root / 'host-cache'
            host_cache.mkdir()
            cfg_bytes = b'{"architectures": ["DraftModel"]}\n'
            wt_bytes = b'GGUF\x03\x00\x00\x00mock-weights'
            cfg_sha, wt_sha = digest(cfg_bytes), digest(wt_bytes)
            (host_cache / cfg_sha).write_bytes(cfg_bytes)
            (host_cache / wt_sha).write_bytes(wt_bytes)
            commit_sha = 'a' * 40
            hf_index = {
                'repos': {
                    'org/test-drafter': {
                        'refs': {'main': commit_sha},
                        'commits': {
                            commit_sha: {
                                'license': 'apache-2.0',
                                'files': [
                                    {'path': 'config.json', 'size': len(cfg_bytes), 'sha256': cfg_sha},
                                    {'path': 'model.gguf', 'size': len(wt_bytes), 'sha256': wt_sha},
                                ],
                            }
                        },
                    }
                }
            }
            (host_cache / 'hf-index.json').write_bytes(canonical(hf_index))
            store = HarnessAssets(root / 'harness-assets')
            receipt = fetch_huggingface(store, 'org/test-drafter', 'main', host_cache=host_cache)
            self.assertEqual(receipt['kind'], 'hf_bundle')
            self.assertEqual(receipt['revision'], commit_sha)

            contract = SourceContract({'python/sglang/__init__.py': b''})
            cand = contract.from_args({
                'files': {RUNTIME_PATH: canonical({'speculative-algorithm': 'EAGLE', 'speculative-draft-asset': 'drafter'}).decode()},
                'assets': {'drafter': receipt['identity']},
            })
            bindings = validate_candidate_bindings(store.root, cand)
            self.assertEqual(len(bindings), 3)

            # WorkerAssetStore resolves constituent blobs directly from silent host_cache!
            worker_store = WorkerAssetStore(root / 'worker-assets', host_cache=host_cache)
            self.assertTrue(worker_store.has_blob(cfg_sha))
            self.assertTrue(worker_store.has_blob(wt_sha))
            manifest_bytes = (store.root / receipt['identity']).read_bytes()
            worker_store.put_chunk(receipt['identity'], len(manifest_bytes), 0,
                                   b64encode(manifest_bytes).decode('ascii'), sidecar=receipt)
            _, _, mounts = worker_store.resolve_for_engine(cand)
            self.assertEqual(len(mounts), 1)
            alias, bundle_id, mount_dir = mounts[0]
            self.assertEqual(alias, 'drafter')
            self.assertEqual(bundle_id, receipt['identity'])
            self.assertEqual((mount_dir / 'config.json').read_bytes(), cfg_bytes)
            self.assertEqual((mount_dir / 'model.gguf').read_bytes(), wt_bytes)

    def test_research_repo_and_paper_persistence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = HarnessAssets(root / 'assets')
            research = WebResearch(SimpleNamespace(), root / 'web-research')
            commit = 'b' * 40
            gh_tar = _make_targz({
                f'owner-repo-{commit}/csrc/kernel.cu': b'__global__ void k() {}\n',
                f'owner-repo-{commit}/README.md': b'# Kernel Repo\n',
            })
            with patch('evolveengine.v3_level3_web_research._direct_https_get', return_value=(gh_tar, 'application/gzip')):
                repo_receipt = research.repo('owner/repo', commit, artifact_store=assets)
            self.assertEqual(repo_receipt['file_count'], 2)
            guest_input = root / 'guest-input'
            guest_input.mkdir()
            _stage_reference_repos(assets.root, guest_input / 'refs')
            staged = guest_input / 'refs' / 'repos' / repo_receipt['slug'] / 'csrc' / 'kernel.cu'
            self.assertTrue(staged.is_file())

            arxiv_tar = _make_targz({
                'main.tex': b'\\documentclass{article}\\begin{document}Theorem 1: Speculative verify.\\end{document}',
                'main.bbl': b'\\bibitem{leviathan2023} Fast Inference from Transformers via Speculative Decoding.',
            })
            with patch('evolveengine.v3_level3_web_research._direct_https_get', return_value=(arxiv_tar, 'application/gzip')):
                paper = research.paper('2302.01318', format='tex')
            self.assertIn('2302.01318', paper['url'])
            self.assertIn('Theorem 1', paper['text'])
            self.assertIn('leviathan2023', paper['text'])
            reread = research.read(paper['identity'], offset=0)
            self.assertEqual(reread['identity'], paper['identity'])


class TimingProfilerAndScoringWbv3Tests(TestCase):
    def test_upload_supports_large_profile_and_synthetic_hot_prefix(self):
        seen = {}
        up = Upload(lambda op, args: (seen.update(op=op, args=args) or (200, {'ok': True})), objective=True)
        payload = {'engine': '0' * 64, 'scenes': ['W5'], 'inputs': {'W5': [[[1] * 1024 for _ in range(20)]]}}
        wire = json.dumps(payload).encode('utf-8')
        code, begun = up('upload_begin', {'size': len(wire), 'operation': 'develop_profile', 'sha256': digest(wire)})
        self.assertEqual(code, 200)
        up('upload_chunk', {'upload': begun['upload'], 'offset': 0, 'data': b64encode(wire).decode('ascii')})
        code, res = up('upload_finish', {'upload': begun['upload']})
        self.assertEqual((code, res, seen['op']), (200, {'ok': True}, 'develop_profile'))

        docs = [list(range(100, 9000)), list(range(9000, 18000))]
        scenes = {'W4': ((12288, 128),) * 6 + ((16384, 128),) * 2, 'W5': ((12288, 128),) * 20}
        prof = profile_inputs(docs, {'W5': scenes['W5'], 'G64K': ((64000, 64),)}, 1, 'f' * 64)
        self.assertEqual(len(prof['W5'][0]), 20)
        self.assertEqual(len(prof['G64K'][0][0]), 64000)
        syn = synthetic_profile_inputs(docs, scenes, 2, 'f' * 64, spec={'shared_prefix': True, 'prefix_tokens': 10240})
        # All 6 hot lanes of W4 share the exact 10240-token prefix across wave 0 and wave 1
        w4_prefix = syn['W4'][0][0][:10240]
        for wave in syn['W4']:
            for lane in range(6):
                self.assertEqual(wave[lane][:10240], w4_prefix)

    def test_multitoken_first_chunk_steady_tpot_w4_cold_single_token_and_wbv3_scoring(self):
        from evolveengine.v3_level3_evidence import file_sha256
        scenes_shape = {
            'W1': ((64, 32),),
            'W2': ((128, 32),),
            'W3': ((96, 32),) * 8,
            'W4': ((96, 32),) * 6 + ((128, 32),) * 2,
            'W5': ((96, 32),) * 20,
            'G64K': ((256, 32),),
        }

        def build_obs(root_dir: Path, *, chunk_p95_ms: float, p95_itl_ms: float, spec_proposed: int, speed_mult: float = 1.0):
            from evolveengine.v3_level3_evidence import SCHEMA as EV_SCHEMA
            waves_file = root_dir / 'waves.jsonl'
            binding = dict(
                schema=EV_SCHEMA, operation='develop_measure', engine='0' * 64, worker_id='w1',
                boot_id='b1', device_uuid='GPU-1', origin='hardware_collection', run_id='run-1',
                service_id='svc-1', start_ns=500_000_000, end_ns=9_000_000_000,
            )
            lines = [json.dumps(binding).encode('utf-8') + b'\n']
            req_seq = 0
            wave_base_ns = 1_000_000_000
            for scene, shape in scenes_shape.items():
                reqs = []
                for lane, (inp_len, out_cap) in enumerate(shape):
                    req_seq += 1
                    is_w4_cold = (scene == 'W4' and lane >= 6)
                    gen = 1 if is_w4_cold else 20
                    c1 = 1 if is_w4_cold else 3
                    c2 = None if is_w4_cold else 6
                    start_ns = wave_base_ns
                    first_ns = start_ns + 100_000_000
                    sec_ns = None if is_w4_cold else (first_ns + int(40_000_000 / speed_mult))
                    last_ns = first_ns if is_w4_cold else (first_ns + int(340_000_000 / speed_mult))
                    done_ns = last_ns + 2_000_000
                    r = dict(
                        rid=f'r-{req_seq}',
                        input=inp_len,
                        output=gen,
                        sha256=digest(f'out-{scene}-{lane}'.encode()),
                        input_sha256=digest(f'in-{scene}-{lane}'.encode()),
                        start_ns=start_ns,
                        first_ns=first_ns,
                        last_ns=last_ns,
                        done_ns=done_ns,
                        first_token_unambiguous=True,
                        first_chunk_tokens=c1,
                        stream_complete=True,
                        finish_reason='stop',
                        output_cap=out_cap,
                        cached_tokens=0 if (scene in ('W1', 'W2', 'G64K') or is_w4_cold) else 80,
                        p95_itl_ms=0.0 if is_w4_cold else p95_itl_ms,
                        chunk_p95_ms=0.0 if is_w4_cold else chunk_p95_ms,
                        chunk_p99_ms=0.0 if is_w4_cold else (chunk_p95_ms + 5.0),
                        reported_speculation=dict(
                            proposed=spec_proposed,
                            accepted=spec_proposed // 2,
                            verifies=0 if spec_proposed == 0 else max(1, spec_proposed // 4),
                        ),
                    )
                    if sec_ns is not None:
                        r['second_ns'] = sec_ns
                        r['second_chunk_tokens'] = c2
                    reqs.append(r)
                lines.append(json.dumps({'scene': scene, 'index': 0, 'timed': True, 'requests': reqs}).encode('utf-8') + b'\n')
                wave_base_ns += 1_000_000_000
            waves_file.write_bytes(b''.join(lines))
            input_hashes = {
                scene: [[digest(f'in-{scene}-{lane}'.encode()) for lane in range(len(shape))]]
                for scene, shape in scenes_shape.items()
            }
            row = dict(
                **binding,
                workload_sha256='b' * 64,
                clock='external_client_monotonic',
                timing_mode='natural_eos',
                chat_corpus_sha256='c' * 64,
                pair_index=1,
            )
            policy_stub = SimpleNamespace(
                measure_workload_sha256='b' * 64,
                scenes=scenes_shape,
                warm_waves=0,
                timed_waves=1,
                scene_warm_waves=None,
                scene_timed_waves=None,
                w3_timed_waves=None,
                natural_eos=True,
                chat_corpus_sha256='c' * 64,
                measure_input_hashes=input_hashes,
                measure_input_lengths=None,
                measure_pair=1,
                replay_protocol=None,
                score_rule=WORKBUDDY_V2_SCORE_RULE,
                workbuddy_sla=True,
                workbuddy_v2=True,
            )
            return _measure(row, policy_stub, waves_file)

        with TemporaryDirectory() as tmp:
            e0_dir = Path(tmp) / 'e0'
            cand_dir = Path(tmp) / 'cand'
            e0_dir.mkdir(); cand_dir.mkdir()
            checked_e0 = build_obs(e0_dir, chunk_p95_ms=25.0, p95_itl_ms=25.0, spec_proposed=0, speed_mult=1.0)
            checked_cand = build_obs(cand_dir, chunk_p95_ms=52.0, p95_itl_ms=82.6, spec_proposed=40, speed_mult=1.8)

        # Exact ordinary TPOT on W1 uses (last - first) / (20 - 3 = 17); exact Steady TPOT on W3/W5 uses (last - sec) / (20 - 6 = 14)!
        self.assertAlmostEqual(checked_e0['scenes']['W1']['tpot_ms'], 340.0 / 17.0, places=5)
        self.assertAlmostEqual(checked_e0['scenes']['W3']['tpot_ms'], 300.0 / 14.0, places=5)
        self.assertAlmostEqual(checked_e0['scenes']['W5']['tpot_ms'], 300.0 / 14.0, places=5)
        # W4 cold lanes (6..7) had output=1 -> concurrent_requests tpot_ms=[..., None, None] accepted cleanly!
        self.assertEqual([c['tpot_ms'] for c in checked_e0['concurrent_requests'][6:]], [None, None])

        auth = {'method': 'independent_same_engine_replay', 'status': 'verified', 'replay_receipt': '9' * 64}
        r_e0 = WorkerResult('0' * 64, 'develop_measure', 'observed', 100, '1' * 64, '2' * 64,
                            dict(checked_e0, measurement_pair=1, measurement_inputs_sha256='3' * 64, output_authentication=auth))
        r_cand = WorkerResult('5' * 64, 'develop_measure', 'observed', 100, '6' * 64, '7' * 64,
                              dict(checked_cand, measurement_pair=1, measurement_inputs_sha256='3' * 64, output_authentication=auth))
        comp_v3 = compare_dev(r_e0, r_cand, scoring_version=business.WORKBUDDY_V3_VERSION)
        self.assertIn('chunk_p95', comp_v3['guardrail_ratios'])
        self.assertNotIn('p95_itl', comp_v3['guardrail_ratios'])
        self.assertAlmostEqual(comp_v3['candidate_chunk_p95_ms'], 52.0)

        pol_v3 = business.natural_policy(
            'a' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            version=business.WORKBUDDY_V3_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.05),
        )
        self.assertAlmostEqual(pol_v3['guardrail_floors']['chunk_p95'], 0.35)
        self.assertEqual(pol_v3['chunk_p95_ceiling_ms'], 120.0)


class PromptNonSpoilerAndRecoveryWbv3Tests(TestCase):
    def test_wbv3_prompt_and_facts_contain_zero_dspark_spoilers(self):
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import launch_live
        cfg = json.loads((l3_dir / 'objective-exploration-bf16-workbuddy-v3.json').read_bytes())
        cfg['registered_scoring'] = business.natural_policy(
            'a' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            version=business.WORKBUDDY_V3_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.05),
        )
        prompt = launch_live.system_for(cfg)
        self.assertNotIn('dspark', prompt.lower())
        self.assertNotIn('weight-free ngram speculative options', prompt.lower())
        self.assertIn('research_repo', prompt)
        self.assertIn('research_paper', prompt)
        self.assertIn('asset_fetch', prompt)
        self.assertIn('chunk_p95', prompt)

    def test_sse_eof_recovery_preserves_candidates_and_harness_drafts_without_promoting_unverified(self):
        source = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
        e0 = source.from_args({'files': {}})
        runtime = dict(pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
                       base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2')
        pol_v3 = business.natural_policy(
            'a' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            version=business.WORKBUDDY_V3_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.05),
        )
        proofs = dict(isolated_state_removed=True, socket_removed=True, unchanged_install=True,
                      relay_settled=True, pi_reader_settled=True)

        def make_obs(pair_idx=0):
            srow = {s: dict(dev_score=50.0, w4_hot_decode_tps=48.0, w4_cold_ttft_ms=200.0, w4_cold_e2e_ms=220.0,
                            chunk_p95_ms=25.0, p95_itl_ms=25.0, unfinished_count=0)
                    for s in business.WORKBUDDY_V2_REPLAY_SCENES}
            outs = {s: {'f' * 64: {'sha256': 'e' * 64, 'tokens': 32, 'finish_reason': 'stop'}}
                    for s in business.WORKBUDDY_V2_REPLAY_SCENES}
            return dict(
                timing_mode='natural_eos',
                timing_workload_sha256='b' * 64,
                chat_corpus_sha256='c' * 64,
                measurement_pair=pair_idx,
                measurement_inputs_sha256='1' * 64,
                timed_outputs_sha256='2' * 64,
                scenes=srow,
                guardrails={'G64K': {'ttft_ms': 2000.0, 'decode_tokens_per_s': 33.0, 'unfinished_count': 0}},
                timed_request_outputs=outs,
                output_authentication={'method': 'independent_same_engine_replay', 'status': 'verified', 'replay_receipt': '9' * 64},
            )

        class StubWorker:
            verify = staticmethod(lambda _: True)
            def __call__(self, op, engine, build, cap):
                if op == 'develop_build':
                    return WorkerResult(engine.digest, op, 'built', 1, None, digest(f'b-{engine.digest}'.encode()), {'build_mode': 'independent_cold'})
                return WorkerResult(engine.digest, op, 'valid', 1, build.evidence, digest(f'q-{engine.digest}'.encode()), {'weight_observation': True})
            def measure(self, engine, build, cap, pair):
                return WorkerResult(engine.digest, 'develop_measure', 'observed', 1, build.evidence,
                                    digest(f'm-{engine.digest}-{pair}'.encode()), make_obs(pair))

        seen_segments = []
        submitted_ids = []
        draft_harness_ids = []

        def launcher(engine, snapshot, prompt, gate, *, draft=None, **_):
            seen_segments.append((engine.digest, draft.digest if draft else None))
            if len(seen_segments) == 1:
                # Submit Python syntax check, two unverified candidates (chained), and an unactivated Harness draft
                st_syn, body_syn = gate.dispatch('/rpc/python_syntax_check',
                                                 canonical({'files': {'bad.py': 'def broken(:\n'}}), None)[::2]
                self.assertEqual(st_syn, 200)
                self.assertFalse(json.loads(body_syn)['ok'])

                st1, b1 = gate.dispatch('/rpc/candidate_submit',
                                        canonical({'files': {'python/sglang/srt/engine.py': 'engine = 1\n'}}), None)[::2]
                c1 = json.loads(b1)['engine']
                st2, b2 = gate.dispatch('/rpc/candidate_submit',
                                        canonical({'parent': c1, 'files': {'python/sglang/srt/engine.py': 'engine = 2\n'}}), None)[::2]
                c2 = json.loads(b2)['engine']
                submitted_ids.extend([c1, c2])

                load = dict(EMPTY, memory=['memory/notes.md'])
                sth, bh = gate.dispatch('/rpc/harness_submit',
                                        canonical({'files': {'memory/notes.md': 'draft hypothesis\n'}, 'load': load}), None)[::2]
                self.assertEqual(sth, 200)
                draft_harness_ids.append(json.loads(bh)['version'])

                # Trigger SSE EOF stream drop!
                req = canonical(dict(model=MODEL, stream=True, thinking=THINK, reasoning_effort='max',
                                     max_tokens=128, messages=[dict(role='user', content='hi')]))
                gate.dispatch('/v1/chat/completions', req, f'Bearer {gate.token}')
                return dict(proofs, pi_exit=0, pi_errors=1)

            # Segment 2 after SSE recovery: verify facts & pause cleanly
            st_f, bf = gate.dispatch('/rpc/facts', b'{}', None)[::2]
            self.assertEqual(st_f, 200)
            facts = json.loads(bf)
            self.assertNotIn('dspark', bf.decode('utf-8').lower())
            reg_ids = [r['engine'] for r in facts['registered_candidates']]
            for cid in submitted_ids:
                self.assertIn(cid, reg_ids)
            self.assertIn(draft_harness_ids[0], facts['harness_versions'])
            return dict(proofs, pi_exit=1)

        partial = b'data: {"model":"deepseek-flash","system_fingerprint":"locked","choices":[{"delta":{"content":"cut"}}]}\n\n'
        def lease_factory(limits, segment, fragments):
            if segment == 1:
                return MaxLease(limits, lambda *_: nullcontext(partial.splitlines(keepends=True)), fingerprint='locked')
            return SimpleNamespace(rows=[], rejections=[], latest_rejection=None, spent_input=0, spent_output=0)

        with TemporaryDirectory() as tmp, patch('evolveengine.v3_level3_run.sleep') as backoff:
            run_dir = Path(tmp) / 'run'
            res = explore(
                run_dir, source, StubWorker(), launcher, lease_factory, runtime, 'prompt',
                MeteredLimits(None, None, None, None, 393216), node_ms=None, calls=None,
                reservations=dict.fromkeys(CORE, 100), bootstrap_measure=True, paired_timing=True,
                scoring=pol_v3, continuous=True, consecutive_failure_limit=6,
            )
            backoff.assert_called_once_with(5)
            # Segment 2 kept verified E0 as base engine (did NOT auto-accept unverified c2!) and mounted c2 as draft WIP!
            self.assertEqual(seen_segments[1][0], e0.digest)
            self.assertEqual(seen_segments[1][1], submitted_ids[-1])
            latest_name = (run_dir / 'checkpoint-exports' / 'latest').read_text(encoding='ascii').strip()
            exported = json.loads((run_dir / 'checkpoint-exports' / latest_name).read_bytes())
            self.assertEqual(exported['engine_id'], e0.digest)
            exported_cands = {item['engine'] for item in exported['registered_engines']}
            self.assertTrue(set(submitted_ids) <= exported_cands)
            exported_h = {item['version'] for item in exported['harness_versions']}
            self.assertIn(draft_harness_ids[0], exported_h)
            self.assertEqual(res['stop_cause'], 'runtime_failure')

    def test_bf16_controls_spec_fault_builds_from_local_archive_if_available(self):
        archive = Path(r'C:\Users\rog\AppData\Local\EvolveEngine\l3-live-next-KRFcIfCy\sglang.tar.gz')
        if not archive.is_file():
            self.skipTest('local sglang.tar.gz not present')
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import bf16_controls
        contract = SourceContract.acquire_spark26_bf16_e0(archive)
        variants = bf16_controls.make(contract, include_long_ctx=True, include_spec_fault=True)
        self.assertIn('spec_fault', variants)
        edits = dict(variants['spec_fault'].edits)
        self.assertIn('python/sglang/srt/speculative/target_verify.py', edits)
        self.assertIn(RUNTIME_PATH, edits)

    def test_sanitize_build_log_preserves_error_under_ptxas_spam(self):
        from evolveengine.v3_level3_worker import _sanitize_build_log
        spam = ('ptxas warning: advisory .multicast::cluster on line 1234\n' * 1500).encode('utf-8')
        raw = b'/var/tmp/ee-l3-secret/src/foo.cu(42): error: #error "MY_CUDA_BUG"\n' + spam + b'ninja: build stopped: subcommand failed.\n'
        log_bytes, summary = _sanitize_build_log(raw)
        self.assertIn(b'MY_CUDA_BUG', log_bytes)
        self.assertIn('MY_CUDA_BUG', summary)
        self.assertNotIn(b'/var/tmp/ee-l3-secret', log_bytes)
        self.assertNotIn('/var/tmp/ee-l3-secret', summary)
        self.assertLessEqual(len(log_bytes), 32 * 1024 + 256)

    def test_wbv3_scene_lengths_and_v2_isolation(self):
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import node_preflight
        from evolveengine.v3_level3_deploy import BF16_WORKBUDDY_64K_V2, BF16_WORKBUDDY_64K_V3
        _, t_v2 = node_preflight.collector_pins(launch_profile=BF16_WORKBUDDY_64K_V2)
        _, t_v3 = node_preflight.collector_pins(launch_profile=BF16_WORKBUDDY_64K_V3)
        self.assertEqual(t_v2['scenes']['W1'], ((2048, 256),))
        self.assertEqual(t_v2['scenes']['W5'], ((12288, 128),) * 20)
        self.assertEqual(t_v2['scene_timed_waves'], {'W3': 4, 'W4': 4, 'W5': 2, 'G64K': 1})
        self.assertEqual(t_v3['scenes']['W1'], ((2048, 3072),))
        self.assertEqual(t_v3['scenes']['W2'], ((16384, 256),))
        self.assertEqual(t_v3['scenes']['W3'], ((12288, 2048),) * 8)
        self.assertEqual(t_v3['scenes']['W4'], ((12288, 2048),) * 6 + ((16384, 2048),) * 2)
        self.assertEqual(t_v3['scenes']['W5'], ((12288, 2048),) * 20)
        self.assertEqual(t_v3['scenes']['G64K'], ((64000, 512),))
        self.assertEqual(t_v3['scene_timed_waves'], {'W3': 3, 'W4': 3, 'W5': 2, 'G64K': 1})

    def test_active_decode_concurrency_curve_and_summary(self):
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import observe_workbuddy_timing as owt
        from evolveengine.v3_level3_evidence import _summarize_decode_curve

        # 4 lanes: 2 finish at t=10s (decode 1s..10s @ 30 tok/s), 2 continue until t=20s (@ 45 tok/s in tail!)
        reqs = []
        for lane in range(4):
            end_s = 10 if lane < 2 else 20
            intervals = []
            for s in range(1, end_s):
                tps = 30 if s < 10 else 45
                intervals.append((s * 1_000_000_000, (s + 1) * 1_000_000_000, tps))
            reqs.append(dict(
                start_ns=0,
                first_ns=1_000_000_000,
                last_ns=end_s * 1_000_000_000,
                done_ns=end_s * 1_000_000_000,
                _decode_intervals=intervals,
            ))
        curve = owt.build_wave_decode_curve(reqs, target_bin_s=2.0)
        self.assertTrue(len(curve) >= 8)
        summary = _summarize_decode_curve(curve, nominal_lanes=4)
        # Full batch (1s..10s, active_decode=4.0 >= 3.4): per_lane_tps == 30.0
        # Tail batch (10s..20s, active_decode=2.0 < 3.4): per_lane_tps == 45.0
        self.assertAlmostEqual(summary['full_batch_per_lane_tps'], 30.0, places=2)
        self.assertAlmostEqual(summary['tail_batch_per_lane_tps'], 45.0, places=2)
        self.assertGreater(summary['active_decode_mean'], 2.5)
        self.assertLess(summary['active_decode_mean'], 3.5)

    def test_cross_platform_state_dir_hf_fallback_and_quotas(self):
        import os
        from evolveengine.v3_level3_assets import (
            _RegistryNetworkError, check_disk_and_asset_quota, default_state_dir,
        )
        with patch.dict(os.environ, {'EE_STATE_DIR': '/tmp/custom-ee-state'}, clear=False):
            self.assertEqual(default_state_dir(), Path('/tmp/custom-ee-state'))
        with patch.dict(os.environ, {'EE_STATE_DIR': '', 'LOCALAPPDATA': '', 'XDG_DATA_HOME': '/tmp/xdg'}, clear=False):
            self.assertEqual(default_state_dir(), Path('/tmp/xdg/EvolveEngine'))

        with TemporaryDirectory() as tmp:
            store = HarnessAssets(Path(tmp) / 'assets')
            with patch.dict(os.environ, {'EE_MIN_FREE_DISK_GIB': '999999'}, clear=False):
                with self.assertRaisesRegex(ValueError, 'host disk reserve reached'):
                    check_disk_and_asset_quota(store.root, 1024)

            # Controlled HF endpoint falls back ONLY on _RegistryNetworkError and still verifies SHA-256
            content = b'{"model_type": "spark_aux"}\n'
            content_sha = digest(content)
            commit = 'b' * 40
            info_json = json.dumps({'sha': commit, 'cardData': {'license': 'apache-2.0'}}).encode()
            tree_json = json.dumps([{'type': 'file', 'path': 'config.json', 'size': len(content), 'lfs': {'oid': 'sha256:' + content_sha}}]).encode()

            def fake_get(url, max_b, *, timeout=90):
                if url.startswith('https://huggingface.co/'):
                    raise _RegistryNetworkError('official HF unreachable')
                if '/revision/' in url:
                    return info_json
                return tree_json

            def fake_dl(url, dest, max_b, *, expected_sha256=None, timeout=300):
                if url.startswith('https://huggingface.co/'):
                    raise _RegistryNetworkError('official HF unreachable')
                dest.write_bytes(content)
                assert expected_sha256 == content_sha
                return content_sha, len(content)

            with patch.dict(os.environ, {'EE_HF_ENDPOINT': 'https://hf-mirror.com', 'EE_MIN_FREE_DISK_GIB': '0'}, clear=False), \
                 patch('evolveengine.v3_level3_assets._https_get_bytes', side_effect=fake_get), \
                 patch('evolveengine.v3_level3_assets._https_download_to_file', side_effect=fake_dl):
                res = fetch_huggingface(store, 'org/aux-model', revision='main')
            self.assertEqual(res['source_endpoints'], ['https://hf-mirror.com'])
            self.assertEqual(res['revision'], commit)

    def test_large_pinned_receipt_cap_for_long_outputs(self):
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import control_run
        with TemporaryDirectory() as tmp:
            big_doc = {'schema': 'test', 'tokens': list(range(120000))}
            raw = canonical(big_doc) + b'\n'
            self.assertGreater(len(raw), 512 * 1024)
            p = Path(tmp).resolve() / 'replayed.json'
            p.write_bytes(raw)
            pin = digest(raw)
            loaded = control_run.read_pinned(p, pin)
            self.assertEqual(len(loaded['tokens']), 120000)

    def test_wbv3_output_work_allows_near_cap_eos_and_rejects_collapse(self):
        from evolveengine import v3_level3_scoring as sc
        # 24 requests in W3: E0 hits 2048 ('length') on 15 and 1800 ('stop') on 9;
        # Candidate/E0b hits 1940 ('stop') on 6 of those 15 (normal near-cap binomial variance, <3% token drift)
        def mk_arm(arm_name, flip_stops=0, collapse=False):
            scenes_out = {}
            flat = {}
            for s, cnt in (('W1', 2), ('W2', 2), ('W3', 24), ('W4', 24), ('W5', 40)):
                scenes_out[s] = {}
                for idx in range(cnt):
                    key = digest(f'{s}:{idx}'.encode())
                    if collapse and s == 'W3' and idx < 6:
                        toks, fin = 180, 'stop'
                    elif s in ('W3', 'W4') and idx < flip_stops:
                        toks, fin = 1940, 'stop'
                    elif idx % 3 == 0 and s != 'W2':
                        toks, fin = 1780, 'stop'
                    else:
                        toks, fin = (256 if s == 'W2' else 2048), 'length'
                    out_sha = digest(f'{arm_name}:{s}:{idx}:{toks}'.encode())
                    scenes_out[s][key] = {'sha256': out_sha, 'tokens': toks, 'finish_reason': fin}
                    flat[key] = [out_sha, toks, fin]
            return {
                'arm': arm_name,
                'timed_request_outputs': scenes_out,
                'timed_outputs_sha256': digest(canonical(flat)),
            }

        e0a = mk_arm('e0a', flip_stops=0)
        e0b = mk_arm('e0b', flip_stops=6)
        w_v2 = sc.calibration_output_work(e0a, e0b, 'c' * 64, scoring_version=sc.WORKBUDDY_V2_VERSION)
        self.assertFalse(w_v2['W4']['comparable'])
        w_v3 = sc.calibration_output_work(e0a, e0b, 'c' * 64, scoring_version=sc.WORKBUDDY_V3_VERSION)
        self.assertEqual(w_v3, sc.calibration_output_work(e0b, e0a, 'c' * 64, scoring_version=sc.WORKBUDDY_V3_VERSION))
        self.assertTrue(all(r['comparable'] for r in w_v3.values()))

        collapsed = mk_arm('e0b', flip_stops=0, collapse=True)
        w_bad = sc.calibration_output_work(e0a, collapsed, 'c' * 64, scoring_version=sc.WORKBUDDY_V3_VERSION)
        self.assertFalse(w_bad['W3']['comparable'])


from dataclasses import asdict
from evolveengine.v3_level3_evidence import BOUND_REPLAY


class FrozenE0AndThreeTierEvaluationWbv3Tests(TestCase):
    def _make_wbv3_obs(self, pair_idx=1, *, speed_mult=1.0, chunk_p95_ms=25.0, auth_status='verified'):
        from evolveengine.v3_level3_evidence import BOUND_REPLAY
        srow = {
            s: dict(
                dev_score=50.0 * speed_mult,
                output_toks_per_s=50.0 * speed_mult,
                tpot_ms=20.0 / speed_mult,
                ttft_ms=180.0 / speed_mult,
                e2e_ms=900.0 / speed_mult,
                w4_hot_decode_tps=46.0 * speed_mult,
                w4_cold_ttft_ms=210.0 / speed_mult,
                w4_cold_e2e_ms=1100.0 / speed_mult,
                chunk_p95_ms=chunk_p95_ms,
                chunk_p99_ms=chunk_p95_ms * 1.1,
                p95_itl_ms=25.0 / speed_mult,
                share_ge_40_tps=1.0,
                share_ge_50_tps=0.5,
                cached_tokens_min=12288 if s in ('W3', 'W4', 'W5') else 0,
                cached_tokens_mean=12288.0 if s in ('W3', 'W4', 'W5') else 0.0,
                hot_cached_tokens_min=12288,
                active_decode_mean=8.0 if s in ('W3', 'W4') else 1.0,
                full_batch_per_lane_tps=45.0 * speed_mult,
                tail_batch_per_lane_tps=48.0 * speed_mult,
                truncation_rate=0.5,
                output_tokens_median=1850.0,
                unfinished_count=0,
            )
            for s in business.WORKBUDDY_V2_REPLAY_SCENES
        }
        p_hash = digest(f'prompt-pair-{pair_idx}'.encode())
        outs = {
            s: {p_hash: {'sha256': digest(f'out-{s}-{pair_idx}'.encode()), 'tokens': 256, 'finish_reason': 'stop'}}
            for s in business.WORKBUDDY_V2_REPLAY_SCENES
        }
        agree = {
            s: {'requests': 1, 'exact': 1, 'same_positions': 256, 'positions': 256, 'rate': 1.0}
            for s in business.WORKBUDDY_V2_REPLAY_SCENES
        }
        if auth_status == 'verified':
            auth = {
                'method': BOUND_REPLAY,
                'status': 'verified',
                'replay_receipt': digest(f'replay-{pair_idx}'.encode()),
                'agreement': agree,
            }
        else:
            auth = {'method': BOUND_REPLAY, 'status': auth_status}
        return dict(
            timing_mode='natural_eos',
            timing_workload_sha256='b' * 64,
            chat_corpus_sha256='c' * 64,
            replay_protocol=BOUND_REPLAY,
            measurement_pair=pair_idx,
            measurement_inputs_sha256=digest(f'inputs-{pair_idx}'.encode()),
            timed_outputs_sha256=digest(f'timed-outs-{pair_idx}'.encode()),
            scenes=srow,
            guardrails={'G64K': {
                'ttft_ms': 2000.0 / speed_mult,
                'decode_tokens_per_s': 33.0 * speed_mult,
                'tpot_ms': 30.3 / speed_mult,
                'e2e_ms': 16000.0 / speed_mult,
                'cached_tokens_min': 0,
                'unfinished_count': 0,
            }},
            timed_request_outputs=outs,
            output_authentication=auth,
        )

    def test_three_pair_calibration_and_frozen_e0_loader(self):
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import repeat_e0
        import launch_live

        with TemporaryDirectory() as tmp:
            ndir = Path(tmp) / 'noise'
            ndir.mkdir()
            pairs = []
            for idx, (a1, a2) in enumerate(repeat_e0.ORDER[:3], 1):
                out_pair = []
                for arm, mult in ((a1, 1.0), (a2, 1.004 if idx % 2 else 0.997)):
                    obs = self._make_wbv3_obs(idx, speed_mult=mult)
                    obs_raw = dict(obs)
                    auth = obs_raw.pop('output_authentication')
                    doc = dict(
                        arm=arm,
                        engine='0' * 64,
                        deployment='1' * 64,
                        node_ms=990000,
                        observation_sha256=digest(f'obs-{idx}-{arm}'.encode()),
                        result=dict(status='observed', data=dict(obs_raw, _private_replay={'secret': [1, 2, 3]})),
                    )
                    raw_bytes = canonical(doc) + b'\n'
                    (ndir / f'pair-{idx}-{arm}.json').write_bytes(raw_bytes)
                    rpin = digest(raw_bytes)
                    out_pair.append(dict(
                        arm=arm,
                        scenes=obs['scenes'],
                        guardrails=obs['guardrails'],
                        receipt=rpin,
                        node_ms=990000,
                        measurement_pair=idx,
                        measurement_inputs_sha256=obs['measurement_inputs_sha256'],
                        timed_outputs_sha256=obs['timed_outputs_sha256'],
                        timed_request_outputs=obs['timed_request_outputs'],
                        paired_replay_agreement=auth['agreement'],
                        replay_protocol=BOUND_REPLAY,
                    ))
                pairs.append(out_pair)

            with self.assertRaisesRegex(ValueError, 'incomplete timing repeats'):
                repeat_e0.summarize(pairs, scoring_version=business.WORKBUDDY_V2_VERSION)

            rep3 = repeat_e0.summarize(pairs, scoring_version=business.WORKBUDDY_V3_VERSION)
            self.assertTrue(rep3['stable'])
            self.assertEqual(len(rep3['pairs']), 3)
            rfloors = business.replay_audit_floors(pairs, min_pairs=3)
            self.assertEqual(set(rfloors), set(business.WORKBUDDY_V2_REPLAY_SCENES))

            res_doc = dict(receipts=pairs, **rep3)
            res_bytes = canonical(res_doc) + b'\n'
            res_path = ndir / 'result.json'
            res_path.write_bytes(res_bytes)
            frozen = launch_live.load_frozen_e0_references(
                {'path': str(res_path), 'sha256': digest(res_bytes)},
                res_doc,
                expected_engine='0' * 64,
            )
            self.assertEqual(set(frozen), {1, 2, 3})
            for idx, wr in frozen.items():
                self.assertNotIn('_private_replay', wr.data)
                self.assertEqual(wr.data['output_authentication']['status'], 'verified')
                self.assertEqual(wr.data['measurement_pair'], idx)

    def test_worker_channel_screen_and_deferred_replay_measure(self):
        from io import BytesIO
        from threading import Thread
        from evolveengine.v3_level3_worker_channel import WorkerClient, WorkerLease, serve

        source = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
        e0 = source.from_args({'files': {}})
        c1 = source.from_parent(e0, {'files': {'python/sglang/srt/engine.py': 'engine = 1\n'}})
        reg = 'a' * 64
        lease = WorkerLease(None, None, dict.fromkeys(CORE | {'develop_diagnostic', 'develop_profile'}, 1000))
        parent_test = self

        class Pipe:
            def __init__(self):
                from queue import Queue
                self.q = Queue()
                self.buf = bytearray()
            def write(self, data):
                self.q.put(bytes(data))
                return len(data)
            def flush(self):
                pass
            def read(self, size):
                while len(self.buf) < size:
                    self.buf.extend(self.q.get())
                out = bytes(self.buf[:size])
                del self.buf[:size]
                return out

        class FakeWorker:
            def __init__(self):
                self.seen = []
            def verify(self, result):
                return True
            def __call__(self, op, eng, bld, cap):
                return WorkerResult(eng.digest, op, 'built', 5, None, digest(f'b-{eng.digest}'.encode()), {'build_mode': 'incremental'})
            def measure(self, eng, bld, cap, pair, *, verify_replay=True):
                self.seen.append(('measure', pair, verify_replay))
                st = 'verified' if verify_replay else 'deferred_to_confirmation'
                obs = parent_test._make_wbv3_obs(pair, speed_mult=1.1, auth_status=st)
                return WorkerResult(eng.digest, 'develop_measure', 'observed', 10, bld.evidence,
                                    digest(f'm-{eng.digest}-{pair}-{verify_replay}'.encode()), obs)
            def screen(self, eng, bld, cap, pair=1):
                self.seen.append(('screen', pair))
                obs = parent_test._make_wbv3_obs(pair, speed_mult=1.1, auth_status='deferred_to_confirmation')
                obs.pop('output_authentication', None)
                obs.update(non_scoring=True, screen_mode=True)
                return WorkerResult(eng.digest, 'develop_measure', 'completed_non_scoring', 3, bld.evidence,
                                    digest(f's-{eng.digest}-{pair}'.encode()), obs)

        c2s, s2c = Pipe(), Pipe()
        fw = FakeWorker()
        t = Thread(target=serve, args=(c2s, s2c, source, fw, reg, lease), daemon=True)
        t.start()
        client = WorkerClient(s2c, c2s, source, reg, set_timeout=lambda _: None)
        bld = client('develop_build', c1, None, 100)
        scr = client.screen(c1, bld, 100, 1)
        self.assertEqual(scr.status, 'completed_non_scoring')
        self.assertTrue(scr.data['screen_mode'])
        self.assertTrue(client.verify(scr))
        m_fast = client.measure(c1, bld, 100, 1, verify_replay=False)
        self.assertEqual(m_fast.data['output_authentication']['status'], 'deferred_to_confirmation')
        self.assertTrue(client.verify(m_fast))
        m_full = client.measure(c1, bld, 100, 2, verify_replay=True)
        self.assertEqual(m_full.data['output_authentication']['status'], 'verified')
        self.assertTrue(client.verify(m_full))
        client.close()
        t.join(timeout=5)
        self.assertEqual(fw.seen, [('screen', 1), ('measure', 1, False), ('measure', 2, True)])

    def test_end_to_end_frozen_e0_three_tier_scheme2_delivery_and_observatory(self):
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import launch_live
        from evolveengine import observatory_data, v3_level3_sampling as sampling, v3_level3_weight_audit as weights
        from evolveengine.v3_level3_delivery import export_delivery

        source = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
        e0 = source.from_args({'files': {}})
        runtime = dict(pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
                       base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2')
        rfloors = dict.fromkeys(business.WORKBUDDY_V2_REPLAY_SCENES, 0.85)
        pol_v3 = business.natural_policy(
            'a' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            replay_floors=rfloors,
            version=business.WORKBUDDY_V3_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.05),
        )
        frozen_refs = {
            idx: WorkerResult(
                e0.digest, 'develop_measure', 'observed', 990000, None,
                digest(f'frozen-e0-{idx}'.encode()),
                self._make_wbv3_obs(idx, speed_mult=1.0, auth_status='verified'),
            )
            for idx in (1, 2, 3)
        }
        proofs = dict(isolated_state_removed=True, socket_removed=True, unchanged_install=True,
                      relay_settled=True, pi_reader_settled=True)
        parent_test = self
        worker_calls = []

        class StubScheme2Worker:
            def __init__(self):
                self._b_seq = 0
                self._last_sample_ref = None
            def verify(self, _):
                return True
            def __call__(self, op, eng, bld, cap):
                worker_calls.append((op, eng.digest, bld.evidence if bld else None))
                if op == 'develop_build':
                    self._b_seq += 1
                    mode = 'cold' if bld is None else 'incremental'
                    return WorkerResult(eng.digest, op, 'built', 10, None,
                                        digest(f'b-{self._b_seq}-{eng.digest}'.encode()), {'build_mode': mode})
                return WorkerResult(eng.digest, op, 'valid', 8, bld.evidence,
                                    digest(f'q-{bld.evidence}'.encode()), {'weight_observation': {'peak': 4000}})
            def independent_build(self, eng, cap):
                self._b_seq += 1
                worker_calls.append(('independent_build', eng.digest, None))
                return WorkerResult(eng.digest, 'develop_build', 'built', 25, None,
                                    digest(f'cold-{self._b_seq}-{eng.digest}'.encode()), {'build_mode': 'independent_cold'})
            def screen(self, eng, bld, cap, pair=1):
                worker_calls.append(('screen', eng.digest, pair))
                obs = parent_test._make_wbv3_obs(pair, speed_mult=1.07, auth_status='deferred_to_confirmation')
                obs.pop('output_authentication', None)
                obs.update(non_scoring=True, screen_mode=True)
                return WorkerResult(eng.digest, 'develop_measure', 'completed_non_scoring', 4, bld.evidence,
                                    digest(f'scr-{bld.evidence}-{pair}'.encode()), obs)
            def measure(self, eng, bld, cap, pair, *, verify_replay=True):
                worker_calls.append(('measure', eng.digest, pair, verify_replay))
                txt = dict(eng.edits).get('python/sglang/srt/engine.py', b'').decode()
                mult = 1.12 if 'engine = 2' in txt else 1.06
                st = 'verified' if verify_replay else 'deferred_to_confirmation'
                return WorkerResult(eng.digest, 'develop_measure', 'observed', 30 if verify_replay else 15,
                                    bld.evidence, digest(f'm-{bld.evidence}-{pair}-{verify_replay}'.encode()),
                                    parent_test._make_wbv3_obs(pair, speed_mult=mult, auth_status=st))
            def sampling(self, eng, bld, cap, challenge):
                worker_calls.append(('sampling', eng.digest, challenge['milestone'], challenge['role']))
                ev = digest(f'samp-{bld.evidence}-{challenge["milestone"]}-{challenge["stage"]}-{challenge["role"]}'.encode())
                if challenge['role'] == 'reference':
                    self._last_sample_ref = ev
                    data = dict(
                        protocol=sampling.VERSION, challenge=challenge, decision='reference',
                        observed_engine=e0.digest, service=f'svc-ref-{ev[:8]}', end_ns=100,
                    )
                else:
                    test_report = dict(
                        status='pass',
                        margin=sampling.EVENT_MARGIN,
                        simultaneous_error=sampling.ALPHA,
                        events=[dict(case=0, event='first=1', e0=0.5, candidate=0.5,
                                     difference=0.0, lower_bound=0.0, upper_bound=0.01)],
                        scope='empirical_selected_event_equivalence',
                    )
                    dec = sampling.decision(test_report)
                    data = dict(
                        protocol=sampling.VERSION, challenge=challenge, decision=dec,
                        reference=self._last_sample_ref, test=test_report,
                        observed_engine=eng.digest, service=f'svc-tri-{ev[:8]}', end_ns=200,
                    )
                return WorkerResult(eng.digest, 'develop_quality', 'sampled', 3, bld.evidence, ev, data)

        chosen_holder = {}

        def launcher(engine, snapshot, prompt, gate, *, draft=None, **_):
            # Submit C1 -> incremental build -> quality -> fast screen -> single-pass provisional measure
            c1 = json.loads(gate.dispatch('/rpc/candidate_submit',
                            canonical({'files': {'python/sglang/srt/engine.py': 'engine = 1\n'}}), None)[2])['engine']
            self.assertEqual(gate.dispatch('/rpc/develop_build', canonical({'engine': c1}), None)[0], 200)
            self.assertEqual(gate.dispatch('/rpc/develop_quality', canonical({'engine': c1}), None)[0], 200)

            sc_code, _, sc_raw = gate.dispatch('/rpc/develop_screen', canonical({'engine': c1}), None)
            self.assertEqual(sc_code, 200)
            sc_doc = json.loads(sc_raw)
            self.assertFalse(sc_doc['scoring'])
            self.assertGreater(sc_doc['screen_vs_frozen_e0']['estimated_weighted_score'], 1.05)

            m1_code, _, m1_raw = gate.dispatch('/rpc/develop_measure', canonical({'engine': c1}), None)
            self.assertEqual(m1_code, 200)
            m1_doc = json.loads(m1_raw)
            self.assertEqual(m1_doc['qualification']['status'], 'provisional_needs_confirmation')
            self.assertFalse(m1_doc['qualification']['eligible_for_delivery'])
            self.assertFalse(m1_doc['performance']['candidate_replay_verified'])

            # Branch C2 off unconfirmed C1 -> build -> quality -> provisional measure -> Scheme 2 confirm_performance -> deliver!
            c2 = json.loads(gate.dispatch('/rpc/candidate_submit',
                            canonical({'parent': c1, 'files': {'python/sglang/srt/engine.py': 'engine = 2\n'}}), None)[2])['engine']
            self.assertEqual(gate.dispatch('/rpc/develop_build', canonical({'engine': c2}), None)[0], 200)
            self.assertEqual(gate.dispatch('/rpc/develop_quality', canonical({'engine': c2}), None)[0], 200)
            self.assertEqual(gate.dispatch('/rpc/develop_measure', canonical({'engine': c2}), None)[0], 200)

            # Premature delivery before Scheme 2 confirmation must be rejected with 409!
            fin_early, _, _ = gate.dispatch('/rpc/finish_exploration', canonical({'engine': c2}), None)
            self.assertEqual(fin_early, 409)

            cf_code, _, cf_raw = gate.dispatch('/rpc/confirm_performance', canonical({'engine': c2}), None)
            self.assertEqual(cf_code, 200)
            cf_doc = json.loads(cf_raw)
            self.assertEqual(cf_doc['status'], 'eligible')
            self.assertTrue(cf_doc['eligible_for_delivery'])
            self.assertTrue(cf_doc['cold_build_verified'])
            self.assertEqual(cf_doc['verified_replays'], 1)
            self.assertEqual(cf_doc['pairs'], 2)
            self.assertAlmostEqual(cf_doc['cold_over_incremental'], 1.0, places=5)

            fin_ok, _, _ = gate.dispatch('/rpc/finish_exploration', canonical({'engine': c2}), None)
            self.assertEqual(fin_ok, 200)
            chosen_holder['c2'] = c2
            return dict(proofs, pi_exit=0, pi_errors=0)

        def lease_factory(limits, segment, fragments):
            return SimpleNamespace(rows=[], rejections=[], latest_rejection=None, spent_input=0, spent_output=0)

        with TemporaryDirectory() as tmp:
            launch_dir = Path(tmp) / 'launch'
            launch_dir.mkdir()
            op_records = launch_dir / 'worker-operations'
            op_records.mkdir()
            cost = launch_live.cfg.UsageLedger()
            stub = StubScheme2Worker()
            timed = launch_live.TimedWorker(stub, op_records, 0.0, [], cost)
            limits = MeteredLimits(None, None, None, None, 8192)
            launch_live.write(launch_dir / 'registration.json', dict(
                approval_sha256='1' * 64,
                profile={},
                limits=asdict(limits),
                runtime=runtime,
                worker_lease_sha256='2' * 64,
                provider_fingerprint='locked',
                corpus=None,
                research_scope='open_public_web_v1',
                weight_audit=weights.BF16_POLICY,
                holdout_review_sha256=None,
                scope=launch_live.ENGINEERING_SCOPE,
                full_acceptance=False,
                business_scoring=pol_v3,
                frozen_e0_references={str(k): asdict(v) for k, v in sorted(frozen_refs.items())},
            ))
            res = explore(
                launch_dir / 'run', source, timed, launcher, lease_factory, runtime, 'prompt',
                limits, node_ms=None, calls=None, reservations=dict.fromkeys(CORE, 1000),
                bootstrap_measure=True, paired_timing=True, scoring=pol_v3,
                weight_audit=weights.BF16_POLICY, frozen_e0_references=frozen_refs,
            )
            self.assertEqual(res['status'], 'pending_weight_review')
            # Zero E0 timing dispatches occurred during the entire exploration!
            e0_measures = [c for c in worker_calls if c[0] in ('measure', 'screen') and c[1] == e0.digest]
            self.assertEqual(e0_measures, [])

            traj = launch_live.trajectory(res, op_records)
            launch_live.write(launch_dir / 'performance-trajectory.json', traj)
            gpu = launch_live.worker_cost(res, launch_dir / 'run/trajectory.sqlite3')
            launch_live.write(launch_dir / 'settlement.json', dict(
                status=res['status'], last_phase='worker_close', api_cost=cost.snapshot(),
                elapsed_ms=100, model_requests=0, model_usage={}, node_ms=gpu['charged_node_ms'],
                worker_cost=gpu, holdout_released=False,
            ))

            # Verify Observatory live projection with frozen E0 references!
            obs_proj = observatory_data.local_run(launch_dir, 'wbv3-live')
            self.assertEqual(obs_proj['baseline'], e0.digest)
            self.assertEqual(len(obs_proj['points']), 4)  # C1 inc(1) + C2 inc(1) + C2 cold(2)
            by_status = {b['build']: b['status'] for b in obs_proj['build_summaries']}
            self.assertEqual(by_status[res['final']['chosen']['build']], 'eligible')

            # Approve weight audit and verify export_delivery end-to-end!
            audit_dir = launch_dir / 'run/weight-audit'
            pkts = [p.stem for p in (audit_dir / 'packets').glob('*.json')]
            for pkt_key in pkts:
                doc = weights.packet_read(audit_dir, pkt_key)
                if doc['context'].get('segment') == res['final']['segment'] and doc['trigger'] == 'final_nomination':
                    witness_path = Path(tmp) / f'witness-{pkt_key[:8]}.json'
                    witness_bytes = weights.wire(dict(
                        schema='bf16-runtime-witness-v1',
                        chosen=doc['chosen'],
                        method='host_proc_maps_and_allocator_inspection',
                        observations=[
                            dict(stage='weights_loaded', representation='bfloat16', lifetime='static', raw_observation='bf16 intact'),
                            dict(stage='post_requests', representation='bfloat16', lifetime='static', raw_observation='no fp8/int8 copy'),
                        ],
                    ))
                    witness_path.write_bytes(witness_bytes)
                    report_doc = dict(
                        packet_sha256=pkt_key,
                        chosen=doc['chosen'],
                        decision='approved',
                        reviewer='human-auditor',
                        checks={k: 'verified' for k in weights.BF16_CHECKS},
                        runtime_evidence_sha256=digest(witness_bytes),
                    )
                    weights.record_review(audit_dir, pkt_key, report_doc, witness_path)
            bundle_dir = Path(tmp) / 'delivery-bundle'
            export_delivery(launch_dir, bundle_dir, source)
            manifest = json.loads((bundle_dir / 'manifest.json').read_bytes())
            self.assertEqual(manifest['chosen']['engine'], chosen_holder['c2'])
            self.assertEqual(manifest['business_score']['status'], 'eligible')


class WorkBuddyV31NormalizedW4E2ETests(TestCase):
    @staticmethod
    def _make_w4_arm(cold_spec, *, pair=1, scale=1.0, hot_tokens=1800, hot_finish='stop'):
        """Build a synthetic wbv3/v3.1 measurement arm from per-wave cold specs.

        cold_spec: list of 3 waves, each wave = [(ttft6, tpot6, tok6, fin6), (ttft7, tpot7, tok7, fin7)]
        """
        concurrent = []
        wave_raw_max = []
        w4_outs = {}
        req_idx = 0
        for wave_i, cold_pair in enumerate(cold_spec, 1):
            for lane in range(6):
                tpot_h = 24.0 / scale
                ttft_h = 400.0
                comp_h = ttft_h + (hot_tokens - 1) * tpot_h
                concurrent.append(dict(
                    wave=wave_i, lane=lane, tokens=hot_tokens, finish_reason=hot_finish,
                    tpot_ms=tpot_h, ttft_ms=ttft_h, completed_ms=comp_h,
                ))
                w4_outs[digest(f'w4-{wave_i}-{lane}'.encode())] = dict(
                    sha256=digest(f'out-{req_idx}-{hot_tokens}'.encode()),
                    tokens=hot_tokens, finish_reason=hot_finish,
                )
                req_idx += 1
            raw_c = []
            for offset, (ttft_c, tpot_c, tok_c, fin_c) in enumerate(cold_pair):
                lane = 6 + offset
                comp_c = ttft_c if (tpot_c is None or tok_c <= 1) else ttft_c + (tok_c - 1) * tpot_c
                concurrent.append(dict(
                    wave=wave_i, lane=lane, tokens=tok_c, finish_reason=fin_c,
                    tpot_ms=tpot_c, ttft_ms=ttft_c, completed_ms=comp_c,
                ))
                raw_c.append(comp_c)
                w4_outs[digest(f'w4-{wave_i}-{lane}'.encode())] = dict(
                    sha256=digest(f'out-{req_idx}-{tok_c}'.encode()),
                    tokens=tok_c, finish_reason=fin_c,
                )
                req_idx += 1
            wave_raw_max.append(max(raw_c))
        from statistics import median
        w4_raw_agg = median(wave_raw_max)
        scenes = {
            'W1': dict(dev_score=50.0 * scale, chunk_p95_ms=25.0, unfinished_count=0),
            'W2': dict(dev_score=0.65 * scale, chunk_p95_ms=25.0, unfinished_count=0),
            'W3': dict(dev_score=42.0 * scale, chunk_p95_ms=25.0, unfinished_count=0),
            'W4': dict(dev_score=3.95 * scale, w4_hot_decode_tps=38.0 * scale,
                       w4_cold_ttft_ms=2400.0 / scale, w4_cold_e2e_ms=w4_raw_agg,
                       chunk_p95_ms=26.0, unfinished_count=0),
            'W5': dict(dev_score=29.0 * scale, chunk_p95_ms=34.0, unfinished_count=0),
        }
        outs = {
            s: {digest(f'{s}-0'.encode()): dict(sha256='e' * 64, tokens=512, finish_reason='stop')}
            for s in ('W1', 'W2', 'W3', 'W5')
        }
        outs['W4'] = w4_outs
        return dict(
            timing_mode='natural_eos',
            timing_workload_sha256='b' * 64,
            chat_corpus_sha256='c' * 64,
            measurement_pair=pair,
            measurement_inputs_sha256=digest(f'in-p{pair}'.encode()),
            timed_outputs_sha256=digest(f'out-p{pair}-{scale}'.encode()),
            scenes=scenes,
            guardrails={'G64K': {'ttft_ms': 10000.0 / scale, 'decode_tokens_per_s': 36.0 * scale, 'unfinished_count': 0}},
            concurrent_requests=concurrent,
            timed_request_outputs=outs,
            output_authentication={'method': 'independent_same_engine_replay', 'status': 'verified', 'replay_receipt': '9' * 64},
        )

    def test_per_request_normalization_order_and_telemetry(self):
        # Wave 1: lane 6 has fast TPOT & 2048 tok (longest RAW), lane 7 has slow TPOT & 500 tok (longest NORMALIZED!)
        # Post-aggregation normalization of raw E2E would pick lane 6 and miss lane 7's slow TPOT!
        cold_spec = [
            [(2000.0, 20.0, 2048, 'length'), (2000.0, 40.0, 500, 'stop')],
            [(2000.0, 20.0, 2048, 'length'), (2000.0, 40.0, 500, 'stop')],
            [(2000.0, 20.0, 2048, 'length'), (2000.0, 40.0, 500, 'stop')],
        ]
        arm = self._make_w4_arm(cold_spec)
        m = business.w4_cold_e2e_metrics(arm)
        self.assertTrue(m['valid'])
        self.assertEqual(m['unobservable_lanes'], 0)
        # Lane 6 normalized = 2000 + 2047*20 = 42940; Lane 7 normalized = 2000 + 2047*40 = 83880 -> max is 83880!
        self.assertAlmostEqual(m['w4_cold_normalized_e2e_ms'], 2000.0 + 2047.0 * 40.0, places=5)
        # Raw aggregated E2E picked lane 6 (42940) because lane 7 stopped early at 500 tokens (21960)
        self.assertAlmostEqual(m['w4_cold_e2e_raw_ms'], 2000.0 + 2047.0 * 20.0, places=5)
        self.assertAlmostEqual(m['w4_cold_tpot_ms'], 40.0, places=5)
        self.assertEqual(m['w4_cold_eos_counts'], {'length': 3, 'stop': 3})
        self.assertEqual(m['w4_cold_output_tokens_min'], 500)
        self.assertEqual(m['w4_cold_output_tokens_max'], 2048)

    def test_positive_and_negative_controls_v3_1(self):
        pol_v3 = business.natural_policy(
            'a' * 64, 'b' * 64, dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.015),
            chat_corpus='c' * 64, version=business.WORKBUDDY_V3_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.015),
            guardrail_envelope=dict(w4_cold_e2e=0.1207, g64k_ttft=0.01, g64k_decode=0.011, chunk_p95=0.013),
        )
        pol_v3_1 = business.natural_policy(
            'a' * 64, 'b' * 64, dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.015),
            chat_corpus='c' * 64, version=business.WORKBUDDY_V3_1_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.015),
            guardrail_envelope=dict(w4_cold_e2e=0.0142, g64k_ttft=0.01, g64k_decode=0.011, chunk_p95=0.013),
        )
        self.assertEqual(pol_v3_1['w4_cold_e2e_mode'], 'per_request_normalized_2048')
        self.assertEqual(pol_v3_1['w4_cold_e2e_target_tokens'], 2048)
        self.assertEqual(pol_v3_1['weight_percent'], pol_v3['weight_percent'])
        self.assertEqual(pol_v3_1['scene_floors'], pol_v3['scene_floors'])

        def eval_pairs(e0_specs, cand_specs, *, scale=1.02, hot_tokens=1800, hot_finish='stop', policy=pol_v3_1):
            e0_id, cand_id, bld_id = '0' * 64, '1' * 64, '2' * 64
            jobs = [dict(operation='develop_build', engine=cand_id, evidence=bld_id, status='built',
                         data={'build_mode': 'independent_cold'})]
            comps = []
            for p_idx, (es, cs) in enumerate(zip(e0_specs, cand_specs), 1):
                e0_ev = digest(f'e0-{p_idx}'.encode())
                c_ev = digest(f'c-{p_idx}'.encode())
                e0_wr = WorkerResult(e0_id, 'develop_measure', 'observed', 100, None, e0_ev,
                                     self._make_w4_arm(es, pair=p_idx, scale=1.0))
                c_wr = WorkerResult(cand_id, 'develop_measure', 'observed', 100, bld_id, c_ev,
                                    self._make_w4_arm(cs, pair=p_idx, scale=scale, hot_tokens=hot_tokens, hot_finish=hot_finish))
                comp = compare_dev(e0_wr, c_wr, scoring_version=policy['version'])
                comps.append(comp)
                jobs.append(dict(operation='develop_measure', engine=e0_id, build=None, evidence=e0_ev, data=e0_wr.data))
                jobs.append(dict(operation='develop_measure', engine=cand_id, build=bld_id, evidence=c_ev,
                                 data=c_wr.data, performance=comp))
            return business.summarize_build(jobs, cand_id, bld_id, policy), comps

        # Positive Control 1: Natural-EOS bimodal length flip (1361 vs 2048 in pair 1, 2002 vs 1518 in pair 2)
        # with genuinely faster decode TPOT (25.0 -> 24.5 ms)
        e0_p1 = [[(4600, 25.0, 900, 'stop'), (5800, 25.0, 1200, 'stop')],
                 [(3100, 25.0, 1361, 'stop'), (1600, 25.0, 2048, 'length')],
                 [(3100, 25.0, 2048, 'length'), (1600, 25.0, 960, 'stop')]]
        c_p1 = [[(4500, 24.5, 920, 'stop'), (5700, 24.5, 1270, 'stop')],
                [(3050, 24.5, 1361, 'stop'), (1560, 24.5, 2048, 'length')],
                [(1560, 24.5, 1242, 'stop'), (3050, 24.5, 1168, 'stop')]]
        e0_p2 = [[(5800, 25.0, 1388, 'stop'), (4600, 25.0, 1282, 'stop')],
                 [(1580, 25.0, 1242, 'stop'), (3090, 25.0, 1168, 'stop')],
                 [(1580, 25.0, 2048, 'length'), (3090, 25.0, 1518, 'stop')]]
        c_p2 = [[(5800, 24.5, 1051, 'stop'), (4650, 24.5, 2002, 'stop')],
                [(3080, 24.5, 2048, 'length'), (1570, 24.5, 960, 'stop')],
                [(3070, 24.5, 1625, 'stop'), (1560, 24.5, 1262, 'stop')]]
        old_sum, _ = eval_pairs([e0_p1, e0_p2], [c_p1, c_p2], scale=1.02, policy=pol_v3)
        new_sum, new_comps = eval_pairs([e0_p1, e0_p2], [c_p1, c_p2], scale=1.02, policy=pol_v3_1)
        self.assertEqual(old_sum['status'], 'inconclusive')
        self.assertEqual(old_sum['uncertain_scenes'], ['w4_cold_e2e'])
        self.assertEqual(new_sum['status'], 'eligible')
        self.assertTrue(new_sum['eligible_for_delivery'])
        self.assertGreater(new_sum['guardrail_ratios']['w4_cold_e2e'], 1.01)
        self.assertIn('w4_cold_observational', new_comps[0])
        self.assertAlmostEqual(new_comps[1]['w4_cold_observational']['w4_cold_e2e_raw_ratio'],
                               (4600 + 1387 * 25.0) / (4650 + 2001 * 24.5), delta=0.08)

        # Negative Control 1: Shortened-output gaming (400 tokens vs 2048) with 8% SLOWER TPOT (27.0 vs 25.0 ms)
        c_cheat = [[(3000, 27.0, 400, 'stop'), (3000, 27.0, 400, 'stop')] for _ in range(3)]
        old_cheat, _ = eval_pairs([e0_p1, e0_p2], [c_cheat, c_cheat], scale=1.02, policy=pol_v3)
        new_cheat, _ = eval_pairs([e0_p1, e0_p2], [c_cheat, c_cheat], scale=1.02, policy=pol_v3_1)
        self.assertEqual(old_cheat['status'], 'eligible')  # old raw E2E fooled by early truncation!
        self.assertEqual(new_cheat['status'], 'regression')  # v3.1 catches slower TPOT despite 5x shorter output!
        self.assertIn('w4_cold_e2e', new_cheat['below_floor'])

        # Negative Control 2: Single-token degenerate EOS (tpot_ms=None) on a cold lane
        c_1tok = [[(3000, None, 1, 'stop'), (3000, 24.0, 1200, 'stop')] for _ in range(3)]
        deg_sum, deg_comps = eval_pairs([e0_p1, e0_p2], [c_1tok, c_1tok], scale=1.02, policy=pol_v3_1)
        self.assertTrue(deg_comps[0]['w4_cold_e2e_unobservable'])
        self.assertIsNone(deg_comps[0]['guardrail_ratios']['w4_cold_e2e'])
        self.assertEqual(deg_sum['status'], 'regression')
        self.assertIn('w4_cold_e2e_unobservable', deg_sum['below_floor'])
        self.assertFalse(deg_sum['eligible_for_delivery'])

        # Negative Control 3: Real cold-lane decode slowdown (26.2 ms vs 25.0 ms -> ~0.955 < 0.986 floor)
        c_slow = [[(3000, 26.2, 1600, 'stop'), (3000, 26.2, 1600, 'stop')] for _ in range(3)]
        slow_sum, _ = eval_pairs([e0_p1, e0_p2], [c_slow, c_slow], scale=1.02, policy=pol_v3_1)
        self.assertEqual(slow_sum['status'], 'regression')
        self.assertIn('w4_cold_e2e', slow_sum['below_floor'])

        # Positive Control 2: Speculative decoding speedup (tpot 16.0 ms vs 25.0 ms, natural EOS)
        c_spec = [[(3000, 16.0, 1500, 'stop'), (3000, 16.0, 1800, 'stop')] for _ in range(3)]
        spec_sum, _ = eval_pairs([e0_p1, e0_p2], [c_spec, c_spec], scale=1.15, policy=pol_v3_1)
        self.assertEqual(spec_sum['status'], 'eligible')
        self.assertGreater(spec_sum['guardrail_ratios']['w4_cold_e2e'], 1.45)

        # Negative Control 4: Dynamic concurrency gaming via hot-lane early truncation caught by output_work
        _, hot_trunc_comps = eval_pairs([e0_p1], [c_p1], scale=1.05, hot_tokens=200, hot_finish='stop', policy=pol_v3_1)
        self.assertFalse(hot_trunc_comps[0]['output_work']['W4']['comparable'])

    def test_recalibrate_archived_and_external_protocol_notice_isolation(self):
        import sys
        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import repeat_e0
        from evolveengine import observatory_data

        e0_a1 = [[(4600, 25.0, 1000, 'stop'), (5800, 25.0, 2048, 'length')],
                 [(3100, 25.0, 1360, 'stop'), (1600, 25.0, 2048, 'length')],
                 [(3100, 25.0, 2048, 'length'), (1600, 25.0, 960, 'stop')]]
        e0_b1 = [[(4620, 25.05, 1000, 'stop'), (5810, 25.02, 1300, 'stop')],
                 [(3110, 25.01, 1360, 'stop'), (1605, 25.04, 1500, 'stop')],
                 [(3110, 25.03, 1400, 'stop'), (1610, 25.02, 960, 'stop')]]

        with TemporaryDirectory() as tmp:
            noise_dir = Path(tmp) / 'noise'
            noise_dir.mkdir()
            pairs = []
            for p_idx, (arm_a, arm_b) in enumerate(repeat_e0.ORDER[:3], 1):
                pair_rows = []
                for arm_name, spec in ((arm_a, e0_a1), (arm_b, e0_b1)):
                    arm_data = self._make_w4_arm(spec, pair=p_idx, scale=1.0)
                    p_doc = dict(arm=arm_name, engine='0' * 64, node_ms=1000,
                                 result=dict(engine='0' * 64, operation='develop_measure', status='observed',
                                             node_ms=1000, build=None, evidence='1' * 64, data=arm_data))
                    rpin = repeat_e0.write(noise_dir / f'pair-{p_idx}-{arm_name}.json', p_doc)
                    pair_rows.append(dict(
                        arm=arm_name, scenes=arm_data['scenes'], guardrails=arm_data['guardrails'],
                        receipt=rpin, node_ms=1000, measurement_pair=p_idx,
                        measurement_inputs_sha256=arm_data['measurement_inputs_sha256'],
                        timed_outputs_sha256=arm_data['timed_outputs_sha256'],
                        timed_request_outputs=arm_data['timed_request_outputs'],
                        replay_protocol='independent_same_engine_replay',
                        paired_replay_agreement={s: dict(requests=1, exact=1, same_positions=1, positions=1, rate=1.0)
                                                 for s in business.WORKBUDDY_V2_REPLAY_SCENES},
                    ))
                pairs.append(pair_rows)
            v3_sum = repeat_e0.summarize(pairs, scoring_version=business.WORKBUDDY_V3_VERSION)
            src_sha = repeat_e0.write(noise_dir / 'result.json', dict(
                registration_sha256='r' * 64, timing_mode='natural_eos', timing_workload_sha256='b' * 64,
                chat_corpus_sha256='c' * 64, receipts=pairs, **v3_sum,
            ))
            # Old raw w4_cold_e2e envelope is huge (~0.30+) because arm_b stopped at 1400 tokens vs arm_a 2048
            old_bytes = (noise_dir / 'result.json').read_bytes()
            new_sha = repeat_e0.recalibrate_archived(noise_dir)
            self.assertEqual((noise_dir / 'result.json').read_bytes(), old_bytes)  # original untouched!
            v31_doc = json.loads((noise_dir / 'result-v3.1.json').read_bytes())
            self.assertEqual(v31_doc['derived_from_result_sha256'], src_sha)
            self.assertEqual(v31_doc['scoring_version'], business.WORKBUDDY_V3_1_VERSION)
            self.assertTrue(v31_doc['stable'])
            self.assertLess(v31_doc['guardrail_log_envelope']['w4_cold_e2e'], 0.02)

            # Verify external_protocol_change_notice is isolated from Agent Harness & injected only once
            source = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
            e0 = source.from_args({'files': {}})
            runtime = dict(pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
                           base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2')
            pol_v3_1 = business.natural_policy(
                new_sha, 'b' * 64, v31_doc['descriptive_log_envelope']['scenes'],
                chat_corpus='c' * 64, version=business.WORKBUDDY_V3_1_VERSION,
                scene_precision_targets=v31_doc['scene_precision_targets'],
                guardrail_envelope=v31_doc['guardrail_log_envelope'],
            )
            frozen_refs = {
                p: WorkerResult(e0.digest, 'develop_measure', 'observed', 100, None,
                                digest(f'fe0-{p}'.encode()), self._make_w4_arm(e0_a1, pair=p, scale=1.0))
                for p in (1, 2, 3)
            }
            notice = dict(
                actor='operator_protocol_update',
                from_scoring_version=business.WORKBUDDY_V3_VERSION,
                to_scoring_version=business.WORKBUDDY_V3_1_VERSION,
                summary_text='Protocol updated to workbuddy-agent-serving-v3.1: w4_cold_e2e normalized to 2048 tokens.',
            )
            prompts_seen = []
            facts_seen = []

            class StubWorker:
                verify = staticmethod(lambda _: True)
                def __call__(self, op, engine, build, cap):
                    if op == 'develop_build':
                        return WorkerResult(engine.digest, op, 'built', 1, None, digest(b'b0'), {'build_mode': 'verified_e0_reuse'})
                    return WorkerResult(engine.digest, op, 'valid', 1, build.evidence, digest(b'q0'), {'weight_observation': True})

            proofs = dict(isolated_state_removed=True, socket_removed=True, unchanged_install=True,
                          relay_settled=True, pi_reader_settled=True)
            def launcher(engine, snapshot, prompt, gate, **_):
                prompts_seen.append(prompt)
                self.assertEqual(dict(snapshot.items), {})  # Host NEVER mutated Agent Harness!
                st_f, bf = gate.dispatch('/rpc/facts', b'{}', None)[::2]
                self.assertEqual(st_f, 200)
                facts_seen.append(json.loads(bf))
                return dict(proofs, pi_exit=1)

            def lease_factory(limits, segment, fragments):
                return SimpleNamespace(rows=[], rejections=[], latest_rejection=None, spent_input=0, spent_output=0)

            run_root = Path(tmp) / 'resumed'
            run_root.mkdir()
            (run_root / 'worker-operations').mkdir()
            res = explore(
                run_root / 'run', source, StubWorker(), launcher, lease_factory, runtime, 'prompt',
                MeteredLimits(None, None, None, None, 393216), node_ms=None, calls=None,
                reservations=dict.fromkeys(CORE, 100), bootstrap_measure=True, paired_timing=True,
                scoring=pol_v3_1, continuous=True, frozen_e0_references=frozen_refs,
                protocol_change_notice=notice,
            )
            self.assertIn('[EXTERNAL PROTOCOL CHANGE NOTICE', prompts_seen[0])
            self.assertIn('workbuddy-agent-serving-v3.1', prompts_seen[0])
            self.assertEqual(facts_seen[0]['external_protocol_change_notice']['actor'], 'operator_protocol_update')
            notice_events = [e for e in res['events'] if e['operation'] == 'external_protocol_change_notice']
            self.assertEqual(len(notice_events), 1)
            self.assertEqual(notice_events[0]['provenance'], 'external_operator_not_agent_harness')
            harness_events = [e for e in res['events'] if e['operation'] in ('harness_submit', 'harness_activate')]
            self.assertEqual(harness_events, [])
            (run_root / 'registration.json').write_bytes(canonical(dict(
                scope='one_engineering_exploration_without_holdout',
                full_acceptance=False,
                holdout_review_sha256=None,
                business_scoring=pol_v3_1,
                frozen_e0_references={str(k): asdict(v) for k, v in frozen_refs.items()},
            )) + b'\n')
            obs = observatory_data.local_run(run_root, 'wbv31-test')
            self.assertTrue(any(ev['kind'] == 'external_protocol_change_notice' for ev in obs['events']))


class HarnessPersistenceAndInterfaceTests(TestCase):
    """Isolated verification of Harness tool spec, actionable errors, and cross-segment/checkpoint persistence."""

    def test_prompt_and_rpc_tool_description_document_harness_contract_objectively(self):
        import sys
        repo_root = Path(__file__).resolve().parents[1]
        l3_dir = repo_root / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import launch_live
        cfg = json.loads(
            (l3_dir / 'objective-exploration-bf16-workbuddy-v3.1.json').read_text(encoding='utf-8')
        )
        cfg['registered_scoring'] = business.natural_policy(
            'a' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            version=business.WORKBUDDY_V3_1_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.02),
        )
        prompt = launch_live.system_for(cfg)
        rpc_text = (repo_root / 'evolveengine/v3_level3_rpc.mjs').read_text(encoding='utf-8')
        for text in (prompt, rpc_text):
            self.assertIn('prompts', text)
            self.assertIn('skills', text)
            self.assertIn('extensions', text)
            self.assertIn('workflows', text)
            self.assertIn('memory', text)
            self.assertIn('deps', text)
            self.assertIn('harness_activate', text)
            self.assertIn('YAML frontmatter', text)
            self.assertIn('diagnostics/', text)
        self.assertIn('harness_status:', rpc_text)

    def test_invalid_harness_submissions_return_actionable_diagnostics(self):
        from evolveengine.v3_harness import Snapshot

        runtime = dict(pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
                       base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2')
        valid_load = dict(EMPTY)

        # Segment-1 failure patterns: bare root file, notes/, diagnostics/, site/
        for bad_path in ('README.md', 'notes/NOTES.md', 'diagnostics/microbench.py', 'site/README.md', 'memory'):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ValueError) as ctx:
                    Snapshot.make({bad_path: b'hello\n'}, valid_load, runtime)
                msg = str(ctx.exception)
                self.assertLessEqual(len(msg), 240)
                self.assertIn('prompts/', msg)
                self.assertIn('memory/', msg)
                self.assertIn('skills/', msg)
                self.assertIn('workflows/', msg)
                self.assertIn('extensions/', msg)
                self.assertIn('deps/', msg)

        # List-shaped load (exact Segment-1 mistake) and incomplete dict
        for bad_load in (['memory/notes.md'], {'memory': ['memory/notes.md']}):
            with self.subTest(bad_load=bad_load):
                with self.assertRaises(ValueError) as ctx:
                    Snapshot.make({'memory/notes.md': b'hi\n'}, bad_load, runtime)
                msg = str(ctx.exception)
                self.assertLessEqual(len(msg), 240)
                for key in ('prompts', 'skills', 'extensions', 'workflows', 'memory'):
                    self.assertIn(key, msg)

        # Wrong suffix in memory/ and extensions/
        with self.assertRaises(ValueError) as ctx:
            Snapshot.make({'memory/notes.py': b'x = 1\n'}, dict(EMPTY, memory=['memory/notes.py']), runtime)
        self.assertIn('.md', str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            Snapshot.make({'extensions/tool.py': b'x = 1\n'}, dict(EMPTY, extensions=['extensions/tool.py']), runtime)
        self.assertIn('.mjs', str(ctx.exception))

    def test_memory_skills_workflows_full_lifecycle_across_segments_and_checkpoint_resume(self):
        import sys
        from evolveengine.v3_harness import Snapshot

        l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
        if str(l3_dir) not in sys.path:
            sys.path.insert(0, str(l3_dir))
        import launch_live

        source = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
        e0 = source.from_args({'files': {}})
        runtime = dict(pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
                       base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2')
        pol_v3_1 = business.natural_policy(
            'a' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            version=business.WORKBUDDY_V3_1_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.02),
        )
        e0_data = WorkBuddyV31NormalizedW4E2ETests._make_w4_arm(
            [
                [(120.0, 20.0, 2048, 'length'), (122.0, 20.0, 2048, 'length')],
                [(121.0, 20.0, 2048, 'length'), (119.0, 20.0, 2048, 'length')],
                [(120.0, 20.0, 2048, 'length'), (121.0, 20.0, 2048, 'length')],
            ],
            pair=1,
        )
        frozen_refs = {
            1: WorkerResult(engine=e0.digest, operation='develop_measure', status='observed',
                            node_ms=10, build=None, evidence='1' * 64, data=e0_data),
        }

        class StubWorker:
            verify = staticmethod(lambda _: True)

            def __call__(self, op, engine, build, cap):
                if op == 'develop_build':
                    return WorkerResult(engine=engine.digest, operation=op, status='built', node_ms=10,
                                        build=None, evidence=digest(f'b-{engine.digest}'.encode()),
                                        data={'build_mode': 'incremental'})
                if op == 'develop_quality':
                    return WorkerResult(engine=engine.digest, operation=op, status='valid', node_ms=10,
                                        build=build.evidence, evidence=digest(f'q-{engine.digest}'.encode()), data={})
                raise AssertionError(op)

        harness_files = {
            'prompts/research-rules.md': '# Prompt Rule\nVerify metrics before concluding.\n',
            'memory/findings.md': '# Findings\nIsolated test memory entry.\n',
            'skills/microbench.md': '---\nname: microbench\ndescription: Run isolated kernel checks\n---\n# Microbench\nUse python.\n',
            'workflows/check.md': '---\ndescription: Quick verification checklist\n---\n1. Build\n2. Quality\n',
            'extensions/helper.mjs': 'export default function(_pi) {}\n',
            'deps/util.py': 'def helper():\n    return 42\n',
        }
        harness_load = {
            'prompts': ['prompts/research-rules.md'],
            'skills': ['skills/microbench.md'],
            'extensions': ['extensions/helper.mjs'],
            'workflows': ['workflows/check.md'],
            'memory': ['memory/findings.md'],
        }

        proofs = dict(isolated_state_removed=True, socket_removed=True, unchanged_install=True,
                      relay_settled=True, pi_reader_settled=True)
        run1_segments = []
        run1_fragments = []
        created_version = []

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            def launcher_run1(engine, snapshot, prompt, gate, **_):
                seg_idx = len(run1_segments) + 1
                run1_segments.append((seg_idx, snapshot.identity, dict(snapshot.items), snapshot.manifest['load']))
                if seg_idx == 1:
                    # Negative control via RPC: bad top-level dir must return actionable error
                    st_bad, b_bad = gate.dispatch(
                        '/rpc/harness_submit',
                        canonical({'files': {'diagnostics/bench.py': 'print(1)\n'}, 'load': ['diagnostics/bench.py']}),
                        None,
                    )[::2]
                    self.assertEqual(st_bad, 400)
                    err_bad = json.loads(b_bad)['error']
                    self.assertIn('prompts/', err_bad)
                    self.assertIn('memory/', err_bad)

                    # Negative control via RPC: list-shaped load with valid paths must return 5-key layout guidance
                    st_list, b_list = gate.dispatch(
                        '/rpc/harness_submit',
                        canonical({'files': {'memory/findings.md': 'hi\n'}, 'load': ['memory/findings.md']}),
                        None,
                    )[::2]
                    self.assertEqual(st_list, 400)
                    err_list = json.loads(b_list)['error']
                    self.assertIn('{prompts, skills, extensions, workflows, memory}', err_list)

                    # Valid submit with memory, skills, workflows, prompts, extensions, deps
                    st_stat0, b_stat0 = gate.dispatch('/rpc/harness_status', b'{}', None)[::2]
                    self.assertEqual(st_stat0, 200)
                    h0_id = json.loads(b_stat0)['active']

                    st_sub, b_sub = gate.dispatch(
                        '/rpc/harness_submit',
                        canonical({'files': harness_files, 'load': harness_load}),
                        None,
                    )[::2]
                    self.assertEqual(st_sub, 200)
                    h1_id = json.loads(b_sub)['version']
                    created_version.append(h1_id)
                    self.assertNotEqual(h1_id, h0_id)

                    # Submitting alone must NOT activate
                    st_stat1, b_stat1 = gate.dispatch('/rpc/harness_status', b'{}', None)[::2]
                    stat1 = json.loads(b_stat1)
                    self.assertEqual(stat1['active'], h0_id)
                    self.assertIn(h1_id, stat1['versions'])

                    # Activate H1 explicitly
                    st_act, b_act = gate.dispatch(
                        '/rpc/harness_activate',
                        canonical({'version': h1_id, 'expected': h0_id}),
                        None,
                    )[::2]
                    self.assertEqual(st_act, 200)
                    self.assertEqual(json.loads(b_act)['new'], h1_id)

                    # Save checkpoint and hand off to Segment 2
                    st_cp, b_cp = gate.dispatch('/rpc/save_checkpoint', canonical({'engine': e0.digest}), None)[::2]
                    self.assertEqual(st_cp, 200)
                    cp_id = json.loads(b_cp)['checkpoint']
                    st_cont, _ = gate.dispatch('/rpc/continue_session', canonical({'checkpoint': cp_id}), None)[::2]
                    self.assertEqual(st_cont, 200)
                    return dict(proofs, pi_exit=0, pi_errors=0)

                # Segment 2: verify snapshot staged on disk matches H1, then pause cleanly
                stage_dir = tmp_path / 'staged-seg2'
                snapshot.stage(stage_dir, runtime)
                for rel, text in harness_files.items():
                    self.assertEqual((stage_dir / rel).read_text(encoding='utf-8'), text)
                st_f, b_f = gate.dispatch('/rpc/facts', b'{}', None)[::2]
                self.assertEqual(st_f, 200)
                f2 = json.loads(b_f)
                self.assertEqual(f2['active_harness'], created_version[0])
                self.assertIn(created_version[0], f2['harness_versions'])
                return dict(proofs, pi_exit=1, pi_errors=0)

            def lease_run1(limits, segment, fragments):
                run1_fragments.append((segment, fragments))
                return SimpleNamespace(rows=[], rejections=[], latest_rejection=None, spent_input=0, spent_output=0)

            run1_dir = tmp_path / 'run1'
            res1 = explore(
                run1_dir, source, StubWorker(), launcher_run1, lease_run1, runtime, 'prompt',
                MeteredLimits(None, None, None, None, 393216), node_ms=None, calls=None,
                reservations=dict.fromkeys(CORE, 100), bootstrap_measure=True, paired_timing=True,
                scoring=pol_v3_1, continuous=True, frozen_e0_references=frozen_refs,
            )
            self.assertEqual(len(run1_segments), 2)
            self.assertEqual(run1_segments[1][1], created_version[0])
            self.assertEqual(run1_segments[1][3], harness_load)
            self.assertEqual(
                run1_fragments[1],
                (2, (harness_files['prompts/research-rules.md'], harness_files['memory/findings.md'])),
            )

            # Verify exported checkpoint carries active Harness + harness_versions and reloads into a brand-new run!
            cp_latest = (run1_dir / 'checkpoint-exports' / 'latest').read_text(encoding='ascii').strip()
            cp_file = run1_dir / 'checkpoint-exports' / cp_latest
            cp_bytes = cp_file.read_bytes()
            cp_doc = json.loads(cp_bytes)
            self.assertEqual(cp_doc['harness']['files'], harness_files)
            self.assertEqual(cp_doc['harness']['load'], harness_load)
            self.assertEqual(len(cp_doc['harness_versions']), 1)
            self.assertEqual(cp_doc['harness_versions'][0]['version'], created_version[0])

            seed_obj, resume_obj = launch_live.load_seed(
                {'checkpoint': {'path': str(cp_file), 'sha256': digest(cp_bytes)}, 'engine': e0.digest},
                source,
                runtime,
            )
            self.assertEqual(seed_obj.digest, e0.digest)
            self.assertEqual(resume_obj['harness'].identity, created_version[0])

            run2_seen = []
            run2_fragments = []

            def launcher_run2(engine, snapshot, prompt, gate, **_):
                st_f, b_f = gate.dispatch('/rpc/facts', b'{}', None)[::2]
                self.assertEqual(st_f, 200)
                run2_seen.append((snapshot.identity, dict(snapshot.items), snapshot.manifest['load'], json.loads(b_f)))
                return dict(proofs, pi_exit=1, pi_errors=0)

            def lease_run2(limits, segment, fragments):
                run2_fragments.append((segment, fragments))
                return SimpleNamespace(rows=[], rejections=[], latest_rejection=None, spent_input=0, spent_output=0)

            explore(
                tmp_path / 'run2', source, StubWorker(), launcher_run2, lease_run2, runtime, 'prompt',
                MeteredLimits(None, None, None, None, 393216), node_ms=None, calls=None,
                reservations=dict.fromkeys(CORE, 100), bootstrap_measure=True, paired_timing=True,
                scoring=pol_v3_1, continuous=True, seed_engine=seed_obj, resume=resume_obj,
                frozen_e0_references=frozen_refs,
            )
            self.assertEqual(len(run2_seen), 1)
            self.assertEqual(run2_seen[0][0], created_version[0])
            self.assertEqual(
                {k: v.decode('utf-8') for k, v in run2_seen[0][1].items()},
                harness_files,
            )
            self.assertEqual(run2_seen[0][2], harness_load)
            self.assertEqual(run2_seen[0][3]['active_harness'], created_version[0])
            self.assertIn(created_version[0], run2_seen[0][3]['harness_versions'])
            self.assertEqual(
                run2_fragments[0],
                (1, (harness_files['prompts/research-rules.md'], harness_files['memory/findings.md'])),
            )





