"""Tests for Patch 1 (runtime canonicalization & semantic candidate deduplication)
and Patch 2 (harness_submit accidental omission guard & merge_with_active/deleted/replace_all).
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from evolveengine import (
    v3_level3_deploy as deploy,
    v3_level3_policy as conf_policy,
    v3_level3_scoring as business,
    v3_level3_startup as startup,
)
from evolveengine.v3_harness import Lineage
from evolveengine.v3_level3_source import SourceContract

_tests_dir = str(Path(__file__).resolve().parent)
if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)

from test_v3_level3_v32_inheritance import (
    ENV_A,
    FakeWorker,
    _frozen_e0_refs,
    _policy,
    _run_scripted_explore,
)


RUNTIME_LOCK = dict(
    pi_version='1.0.0', pi_image='a' * 64, node_version='20.0.0',
    package_lock_sha='b' * 64, runner_sha='c' * 64, base_config_sha='d' * 64,
)

SPECULATIVE_FIELDS_PY = b'''from dataclasses import dataclass, field
from typing import Optional

@dataclass
class SpeculativeDecodingArgGroup:
    speculative_algorithm: Optional[str] = None
    speculative_num_draft_tokens: Optional[int] = None
    speculative_ngram_max_trie_depth: int = 18
    speculative_ngram_capacity: int = 10 * 1000 * 1000
    speculative_ngram_min_bfs_breadth: int = field(default=1)
    speculative_ngram_max_bfs_breadth: int = field(default=10)
    speculative_ngram_match_type: str = field(default="BFS")
'''

SERVER_ARGS_PY = b'''from dataclasses import dataclass

@dataclass
class ServerArgs:
    triton_attention_num_kv_splits: int = 8
    bf16_gemm_backend: str = "auto"
'''

SPARK_MODEL_PY = b'''"""Spark 2.5 model."""

def forward_step(x):
    """Run one forward step."""
    return x + 1
'''


def _base_files():
    return {
        'python/sglang/srt/arg_groups/fields/speculative.py': SPECULATIVE_FIELDS_PY,
        'python/sglang/srt/server_args.py': SERVER_ARGS_PY,
        'python/sglang/srt/models/spark2_5.py': SPARK_MODEL_PY,
    }


def _seed_harness_files(n_skills=6):
    files = {
        'prompts/system_addendum.md': '# System addendum\nKeep invariants intact.\n',
        'memory/durable.md': '# Durable memory\nBaseline observations.\n',
        'workflows/check.md': '# Check workflow\nStep 1.\n',
        'deps/helper.py': 'def helper():\n    return 42\n',
    }
    skills = []
    for idx in range(n_skills):
        path = f'skills/skill_{idx:02d}.md'
        files[path] = f'---\nname: skill_{idx:02d}\ndescription: Skill number {idx}\n---\nBody {idx}.\n'
        skills.append(path)
    load = {
        'prompts': ['prompts/system_addendum.md'],
        'skills': skills,
        'extensions': [],
        'workflows': ['workflows/check.md'],
        'memory': ['memory/durable.md'],
    }
    return files, load


class RuntimeCanonicalizationUnitTests(unittest.TestCase):
    def test_extract_server_arg_defaults_parses_arg_groups_fields_ast(self):
        defaults = startup.extract_server_arg_defaults(_base_files())
        self.assertEqual(defaults['speculative-ngram-capacity'], 10_000_000)
        self.assertEqual(defaults['speculative-ngram-max-trie-depth'], 18)
        self.assertEqual(defaults['speculative-ngram-min-bfs-breadth'], 1)
        self.assertEqual(defaults['speculative-ngram-max-bfs-breadth'], 10)
        self.assertEqual(defaults['speculative-ngram-match-type'], 'bfs')
        self.assertEqual(defaults['triton-attention-num-kv-splits'], 8)
        self.assertEqual(defaults['bf16-gemm-backend'], 'auto')
        # None defaults must not mask explicit runtime values
        self.assertNotIn('speculative-num-draft-tokens', defaults)

    def test_canonical_runtime_options_equivalence_and_stripping(self):
        defaults = startup.extract_server_arg_defaults(_base_files())
        base_argv = deploy.LAUNCH_BF16_WORKBUDDY_64K

        # Formatting / key ordering invariance + alias normalization
        raw_a = b'{"enable-hicache": true, "speculative-algorithm": "NGRAM", "speculative-num-draft-tokens": 5}'
        raw_b = b'{\n  "speculative-num-draft-tokens": 5,\n  "speculative-algorithm": "NGRAM",\n  "enable-hierarchical-cache": true\n}\n'
        eff_a, strip_a = startup.canonical_runtime_options(raw_a, base_argv=base_argv, server_defaults=defaults)
        eff_b, strip_b = startup.canonical_runtime_options(raw_b, base_argv=base_argv, server_defaults=defaults)
        self.assertEqual(eff_a, eff_b)
        self.assertEqual(eff_a, {
            'enable-hierarchical-cache': True,
            'speculative-algorithm': 'NGRAM',
            'speculative-num-draft-tokens': 5,
        })
        self.assertEqual(strip_a, {})
        self.assertEqual(strip_b, {})

        # Segment 3 "lottery" tickets: restating SGLang defaults, base launch args, and false bool no-ops
        raw_lottery = json.dumps({
            'speculative-algorithm': 'NGRAM',
            'speculative-num-draft-tokens': 5,
            'speculative-ngram-capacity': 10_000_000,
            'speculative-ngram-max-trie-depth': 18,
            'speculative-ngram-min-bfs-breadth': 1,
            'speculative-ngram-max-bfs-breadth': 10,
            'speculative-ngram-match-type': 'bfs',
            'triton-attention-num-kv-splits': 8,
            'attention-backend': 'triton',
            'max-running-requests': 24,
            'mem-fraction-static': 0.75,
            'radix-cache': True,
            'enable-mixed-chunk': False,
        }).encode('utf-8')
        eff_lot, strip_lot = startup.canonical_runtime_options(raw_lottery, base_argv=base_argv, server_defaults=defaults)
        self.assertEqual(eff_lot, {
            'speculative-algorithm': 'NGRAM',
            'speculative-num-draft-tokens': 5,
        })
        self.assertEqual(strip_lot['speculative-ngram-capacity'], 'restates_server_default')
        self.assertEqual(strip_lot['speculative-ngram-max-trie-depth'], 'restates_server_default')
        self.assertEqual(strip_lot['speculative-ngram-min-bfs-breadth'], 'restates_server_default')
        self.assertEqual(strip_lot['attention-backend'], 'restates_base_launch_arg')
        self.assertEqual(strip_lot['max-running-requests'], 'restates_base_launch_arg')
        self.assertEqual(strip_lot['mem-fraction-static'], 'restates_base_launch_arg')
        self.assertEqual(strip_lot['radix-cache'], 'restates_server_default')
        self.assertEqual(strip_lot['enable-mixed-chunk'], 'false_bool_noop')

        raw_minimal = b'{"speculative-algorithm": "NGRAM", "speculative-num-draft-tokens": 5}'
        self.assertEqual(
            startup.semantic_runtime_digest(raw_lottery, base_argv=base_argv, server_defaults=defaults),
            startup.semantic_runtime_digest(raw_minimal, base_argv=base_argv, server_defaults=defaults),
        )

        # Genuine non-default change must produce a distinct digest
        raw_real = b'{"speculative-algorithm": "NGRAM", "speculative-num-draft-tokens": 5, "speculative-ngram-capacity": 20000000}'
        self.assertNotEqual(
            startup.semantic_runtime_digest(raw_real, base_argv=base_argv, server_defaults=defaults),
            startup.semantic_runtime_digest(raw_minimal, base_argv=base_argv, server_defaults=defaults),
        )

        # Inactive speculative sub-options must be stripped when speculative-algorithm is NONE or absent
        raw_inactive = b'{"speculative-algorithm": "NONE", "speculative-ngram-capacity": 20000000}'
        eff_inact, strip_inact = startup.canonical_runtime_options(raw_inactive, base_argv=base_argv, server_defaults=defaults)
        self.assertEqual(eff_inact, {})
        self.assertEqual(strip_inact['speculative-algorithm'], 'speculative_algorithm_none')
        self.assertEqual(strip_inact['speculative-ngram-capacity'], 'inactive_speculative_option')

        # Disabling radix-cache over base_argv that leaves it enabled IS effective
        eff_rc, _ = startup.canonical_runtime_options(b'{"radix-cache": false}', base_argv=base_argv, server_defaults=defaults)
        self.assertEqual(eff_rc, {'radix-cache': False})
        # Over LAUNCH (which already passes --disable-radix-cache), radix-cache: false is a no-op
        eff_rc_base, strip_rc_base = startup.canonical_runtime_options(b'{"radix-cache": false}', base_argv=deploy.LAUNCH, server_defaults=defaults)
        self.assertEqual(eff_rc_base, {})
        self.assertEqual(strip_rc_base['radix-cache'], 'restates_base_launch_arg')


class CandidateSemanticDedupIntegrationTests(unittest.TestCase):
    def test_segment3_ngram_lottery_tickets_rejected_with_409_and_dry_run_preview(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / 'run-lottery'
            contract = SourceContract(_base_files())
            e0 = contract.from_args({'files': {}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={})
            frozen_refs = _frozen_e0_refs(e0.digest)
            results = {}

            def script(gateway, _engine):
                # Register initial genuine NGRAM candidate P (includes default min-bfs-breadth=1)
                p_cfg = json.dumps({
                    'speculative-algorithm': 'NGRAM',
                    'speculative-num-draft-tokens': 5,
                    'speculative-ngram-min-bfs-breadth': 1,
                }) + '\n'
                code, res_p = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'files': {'ee_runtime.json': p_cfg},
                })
                assert code == 200, res_p
                results['p'] = res_p
                p_id = res_p['engine']

                # Exact byte-for-byte duplicate still returns 200 with identical_to_parent=True
                code, res_exact = gateway.dispatch('candidate_submit', {
                    'parent': p_id,
                    'files': {},
                })
                assert code == 200, res_exact
                results['exact'] = res_exact

                # Roll 1 dry_run: omitting default min-bfs-breadth=1 previews 409 rejection
                roll1_cfg = json.dumps({
                    'speculative-algorithm': 'NGRAM',
                    'speculative-num-draft-tokens': 5,
                }) + '\n'
                code, res_dry = gateway.dispatch('candidate_submit', {
                    'parent': p_id,
                    'files': {'ee_runtime.json': roll1_cfg},
                    'dry_run': True,
                })
                assert code == 200, res_dry
                results['dry'] = res_dry

                # Roll 1 live: rejected with 409 semantic_duplicate_candidate
                results['roll1'] = gateway.dispatch('candidate_submit', {
                    'parent': p_id,
                    'files': {'ee_runtime.json': roll1_cfg},
                })

                # Roll 2: explicitly restating default max-trie-depth=18 -> 409
                roll2_cfg = json.dumps({
                    'speculative-algorithm': 'NGRAM',
                    'speculative-num-draft-tokens': 5,
                    'speculative-ngram-max-trie-depth': 18,
                }) + '\n'
                results['roll2'] = gateway.dispatch('candidate_submit', {
                    'parent': p_id,
                    'files': {'ee_runtime.json': roll2_cfg},
                })

                # Roll 3: explicitly restating default ngram-capacity=10000000 -> 409
                roll3_cfg = json.dumps({
                    'speculative-algorithm': 'NGRAM',
                    'speculative-num-draft-tokens': 5,
                    'speculative-ngram-capacity': 10_000_000,
                }) + '\n'
                results['roll3'] = gateway.dispatch('candidate_submit', {
                    'parent': p_id,
                    'files': {'ee_runtime.json': roll3_cfg},
                })

                # Roll 4: restating base launch arg + false bool + different JSON formatting -> 409
                roll4_cfg = '{\n  "attention-backend": "triton",\n  "enable-mixed-chunk": false,\n  "speculative-num-draft-tokens": 5,\n  "speculative-algorithm": "NGRAM"\n}\n'
                results['roll4'] = gateway.dispatch('candidate_submit', {
                    'parent': p_id,
                    'files': {'ee_runtime.json': roll4_cfg},
                })

                # Genuine non-default change: ngram-capacity=20000000 -> 200
                real_cfg = json.dumps({
                    'speculative-algorithm': 'NGRAM',
                    'speculative-num-draft-tokens': 5,
                    'speculative-ngram-capacity': 20_000_000,
                }) + '\n'
                results['real'] = gateway.dispatch('candidate_submit', {
                    'parent': p_id,
                    'files': {'ee_runtime.json': real_cfg},
                })

                code, facts_res = gateway.dispatch('facts', {})
                assert code == 200
                results['registered_ids'] = {r['engine'] for r in facts_res['registered_candidates']}
                results['build_contract'] = facts_res['environment_facts']['build_contract']
                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            res = _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )

            p_id = results['p']['engine']
            self.assertEqual(results['p']['stripped_runtime_options'], {'speculative-ngram-min-bfs-breadth': 'restates_server_default'})
            self.assertTrue(results['exact']['identical_to_parent'])
            self.assertEqual(results['exact']['engine'], p_id)

            self.assertTrue(results['dry']['would_reject_semantic_duplicate'])
            self.assertEqual(results['dry']['semantic_duplicate_of'], p_id)
            self.assertIn('409 semantic_duplicate_candidate', results['dry']['warning'])

            for key in ('roll1', 'roll2', 'roll3', 'roll4'):
                code, body = results[key]
                self.assertEqual(code, 409, f'{key}: {body}')
                self.assertEqual(body['status'], 'semantic_duplicate_candidate')
                self.assertEqual(body['existing_engine'], p_id)
                self.assertNotEqual(body['attempted_engine'], p_id)
                self.assertNotIn(body['attempted_engine'], results['registered_ids'])

            self.assertIn('speculative-ngram-max-trie-depth', results['roll2'][1]['stripped_runtime_options'])
            self.assertIn('speculative-ngram-capacity', results['roll3'][1]['stripped_runtime_options'])
            self.assertIn('attention-backend', results['roll4'][1]['stripped_runtime_options'])
            self.assertIn('enable-mixed-chunk', results['roll4'][1]['stripped_runtime_options'])

            real_code, real_body = results['real']
            self.assertEqual(real_code, 200, real_body)
            self.assertNotEqual(real_body['engine'], p_id)
            self.assertIn(real_body['engine'], results['registered_ids'])

            rej_events = [e for e in res['events'] if e.get('operation') == 'candidate_semantic_duplicate_rejected']
            self.assertEqual(len(rej_events), 4)
            self.assertIn('semantic_dedup', results['build_contract'])
            self.assertIn('harness_guard', results['build_contract'])

    def test_python_comment_and_docstring_only_edits_rejected_with_409(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / 'run-py-cosmetic'
            contract = SourceContract(_base_files())
            e0 = contract.from_args({'files': {}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={})
            frozen_refs = _frozen_e0_refs(e0.digest)
            results = {}

            def script(gateway, _engine):
                # Comment/whitespace/docstring/bare-string ticket on top of E0 -> 409 matching E0
                cosmetic_e0 = (
                    '"""Modified docstring ticket #1."""\n\n'
                    '# Extra comment to change SHA256\n'
                    'def forward_step(x):\n'
                    '    "lottery_ticket_1"\n'
                    '    return x + 1  # trailing comment\n'
                )
                results['cosmetic_e0'] = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'files': {'python/sglang/srt/models/spark2_5.py': cosmetic_e0},
                })

                # Real semantic edit -> 200
                real_py = (
                    '"""Spark 2.5 model."""\n\n'
                    'def forward_step(x):\n'
                    '    return x + 2\n'
                )
                code, res_c1 = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'files': {'python/sglang/srt/models/spark2_5.py': real_py},
                })
                assert code == 200, res_c1
                results['c1'] = res_c1

                # Cosmetic edit on top of already-modified C1 -> 409 matching C1
                cosmetic_c1 = (
                    '"""Different docstring on C1."""\n\n'
                    'def forward_step(x):\n'
                    '    # comment only\n'
                    '    return x + 2\n'
                )
                results['cosmetic_c1'] = gateway.dispatch('candidate_submit', {
                    'parent': res_c1['engine'],
                    'files': {'python/sglang/srt/models/spark2_5.py': cosmetic_c1},
                })
                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )

            code0, body0 = results['cosmetic_e0']
            self.assertEqual(code0, 409, body0)
            self.assertEqual(body0['status'], 'semantic_duplicate_candidate')
            self.assertEqual(body0['existing_engine'], e0.digest)
            self.assertEqual(body0['cosmetic_only_files'], ['python/sglang/srt/models/spark2_5.py'])

            code1, body1 = results['cosmetic_c1']
            self.assertEqual(code1, 409, body1)
            self.assertEqual(body1['status'], 'semantic_duplicate_candidate')
            self.assertEqual(body1['existing_engine'], results['c1']['engine'])
            self.assertEqual(body1['cosmetic_only_files'], ['python/sglang/srt/models/spark2_5.py'])

    def test_inherited_engines_block_semantic_duplicates_in_child_run(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract(_base_files())
            e0 = contract.from_args({'files': {}})
            frozen_refs = _frozen_e0_refs(e0.digest)

            # Run 1 registers NGRAM engine P
            run1_dir = root / 'run1'
            w1 = FakeWorker(contract, env_sha=ENV_A, measure_profiles={})
            p_holder = {}

            def script_run1(gateway, _engine):
                code, res = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'files': {'ee_runtime.json': '{"speculative-algorithm": "NGRAM", "speculative-num-draft-tokens": 5}\n'},
                })
                assert code == 200, res
                p_holder['id'] = res['engine']
                (run1_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run1_dir, contract, w1,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script_run1,
            )

            # Run 2 inherits Run 1 via history_roots + inherit_prior_evidence=True
            run2_dir = root / 'run2'
            w2 = FakeWorker(contract, env_sha=ENV_A, measure_profiles={})
            res2 = {}

            def script_run2(gateway, _engine):
                res2['dup'] = gateway.dispatch('candidate_submit', {
                    'parent': p_holder['id'],
                    'files': {
                        'ee_runtime.json': json.dumps({
                            'speculative-algorithm': 'NGRAM',
                            'speculative-num-draft-tokens': 5,
                            'speculative-ngram-capacity': 10_000_000,
                        }) + '\n',
                    },
                })
                (run2_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run2_dir, contract, w2,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                history_roots=[run1_dir],
                inherit_prior_evidence=True,
                script_fn=script_run2,
            )

            code, body = res2['dup']
            self.assertEqual(code, 409, body)
            self.assertEqual(body['status'], 'semantic_duplicate_candidate')
            self.assertEqual(body['existing_engine'], p_holder['id'])


class HarnessSubmitOmissionGuardTests(unittest.TestCase):
    def test_omitting_active_harness_files_blocked_with_409_and_dry_run_preview(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / 'run-harness-guard'
            contract = SourceContract(_base_files())
            e0 = contract.from_args({'files': {}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={})
            frozen_refs = _frozen_e0_refs(e0.digest)
            results = {}

            files_v1, load_v1 = _seed_harness_files(n_skills=6)  # 10 total files

            def script(gateway, _engine):
                code, sub1 = gateway.dispatch('harness_submit', {'files': files_v1, 'load': load_v1})
                assert code == 200, sub1
                results['sub1'] = sub1
                code, st0 = gateway.dispatch('harness_status', {})
                assert code == 200
                code, act1 = gateway.dispatch('harness_activate', {
                    'version': sub1['version'],
                    'expected': st0['active'],
                })
                assert code == 200, act1

                code, sub_sibling = gateway.dispatch('harness_submit', {
                    'files': {'memory/durable.md':'Sibling snapshot'},
                    'merge_with_active': True,
                })
                assert code == 200, sub_sibling
                results['stale_activation'] = gateway.dispatch('harness_activate', {
                    'version': st0['active'], 'expected': sub1['version'],
                })
                if results['stale_activation'][0] == 200:
                    (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')
                    return
                unloaded = dict(load_v1, memory=[], skills=[])
                results['blocked_load'] = gateway.dispatch('harness_submit', {
                    'files': files_v1, 'load': unloaded,
                })
                results['preview_load'] = gateway.dispatch('harness_submit', {
                    'files': files_v1, 'load': unloaded, 'dry_run': True,
                })

                # Replicate Segment 5->6 bug: submit only 2 edited files without merge_with_active
                partial_files = {
                    'memory/durable.md': '# Updated memory\n',
                    'skills/skill_00.md': '---\nname: skill_00\ndescription: Updated\n---\nUpdated.\n',
                }
                partial_load = {
                    'prompts': [],
                    'skills': ['skills/skill_00.md'],
                    'extensions': [],
                    'workflows': [],
                    'memory': ['memory/durable.md'],
                }

                # Dry-run preview returns 200 with would_reject_omission=True
                code, dry = gateway.dispatch('harness_submit', {
                    'files': partial_files,
                    'load': partial_load,
                    'dry_run': True,
                })
                assert code == 200, dry
                results['dry'] = dry

                # Live submit blocked with 409 harness_omitted_active_files
                results['blocked'] = gateway.dispatch('harness_submit', {
                    'files': partial_files,
                    'load': partial_load,
                })
                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            res = _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )

            self.assertEqual(results['stale_activation'][0], 409)
            self.assertEqual(results['stale_activation'][1]['status'], 'harness_parent_changed')
            self.assertEqual(results['blocked_load'][0], 409)
            self.assertEqual(results['preview_load'][0], 200)
            for _, receipt in (results['blocked_load'], results['preview_load']):
                self.assertEqual(receipt['status'], 'harness_omitted_active_load')
                self.assertEqual(receipt['omitted_load']['memory'], load_v1['memory'])
                self.assertEqual(receipt['omitted_load']['skills'], load_v1['skills'])
            self.assertEqual(results['sub1']['file_count'], 10)
            self.assertTrue(results['dry']['would_reject_omission'])
            self.assertEqual(results['dry']['omitted_active_file_count'], 8)
            self.assertIn('skills/skill_05.md', results['dry']['omitted_active_files'])

            code, body = results['blocked']
            self.assertEqual(code, 409, body)
            self.assertEqual(body['status'], 'harness_omitted_active_files')
            self.assertEqual(body['active_file_count'], 10)
            self.assertEqual(body['submitted_file_count'], 2)
            self.assertEqual(body['omitted_active_file_count'], 8)
            self.assertIn('prompts/system_addendum.md', body['omitted_active_files'])
            self.assertIn('deps/helper.py', body['omitted_active_files'])

            block_events = [e for e in res['events'] if e.get('operation') == 'harness_submit_omission_blocked']
            self.assertEqual(len(block_events), 1)
            # Active harness still has all 10 files intact
            lineage = Lineage(run_dir / 'run' / 'harness-lineage', RUNTIME_LOCK)
            self.assertEqual(len(dict(lineage.active().items)), 10)

    def test_merge_with_active_preserves_untouched_files_and_supports_deleted(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / 'run-harness-merge'
            contract = SourceContract(_base_files())
            e0 = contract.from_args({'files': {}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={})
            frozen_refs = _frozen_e0_refs(e0.digest)
            results = {}

            files_v1, load_v1 = _seed_harness_files(n_skills=5)  # 9 files

            def script(gateway, _engine):
                code, sub1 = gateway.dispatch('harness_submit', {'files': files_v1, 'load': load_v1})
                assert code == 200, sub1
                code, st0 = gateway.dispatch('harness_status', {})
                code, _ = gateway.dispatch('harness_activate', {'version': sub1['version'], 'expected': st0['active']})

                # Dry-run merge preview
                code, dry_merge = gateway.dispatch('harness_submit', {
                    'files': {
                        'memory/durable.md': '# Updated durable memory\n',
                        'skills/new_skill.md': '---\nname: new_skill\ndescription: Brand new\n---\nBody.\n',
                    },
                    'load': {'skills': ['skills/new_skill.md']},
                    'merge_with_active': True,
                    'dry_run': True,
                })
                assert code == 200, dry_merge
                results['dry_merge'] = dry_merge

                # Live merge_with_active: updates 1 existing + adds 1 new skill while preserving all 8 untouched files
                code, sub2 = gateway.dispatch('harness_submit', {
                    'files': {
                        'memory/durable.md': '# Updated durable memory\n',
                        'skills/new_skill.md': '---\nname: new_skill\ndescription: Brand new\n---\nBody.\n',
                    },
                    'load': {'skills': ['skills/new_skill.md']},
                    'merge_with_active': True,
                })
                assert code == 200, sub2
                results['sub2'] = sub2
                code, _ = gateway.dispatch('harness_activate', {'version': sub2['version'], 'expected': sub1['version']})

                # Live merge_with_active deletion-only (omitting load completely)
                code, sub3 = gateway.dispatch('harness_submit', {
                    'files': {},
                    'deleted': ['skills/skill_02.md', 'deps/helper.py'],
                    'merge_with_active': True,
                })
                assert code == 200, sub3
                results['sub3'] = sub3
                code, _ = gateway.dispatch('harness_activate', {'version': sub3['version'], 'expected': sub2['version']})
                code, st3 = gateway.dispatch('harness_status', {})
                assert code == 200
                results['st3'] = st3
                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )

            self.assertEqual(results['dry_merge']['file_count'], 10)
            self.assertEqual(results['dry_merge']['would_submit_version'], results['sub2']['version'])
            self.assertEqual(results['sub2']['file_count'], 10)
            self.assertTrue(results['sub2']['merged_with_active'])
            self.assertEqual(results['sub2']['added_files'], ['skills/new_skill.md'])
            self.assertEqual(results['sub2']['modified_files'], ['memory/durable.md'])
            self.assertEqual(results['sub2']['removed_files'], [])

            lineage = Lineage(run_dir / 'run' / 'harness-lineage', RUNTIME_LOCK)
            snap2 = lineage.get(results['sub2']['version'])
            self.assertEqual(len(dict(snap2.items)), 10)
            self.assertIn('skills/skill_04.md', dict(snap2.items))
            self.assertIn('deps/helper.py', dict(snap2.items))
            self.assertEqual(snap2.manifest['load']['skills'][-1], 'skills/new_skill.md')
            self.assertEqual(len(snap2.manifest['load']['skills']), 6)

            self.assertEqual(results['sub3']['file_count'], 8)
            self.assertEqual(results['sub3']['removed_files'], ['deps/helper.py', 'skills/skill_02.md'])
            snap3 = lineage.active()
            snap3_files = dict(snap3.items)
            self.assertEqual(len(snap3_files), 8)
            self.assertNotIn('skills/skill_02.md', snap3_files)
            self.assertNotIn('deps/helper.py', snap3_files)
            self.assertNotIn('skills/skill_02.md', snap3.manifest['load']['skills'])
            self.assertIn('skills/new_skill.md', snap3.manifest['load']['skills'])
            self.assertEqual(snap3_files['memory/durable.md'], b'# Updated durable memory\n')
            self.assertEqual(results['st3']['active_file_count'], 8)
            self.assertIn('skills/new_skill.md', results['st3']['active_files'])
            self.assertNotIn('skills/skill_02.md', results['st3']['active_files'])

    def test_replace_all_explicit_deleted_and_400_validation_precedence(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            run_dir = root / 'run-harness-replace'
            contract = SourceContract(_base_files())
            e0 = contract.from_args({'files': {}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={})
            frozen_refs = _frozen_e0_refs(e0.digest)
            results = {}

            files_v1, load_v1 = _seed_harness_files(n_skills=2)  # 6 files

            def script(gateway, _engine):
                code, sub1 = gateway.dispatch('harness_submit', {'files': files_v1, 'load': load_v1})
                assert code == 200, sub1
                code, st0 = gateway.dispatch('harness_status', {})
                code, _ = gateway.dispatch('harness_activate', {'version': sub1['version'], 'expected': st0['active']})

                # Bad top-level path (diagnostics/) MUST still return 400 BEFORE 409 omission check
                results['bad_path'] = gateway.dispatch('harness_submit', {
                    'files': {'diagnostics/bench.py': 'print(1)\n'},
                    'load': {'prompts': [], 'skills': [], 'extensions': [], 'workflows': [], 'memory': []},
                })

                # Bad load shape (list instead of dict) MUST still return 400
                results['bad_load'] = gateway.dispatch('harness_submit', {
                    'files': {'memory/durable.md': '# x\n'},
                    'load': ['memory/durable.md'],
                })

                # Conflicting merge_with_active + replace_all -> 400
                results['conflict_flags'] = gateway.dispatch('harness_submit', {
                    'files': {},
                    'merge_with_active': True,
                    'replace_all': True,
                })

                # Path in both files and deleted -> 400
                results['both_files_and_deleted'] = gateway.dispatch('harness_submit', {
                    'files': {'memory/durable.md': '# x\n'},
                    'deleted': ['memory/durable.md'],
                    'merge_with_active': True,
                })

                # Explicit deleted in full-snapshot mode allows removing specific active files -> 200
                kept_files = {k: v for k, v in files_v1.items() if k != 'deps/helper.py'}
                results['explicit_del'] = gateway.dispatch('harness_submit', {
                    'files': kept_files,
                    'load': load_v1,
                    'deleted': ['deps/helper.py'],
                })

                # Intentional full replacement with replace_all: true -> 200
                results['replace_all'] = gateway.dispatch('harness_submit', {
                    'files': {'memory/fresh.md': '# Clean slate\n'},
                    'load': {
                        'prompts': [], 'skills': [], 'extensions': [], 'workflows': [],
                        'memory': ['memory/fresh.md'],
                    },
                    'replace_all': True,
                })
                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )

            self.assertEqual(results['bad_path'][0], 400)
            self.assertIn('prompts/', results['bad_path'][1]['error'])
            self.assertEqual(results['bad_load'][0], 400)
            self.assertIn('{prompts, skills, extensions, workflows, memory}', results['bad_load'][1]['error'])
            self.assertEqual(results['conflict_flags'][0], 400)
            self.assertEqual(results['both_files_and_deleted'][0], 400)

            self.assertEqual(results['explicit_del'][0], 200, results['explicit_del'])
            self.assertEqual(results['explicit_del'][1]['removed_files'], ['deps/helper.py'])

            self.assertEqual(results['replace_all'][0], 200, results['replace_all'])
            self.assertEqual(results['replace_all'][1]['file_count'], 1)
            self.assertEqual(len(results['replace_all'][1]['removed_files']), 6)


if __name__ == '__main__':
    unittest.main()
