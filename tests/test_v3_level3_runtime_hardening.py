from collections import OrderedDict
from contextlib import nullcontext
import io
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from evolveengine.v3_harness import canonical
from evolveengine.v3_level3_guest import _cleanup, _run_pi, _wait_pi
from evolveengine.v3_level3_run import Run
from evolveengine.v3_runner import Gateway, Relay, RelayUnsettled, RpcAudit


class GatewayFaultTests(TestCase):
    def test_tool_model_and_serialization_faults_do_not_kill_next_call(self):
        tool = Mock(side_effect=[OSError('test credential never log'), (200, object()), (200, {'ok': True})])
        provider = Mock(); provider.exchange.side_effect = [AttributeError('secret provider'), b'data: fixture\n\n']
        with TemporaryDirectory() as folder:
            path = Path(folder)/'trusted.jsonl'
            gate = Gateway(provider,tool,token='fake',audit=RpcAudit(path))
            self.assertEqual(gate.dispatch('/rpc/facts',b'{}',None)[0],500)
            self.assertEqual(gate.dispatch('/rpc/facts',b'{}',None)[0],500)
            self.assertEqual(gate.dispatch('/rpc/facts',b'{}',None),(200,'application/json',b'{"ok":true}'))
            self.assertEqual(gate.dispatch('/v1/chat/completions',b'{}','Bearer fake')[0],500)
            self.assertEqual(gate.dispatch('/v1/chat/completions',b'{}','Bearer fake')[0],200)
            raw = path.read_bytes()
            for secret in (b'credential',b'secret provider',b'Bearer fake'):
                self.assertNotIn(secret,raw)
            rows = list(map(json.loads,raw.splitlines()))
            self.assertEqual([r['status'] for r in rows if r['event']=='tool_finished'],[500,500,200])
            self.assertEqual([r['route'] for r in rows if r.get('stack')],['tool','tool','provider'])
            self.assertTrue(all(r['duration_ms'] >= 0 for r in rows if r['event']=='tool_finished'))
            self.assertFalse(any('stack' in r for r in gate.events))

    def test_tool_reply_limit_and_audit_failure_do_not_break_dispatch(self):
        gate = Gateway(None,Mock(side_effect=[(200,'x'*160),(200,{})]),audit=Mock(side_effect=OSError()))
        with patch('evolveengine.v3_runner.MAX_REPLY',64):
            self.assertEqual(gate.dispatch('/rpc/facts',b'{}',None)[0],500)
            self.assertEqual(gate.dispatch('/rpc/facts',b'{}',None)[0],200)
        self.assertEqual(sum(r['kind']=='audit_unavailable' for r in gate.events),1)

    def test_same_relay_handles_a_failed_tool_then_next_frame(self):
        from base64 import b64encode
        gate = Gateway(None,Mock(side_effect=[IndexError(),(200,{'ok':True})]))
        requests = b''.join(canonical(dict(id=i,path='/rpc/facts',body=b64encode(b'{}').decode(),auth=None))+b'\n'
                            for i in (1,2))
        relay = Relay.__new__(Relay)
        relay.ready, relay.error, relay.count = Event(), None, 0
        relay.dispatch, relay.gateway = gate.dispatch, gate
        relay.frame_limit, relay.binary_replies, relay.model_reply_limit = 4096, False, 4096
        relay.proc = SimpleNamespace(stdout=io.BytesIO(b'{"ready":true}\n'+requests),stdin=io.BytesIO())
        relay._serve()
        self.assertIsNone(relay.error)
        self.assertEqual([json.loads(row)['status'] for row in relay.proc.stdin.getvalue().splitlines()],[500,200])


class WatchdogTests(TestCase):
    def relay(self, *, alive=True, error=None, started=None, worker=False):
        handler = Mock(); handler.worker_active = lambda: worker
        gate = Gateway(None,handler)
        gate.active_tool = None if started is None else (1,started)
        return SimpleNamespace(error=error, thread=SimpleNamespace(is_alive=lambda: alive),
                               proc=SimpleNamespace(poll=lambda: None),gateway=gate)

    def test_unbounded_pi_is_killed_after_relay_loss(self):
        process = Mock(); process.poll.side_effect = [None,None,None]
        process.stdout = io.BytesIO(b''); process.wait.return_value = -9
        report = {}
        with patch('evolveengine.v3_level3_guest.subprocess.Popen',return_value=process):
            _run_pi('fixture', None, report, self.relay(alive=False))
        process.kill.assert_called_once()
        self.assertEqual(report['watchdog_fault'],'relay_unavailable')
        self.assertTrue(report['pi_reader_settled'])

    def test_pi_reader_marks_only_the_known_request_timeout(self):
        for message, expected in [('Request timed out.: This operation was aborted (20)', True), ('other error', False)]:
            process = Mock(); process.poll.return_value = 0
            process.stdout = io.BytesIO(canonical(dict(type='message_end', message=dict(
                role='assistant', stopReason='error', errorMessage=message))) + b'\n')
            report = {}
            with patch('evolveengine.v3_level3_guest.subprocess.Popen', return_value=process):
                _run_pi('fixture', None, report, self.relay())
            self.assertEqual(report['pi_errors'], 1)
            self.assertIs(report['pi_request_timed_out'], expected)

    def test_stale_tool_times_out_but_active_worker_and_model_do_not(self):
        with patch('evolveengine.v3_runner.time.monotonic',return_value=1000):
            for worker, start, expected in [(False,639,'tool_reply_timeout'),(True,639,None),(False,None,None),
                                             (False,641,None)]:
                process=Mock(); process.poll.side_effect=[None,None]
                report={}
                if expected is None:
                    process.poll.side_effect=[None,0]
                _wait_pi(process,None,report,self.relay(started=start,worker=worker))
                self.assertEqual(report.get('watchdog_fault'),expected)

    def test_unsettled_relay_is_reported_even_if_docker_cleanup_succeeds(self):
        report={}; relay=Mock(); relay.close.side_effect=RelayUnsettled(); relay.count=1; relay.error=None
        with patch('evolveengine.v3_level3_guest.docker',return_value=SimpleNamespace(returncode=0)), \
             patch('evolveengine.v3_level3_guest._containers_removed',return_value=True):
            _cleanup('pi','side','vol',relay,report)
        self.assertTrue(report['isolated_state_removed'] and report['socket_removed'])
        self.assertFalse(report['relay_settled'])


def state_fixture():
    state = Run.__new__(Run)
    state.scoring = True
    state.pending, state.worker_invalid, state.deadline = None, False, None
    state.paired_timing, state.left, state.calls = True, None, None
    state.rpc_unsettled = False
    state.engines = {'candidate': SimpleNamespace(digest='candidate')}
    state.builds = {'candidate': SimpleNamespace(evidence='built')}
    state.qualified = {'candidate': SimpleNamespace(build='built')}
    state.reservations = {'develop_measure': 100, 'develop_build': 100}
    state.kernel_pages = OrderedDict()
    state._event = Mock()
    entry = SimpleNamespace(wip=None,engine=SimpleNamespace(engine='candidate'))
    return state, entry


class BackgroundTests(TestCase):
    def test_invalid_submission_never_creates_background_job(self):
        state,entry=state_fixture()
        state._rpc=Mock()
        with state.handler(7,entry) as dispatch:
            status, reply = dispatch('submit_job', {'operation':'develop_measure','arguments':{'engine':'absent'}})
            self.assertEqual((status, reply['error']), (400, 'unknown Engine digest'))
            state.qualified.clear()
            status, reply = dispatch('submit_job', {'operation':'develop_measure','arguments':{'engine':'candidate'}})
            self.assertEqual((status, reply['error']), (400, 'scoring requires quality acceptance for the loaded build'))
            self.assertEqual(dispatch('job_status', {'job':'7-1'})[0], 400)
            self.assertFalse(dispatch.worker_active())
        state._rpc.assert_not_called()

    def test_background_pair_requires_both_arms_before_acceptance(self):
        state, entry = state_fixture()
        state.left, state.calls = 200, 1
        state._rpc = Mock()
        with state.handler(7, entry) as dispatch:
            status, reply = dispatch('submit_job', dict(operation='develop_measure', arguments=dict(engine='candidate')))
            self.assertEqual(status, 400)
            self.assertIn('both runs', reply['error'])
            status, reply = dispatch('submit_job', dict(operation='diagnostic_submit', arguments=dict(engine='candidate')))
            self.assertEqual((status, reply['error']), (400, 'unsupported background job'))
            self.assertFalse(dispatch.worker_active())
        state._rpc.assert_not_called()

    def test_refusal_after_decoding_names_logical_operation(self):
        from base64 import b64encode
        from hashlib import sha256

        state, entry = state_fixture()
        state._rpc = Mock(side_effect=ValueError('invalid fixture candidate'))
        body = b'{}'
        with state.handler(7, entry) as dispatch:
            def begin_and_upload(sha):
                _, upload = dispatch('upload_begin', dict(operation='candidate_submit', size=len(body), sha256=sha))
                ident = dict(upload=upload['upload'])
                dispatch('upload_chunk', dict(ident, offset=0, data=b64encode(body).decode()))
                return dispatch('upload_finish', ident)
            self.assertEqual(begin_and_upload(sha256(body).hexdigest())[0], 400)
            state._event.assert_called_with('tool_refused', tool='candidate_submit', error='ValueError')
            self.assertEqual(begin_and_upload('0'*64)[0], 400)
            state._event.assert_called_with('tool_refused', tool='upload_finish', error='ValueError')
        state._rpc.assert_called_once()

    def test_active_job_allows_local_candidate_and_cached_kernel_page_only(self):
        state,entry=state_fixture()
        entered, release = Event(), Event()
        rpc = Run._rpc.__get__(state)
        kernel_page = {'kernels': [{'name':'decode','calls':10,'device_ns':100}], 'next_offset':None}
        state.worker = SimpleNamespace(artifact_query=Mock(return_value=kernel_page))
        def execute(operation, args, *rest, **kw):
            if operation == 'develop_measure':
                entered.set()
                release.wait(2)
                return 200, {'status':'observed'}
            if operation == 'candidate_submit':
                return 200, {'engine':'new'}
            return rpc(operation, args, *rest, **kw)
        state._rpc = execute
        query = {'view':'kernels','identity':'a'*64}
        with state.handler(7,entry) as dispatch:
            self.assertEqual(dispatch('artifact_query', query), (200, kernel_page))
            call = {'operation':'develop_measure','arguments':{'engine':'candidate'}}
            self.assertEqual(dispatch('submit_job', call)[0], 202)
            try:
                self.assertTrue(entered.wait(1))
                self.assertEqual(dispatch('candidate_submit', {}), (200, {'engine':'new'}))
                self.assertEqual(dispatch('artifact_query', query), (200, kernel_page))
                self.assertEqual(dispatch('artifact_query', dict(query, limit=21))[1]['error'],
                                 'kernels limit must be an integer from 1 to 20')
                self.assertEqual(dispatch('artifact_query', dict(query, offset=1))[0], 409)
                self.assertEqual(dispatch('submit_job', call)[0], 409)
            finally:
                release.set()
        state.worker.artifact_query.assert_called_once()

    def test_stress_uses_verified_build_without_creating_scoring_evidence(self):
        from evolveengine import v3_level3_scoring as business
        from evolveengine.journal import Journal
        from evolveengine.v3_level3_run import CORE, WorkerResult
        from evolveengine.v3_level3_source import SourceContract

        class Worker:
            verify = staticmethod(lambda _: True)

            def __call__(self, op, engine, build, cap):
                return WorkerResult(engine.digest, op, 'built', 1, None, 'a'*64, {})

            def stress(self, engine, build, cap, pair):
                data = dict(measurement_pair=pair, measurement_inputs_sha256='b'*64,
                            timed_outputs_sha256='c'*64)
                return WorkerResult(engine.digest, 'develop_measure', 'observed', 1, build.evidence, 'd'*64, data)

        contract = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
        policy = business.natural_policy('e'*64, 'f'*64, dict.fromkeys(business.WEIGHTS, .01))
        with TemporaryDirectory() as directory, Journal(Path(directory)/'journal.sqlite') as journal:
            run = Run(journal, contract, None, Worker(), None, node_ms=None, calls=None,
                      reservations=dict.fromkeys(CORE, 100), paired_timing=True, scoring=policy)
            engine = contract.from_args({'files': {}})
            run.e0 = engine
            run.add_engine(engine)
            run.develop('develop_build', engine)
            entry = SimpleNamespace(wip=None, engine=SimpleNamespace(engine=engine.digest))
            with run.handler(1, entry) as dispatch:
                status, response = dispatch('develop_stress', {'engine':engine.digest})
                self.assertEqual((status, response['status'], response['scoring']), (200, 'observed', False))
                status, response = dispatch('develop_measure', {'engine':engine.digest})
                self.assertEqual((status, response['error']), (400, 'scoring requires quality acceptance for the loaded build'))
            self.assertTrue(run.jobs[-1]['fixed_output_stress'])
            self.assertNotIn('performance', run.jobs[-1])
            self.assertFalse(run.measurements)

    def test_unexpected_background_exception_is_terminal_and_next_job_can_succeed(self):
        state,entry=state_fixture()
        state._rpc=Mock(side_effect=[IndexError('secret'),(200,dict(status='ok'))])
        audited=[]; settled=Event()
        def audit(**row):
            if row['event']=='background_finished':
                audited.append(row); settled.set()
        args=dict(operation='confirm_performance',arguments={'engine':'candidate'})
        with state.handler(7,entry,audit=audit) as dispatch:
            for expected, code in [('failed',500),('settled',200)]:
                status,job=dispatch('submit_job',args)
                self.assertEqual(status,202)
                self.assertTrue(settled.wait(1)); settled.clear()
                status,row=dispatch('job_status',dict(job=job['job']))
                self.assertEqual((status,row['status'],row['http_status']),(200,expected,code))
                # Background may be finishing its final audit write; it is joined at context exit.
                from time import monotonic, sleep
                deadline=monotonic()+1
                while dispatch.worker_active() and monotonic()<deadline:
                    sleep(.001)
            self.assertFalse(dispatch.worker_active())
        self.assertEqual(audited[0]['error'],'IndexError')
        self.assertTrue(audited[0]['stack'])
        self.assertNotIn('secret',json.dumps(audited))

    def test_handler_revokes_stuck_tool_without_waiting_forever(self):
        state,entry=state_fixture(); entered=Event(); release=Event()
        def rpc(*_):
            entered.set(); release.wait(4); return 200,{}
        state._rpc=rpc
        with state.handler(7,entry) as dispatch:
            thread=Thread(target=dispatch,args=('facts',{}),daemon=True); thread.start()
            self.assertTrue(entered.wait(1))
        try:
            self.assertTrue(state.rpc_unsettled)
        finally:
            release.set(); thread.join(1)
        with self.assertRaises(ValueError):
            dispatch('facts',{})


class RecoveryIntegrationTests(TestCase):
    def exercise(self, watchdog_report=None, uncertain=False, stuck=False, *, failed_streams=(), late_replies=(),
                 earlier_rejection=False, terminal_rejection=False):
        from evolveengine import v3_level3_scoring as business
        from evolveengine.v3_level3_run import CORE, WorkerResult, explore
        from evolveengine.v3_level3_source import SourceContract
        from evolveengine.v3_provider import MODEL, THINK, MaxLease, MeteredLimits

        source = SourceContract({'python/sglang/srt/engine.py':b'engine = 0\n'})
        runtime = dict(pi_image='a'*64,package_lock_sha='b'*64,runner_sha='c'*64,
                       base_config_sha='d'*64,node_version='24.13.0',pi_version='1.5.2')
        launched=[]
        entered,release=Event(),Event()
        callback=None
        original_rpc=Run._rpc
        def block(state, op, *args, **kwargs):
            if op=='facts':
                entered.set(); release.wait(8)
                return 200,{}
            return original_rpc(state,op,*args,**kwargs)
        proofs=dict(isolated_state_removed=True,socket_removed=True,unchanged_install=True,
                    relay_settled=True,pi_reader_settled=True)
        class Worker:
            verify=staticmethod(lambda _:True)
            def __call__(self, op, engine, build, cap):
                return WorkerResult(engine.digest,op,'built' if build is None else 'valid',1,
                                    None if build is None else build.evidence,
                                    ('a' if build is None else 'b')*64,{})

        def launcher(engine, snapshot, prompt, gate, **_):
            nonlocal callback
            launched.append(prompt)
            if failed_streams and len(launched) <= len(failed_streams):
                request = canonical(dict(model=MODEL, stream=True, thinking=THINK, reasoning_effort='max',
                                         max_tokens=128, messages=[dict(role='user', content='fixture')]))
                status, _, body = gate.dispatch('/v1/chat/completions', request, f'Bearer {gate.token}')
                self.assertEqual(status, 400)
                self.assertNotIn(b'partial-fixture-output', body)
                return dict(proofs, pi_exit=0, pi_errors=1)
            if late_replies:
                if len(launched) <= len(late_replies):
                    usage = late_replies[len(launched)-1]
                    if earlier_rejection:
                        gate.provider.rejections.append(dict(dispatched=False, reason='malformed_request'))
                    gate.provider.rows.append(dict(result='complete', finish='stop', usage=usage))
                    if terminal_rejection:
                        gate.provider.latest_rejection = dict(dispatched=False, reason='token_reservation')
                    return dict(proofs, pi_exit=0, pi_errors=2 if earlier_rejection else 1, pi_request_timed_out=True)
                return dict(proofs, pi_exit=1)
            if len(launched) == 1 and watchdog_report is not None:
                if stuck:
                    callback=Thread(target=gate.dispatch,args=('/rpc/facts',b'{}',None),daemon=True)
                    callback.start()
                    self.assertTrue(entered.wait(1))
                if uncertain:
                    gate.provider.rows.append(dict(result='upstream_transport',usage='usage_uncertain'))
                return {**proofs,'watchdog_fault':'relay_unavailable','pi_exit':-1,**watchdog_report}
            self.assertEqual(gate.dispatch('/rpc/finish_exploration',canonical(dict(engine=engine.digest)),None)[0],200)
            return dict(proofs,pi_exit=0)

        def lease_factory(limits, segment, fragments):
            if failed_streams:
                body = failed_streams[segment - 1] if segment <= len(failed_streams) else b''
                return MaxLease(limits, lambda *_: nullcontext(body.splitlines(keepends=True)),
                                fingerprint='locked')
            return SimpleNamespace(rows=[], rejections=[], latest_rejection=None, spent_input=0, spent_output=0)

        with TemporaryDirectory() as folder:
            root=Path(folder)/'run'
            def run():
                return explore(root,source,Worker(),launcher,lease_factory,
                    runtime,'fixture',MeteredLimits(None,None,None,None,393216),node_ms=None,calls=None,
                    reservations=dict.fromkeys(CORE,100), continuous=bool(late_replies),
                    paired_timing=bool(late_replies),
                    scoring=business.natural_policy('c'*64, 'd'*64, dict.fromkeys(business.WEIGHTS,.01)) if late_replies else None)
            if stuck:
                try:
                    with patch.object(Run,'_rpc',new=block):
                        with self.assertRaisesRegex(RuntimeError,'operator reconciliation'):
                            run()
                    self.assertFalse((root/'result.json').exists())
                    outcome=json.loads((root/'runtime-quarantine.json').read_bytes())
                finally:
                    release.set()
                    if callback:
                        callback.join(1)
            else:
                outcome=run()
        return launched,outcome

    def test_verified_cleanup_allows_recovery_from_durable_checkpoint(self):
        starts, result=self.exercise({'transport_fault':'EOFError'})
        self.assertEqual(len(starts),2)
        self.assertEqual(result['status'],'delivered')
        self.assertEqual(result['segments'][0]['entry']['engine'],result['segments'][1]['entry']['engine'])
        self.assertTrue(next(row for row in result['events'] if row['operation']=='guest_watchdog')['cleanup_verified'])

    def test_sse_eof_recovers_from_checkpoint_and_keeps_failed_charge(self):
        partial = b'data: {"model":"deepseek-flash","system_fingerprint":"locked","choices":[{"delta":{"content":"partial-fixture-output"}}]}\n\n'
        with patch('evolveengine.v3_level3_run.sleep') as backoff:
            starts, result = self.exercise(failed_streams=(partial,))
        self.assertEqual(len(starts), 2)
        self.assertEqual(result['status'], 'delivered')
        failed, resumed = result['segments']
        self.assertEqual(failed['entry'], resumed['entry'])
        self.assertEqual(failed['provider_rejections'][0]['verification_code'], 'sse_eof_before_done')
        self.assertEqual(result['wallet']['requests'], 1)
        self.assertEqual(result['wallet']['output'], 128)
        backoff.assert_called_once_with(5)

    def test_repeated_sse_eof_pauses_at_existing_failure_limit(self):
        partial = b'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"partial-fixture-output"}}]}\n\n'
        with patch('evolveengine.v3_level3_run.sleep') as backoff:
            starts, result = self.exercise(failed_streams=(partial,) * 3)
        self.assertEqual(len(starts), 3)
        self.assertEqual(result['stop_cause'], 'repeated_failure_paused')
        self.assertEqual(result['wallet']['requests'], 3)
        self.assertEqual(result['wallet']['output'], 3 * 128)
        self.assertEqual([item.args[0] for item in backoff.call_args_list], [5, 10])

    def test_malformed_sse_still_pauses_with_a_specific_cause(self):
        with patch('evolveengine.v3_level3_run.sleep') as backoff:
            starts, result = self.exercise(failed_streams=(b'data: invalid-json\n\n',))
        self.assertEqual(len(starts), 1)
        self.assertEqual(result['stop_cause'], 'upstream_verification')
        self.assertEqual(result['segments'][0]['provider_rejections'][0]['verification_code'], 'sse_invalid_json')
        backoff.assert_not_called()

    def test_late_settled_broker_reply_recovers_a_pi_timeout(self):
        with patch('evolveengine.v3_level3_run.sleep'):
            starts, result = self.exercise(late_replies=('settled',))
        self.assertEqual(len(starts), 2)
        recoveries = [row for row in result['events'] if row['operation'] == 'pi_request_timeout']
        self.assertEqual(len(recoveries), 1)
        self.assertEqual(result['segments'][0]['entry']['engine'], result['segments'][1]['entry']['engine'])

    def test_pi_timeout_can_recover_after_an_earlier_error_and_rejection(self):
        with patch('evolveengine.v3_level3_run.sleep'):
            starts, result = self.exercise(late_replies=('settled',), earlier_rejection=True)
        self.assertEqual(len(starts), 2)
        self.assertTrue(any(row['operation'] == 'pi_request_timeout' for row in result['events']))

    def test_latest_rejection_is_not_confused_with_earlier_success(self):
        starts, result = self.exercise(late_replies=('settled',), earlier_rejection=True, terminal_rejection=True)
        self.assertEqual(len(starts), 1)
        self.assertEqual(result['stop_cause'], 'resource_limit')

    def test_late_broker_reply_without_resolved_charge_cannot_recover(self):
        starts, result = self.exercise(late_replies=('usage_uncertain',))
        self.assertEqual(len(starts), 1)
        self.assertEqual(result['stop_cause'], 'usage_uncertain')

    def test_repeated_late_broker_replies_do_not_count_as_progress(self):
        with patch('evolveengine.v3_level3_run.sleep'):
            starts, result = self.exercise(late_replies=('settled',) * 4)
        self.assertEqual(len(starts), 3)
        self.assertEqual(result['stop_cause'], 'repeated_failure_paused')

    def test_unsettled_relay_pauses_instead_of_resuming(self):
        starts, result=self.exercise({'relay_settled':False})
        self.assertEqual(len(starts),1)
        self.assertEqual(result['stop_cause'],'trusted_rpc_unsettled')

    def test_watchdog_does_not_retry_an_unsettled_model_charge(self):
        starts, result=self.exercise({},uncertain=True)
        self.assertEqual(len(starts),1)
        self.assertEqual(result['stop_cause'],'usage_uncertain')

    def test_inflight_host_callback_leaves_quarantine_not_a_new_segment(self):
        starts, result=self.exercise({'relay_settled':False},stuck=True)
        self.assertEqual(len(starts),1)
        self.assertEqual(result['stop_cause'],'trusted_rpc_unsettled')
        self.assertEqual(result['watchdog_fault'],'relay_unavailable')


class DiagnosticAndWorkerLossTests(TestCase):
    def test_diagnostic_submit_rejects_syntax_error_before_worker_dispatch(self):
        from evolveengine import v3_level3_scoring as business
        from evolveengine.journal import Journal
        from evolveengine.v3_level3_run import CORE, WorkerResult
        from evolveengine.v3_level3_source import SourceContract

        diagnose_calls = []

        class Worker:
            verify = staticmethod(lambda _: True)

            def __call__(self, op, engine, build, cap):
                return WorkerResult(engine.digest, op, 'built', 1, None, 'a' * 64, {})

            def diagnose(self, engine, build, source, cap):
                diagnose_calls.append(source)
                return WorkerResult(
                    engine.digest, 'develop_diagnostic', 'completed_non_scoring', 2,
                    build.evidence, 'b' * 64,
                    dict(stdout='ok\n', non_scoring=True, verified_removed=True),
                )

        contract = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
        policy = business.natural_policy('e' * 64, 'f' * 64, dict.fromkeys(business.WEIGHTS, .01))
        with TemporaryDirectory() as directory, Journal(Path(directory) / 'journal.sqlite') as journal:
            run = Run(
                journal, contract, None, Worker(), None, node_ms=10_000, calls=10,
                reservations=dict.fromkeys(CORE | {'develop_diagnostic'}, 100),
                paired_timing=True, scoring=policy,
            )
            engine = contract.from_args({'files': {}})
            run.e0 = engine
            run.add_engine(engine)
            run.develop('develop_build', engine)
            left_before, calls_before = run.left, run.calls
            entry = SimpleNamespace(wip=None, engine=SimpleNamespace(engine=engine.digest))
            with run.handler(1, entry) as dispatch:
                bad_src = 'import time\nLOG = []double = None\n'
                status, reply = dispatch('diagnostic_submit', {'engine': engine.digest, 'source': bad_src})
                self.assertEqual(status, 400)
                self.assertEqual(reply['status'], 'denied')
                self.assertIn('syntax error line 2', reply['error'].lower())
                self.assertFalse(run.worker_invalid)
                self.assertEqual((run.left, run.calls), (left_before, calls_before))
                self.assertEqual(diagnose_calls, [])

                good_src = 'import time\nLOG = []\nprint("ok")\n'
                status_ok, reply_ok = dispatch('diagnostic_submit', {'engine': engine.digest, 'source': good_src})
                self.assertEqual(status_ok, 200)
                self.assertEqual(reply_ok['status'], 'completed_non_scoring')
                self.assertEqual(len(diagnose_calls), 1)

    def test_worker_diagnose_rejects_syntax_error_without_quarantine(self):
        from evolveengine.v3_level3_worker import NativeWorker
        from evolveengine.v3_level3_source import SourceContract

        with TemporaryDirectory() as directory:
            root = Path(directory) / 'worker'
            contract = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
            engine = contract.from_args({'files': {}})
            diag_launch = Mock()
            diag = SimpleNamespace(maximum_script=2 << 20, launch=diag_launch)
            worker = NativeWorker(root, contract, Mock(), Mock(), exclusive=Mock(), collect=Mock(), diagnostic=diag)
            build = SimpleNamespace(engine=engine.digest, operation='develop_build', status='built', evidence='a' * 64)
            worker.verify = Mock(return_value=True)
            worker.deployments[build.evidence] = SimpleNamespace(candidate=engine.digest)

            with self.assertRaisesRegex(ValueError, 'not a single Python source file'):
                worker.diagnose(engine, build, 'LOG = []double = None\n', 20_000)

            self.assertFalse(worker.quarantined)
            diag_launch.assert_not_called()
            self.assertEqual(list(root.glob('job-*')), [])

    def test_worker_invalid_terminates_gateway_immediately_without_extra_model_calls(self):
        from evolveengine import v3_level3_scoring as business
        from evolveengine.v3_level3_run import CORE, WorkerResult, explore
        from evolveengine.v3_level3_source import SourceContract
        from evolveengine.v3_level3_worker_channel import WorkerChannelError
        from evolveengine.v3_provider import MODEL, THINK, MaxLease, MeteredLimits

        source = SourceContract({'python/sglang/srt/engine.py': b'engine = 0\n'})
        runtime = dict(
            pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
            base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2',
        )

        class FailingDiagWorker:
            verify = staticmethod(lambda _: True)

            def __call__(self, op, engine, build, cap):
                if op == 'develop_build':
                    return WorkerResult(engine.digest, op, 'built', 1, None, '1' * 64, {})
                if op == 'develop_quality':
                    return WorkerResult(engine.digest, op, 'valid', 1, build.evidence, '2' * 64, {})
                raise AssertionError(op)

            def diagnose(self, engine, build, script, cap):
                raise WorkerChannelError('Worker channel stopped during request or execution')

        upstream_calls = []

        def provider_factory(limits, segment, parts):
            def upstream(*args):
                upstream_calls.append(args)
                return nullcontext([b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n', b'data: [DONE]\n\n'])
            return MaxLease(limits, upstream, fingerprint='locked')

        observed = {}

        def launcher(engine, harness, prompt, gateway, seconds=None, draft=None):
            # Trigger WorkerChannelError during diagnostic_submit
            code_fail, _, body_fail = gateway.dispatch(
                '/rpc/diagnostic_submit',
                json.dumps({'engine': engine.digest, 'source': 'print(1)\n'}).encode(),
                None,
            )
            observed['diag_code'] = code_fail
            observed['diag_body'] = json.loads(body_fail)
            # Subsequent RPC must return explicit 409 worker_unavailable (not 403 denied)
            code_rpc, _, body_rpc = gateway.dispatch('/rpc/facts', b'{}', None)
            observed['rpc_code'] = code_rpc
            observed['rpc_body'] = json.loads(body_rpc)
            # Subsequent model request must short-circuit with SSE finish_reason=stop without hitting upstream
            code_chat, ctype_chat, body_chat = gateway.dispatch(
                '/v1/chat/completions',
                json.dumps({'model': MODEL, 'messages': [{'role': 'user', 'content': 'hi'}]}).encode(),
                'Bearer ' + gateway.token,
            )
            observed['chat_code'] = code_chat
            observed['chat_ctype'] = ctype_chat
            observed['chat_body'] = body_chat.decode()
            return dict(
                pi_exit=0, pi_errors=0, isolated_state_removed=True, socket_removed=True,
                unchanged_install=True, relay_settled=True, pi_reader_settled=True,
                timed_out=False, gateway_events=list(gateway.events),
            )

        policy = business.natural_policy('e' * 64, 'f' * 64, dict.fromkeys(business.WEIGHTS, .01))
        with TemporaryDirectory() as directory:
            result = explore(
                Path(directory) / 'run', source, FailingDiagWorker(), launcher, provider_factory,
                runtime, 'prompt', MeteredLimits(None, None, None, None, 393216),
                node_ms=None, calls=None,
                reservations=dict.fromkeys(CORE | {'develop_diagnostic'}, 100),
                paired_timing=True, scoring=policy, continuous=True,
            )
        self.assertEqual(observed['diag_code'], 500)
        self.assertEqual(observed['rpc_code'], 409)
        self.assertEqual(observed['rpc_body']['status'], 'worker_unavailable')
        self.assertEqual((observed['chat_code'], observed['chat_ctype']), (200, 'text/event-stream'))
        self.assertIn('"finish_reason":"stop"', observed['chat_body'])
        self.assertEqual(upstream_calls, [])
        self.assertEqual(result['stop_cause'], 'worker_uncertain')
        self.assertEqual(len(result['segments']), 1)
