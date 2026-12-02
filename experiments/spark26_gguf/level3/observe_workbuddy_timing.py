"""Versioned client-side timing of independently registered requests."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import isfinite
import json
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns
from urllib.request import Request, ProxyHandler, build_opener
from uuid import uuid4



def fingerprint(ids):
    return sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def merge_stream_output(previous, emitted, completion_tokens, *, final=False):
    """Reconstruct SGLang cumulative or incremental output_ids without gaps."""
    if (type(completion_tokens) is not int or completion_tokens < len(previous)
            or not isinstance(emitted, list) or any(type(token) is not int for token in emitted)):
        raise ValueError('invalid streamed output token sequence')
    delta = completion_tokens - len(previous)
    if delta == 0:
        # Cumulative streams repeat the full prefix; incremental streams may
        # emit an empty terminal frame (or repeat the already-seen final token).
        if emitted == previous or not emitted or (final and emitted == previous[-len(emitted):]):
            return previous
        raise ValueError('stream emitted tokens without advancing completion_tokens')
    if len(emitted) == completion_tokens:
        if emitted[:len(previous)] != previous:
            raise ValueError('cumulative output_ids changed an earlier token')
        return emitted.copy()
    if len(emitted) == delta:
        return previous + emitted
    raise ValueError('output_ids do not match cumulative completion_tokens or incremental delta '
                     f'(confirmed={len(previous)}, reported={completion_tokens}, ids={len(emitted)}, final={final})')


def speculation(meta):
    keys = ('spec_num_correct_drafts', 'spec_num_proposed_drafts', 'spec_verify_ct', 'spec_accept_rate')
    if not any(key in meta for key in keys):
        return None
    accepted, proposed, verifies, rate = (meta.get(key) for key in keys)
    if (not all(type(x) is int and x >= 0 for x in (accepted, proposed, verifies))
            or accepted > proposed
            or (proposed > 0 and verifies < 1)
            or (proposed == 0 and accepted != 0)):
        raise ValueError('invalid server-reported speculative metrics')
    if rate is not None:
        if type(rate) not in (float, int) or not isfinite(rate) or not (-1e-6 <= float(rate) <= 1.0 + 1e-6):
            raise ValueError('invalid server-reported speculative accept rate')
        if proposed > 0 and abs(float(rate) - accepted / proposed) > 1e-4:
            raise ValueError('server-reported speculative accept rate disagrees with integer counts')
    return dict(accepted=accepted, proposed=proposed, verifies=verifies)


def request(ids, out, gate, *, client=None, clock=perf_counter_ns, natural_eos=False, answer_codec=None, retain_ids=False, quality_only=False, record_itl=False, delay_s=0.0):
    rid = uuid4().hex
    n = len(ids)
    body = dict(rid=rid, input_ids=ids, stream=True,
                sampling_params=dict(temperature=0, ignore_eos=not natural_eos, max_new_tokens=out))
    message = Request('http://127.0.0.1:30091/generate', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    client = build_opener(ProxyHandler({})) if client is None else client
    gate.wait(timeout=10)
    if delay_s > 0:
        from time import sleep
        sleep(delay_s)
    start = clock()
    first = second = last = finish = done = None
    first_chunk_tokens = 0
    second_chunk_tokens = None
    answer = reasoning_end = None
    count = 0
    output_pin = spec_metrics = reason = None
    cached_tokens = None
    reconstructed = []
    pending = []  # unconfirmed cumulative prefix on non-timed, quality-only E0 streams
    itls_ns = []
    chunk_latencies_ns = []
    decode_intervals = []
    with client.open(message, timeout=360 if n >= 32768 else 300) as reply:
        if reply.status != 200 or reply.headers.get_content_type() != 'text/event-stream':
            raise ValueError('invalid timing SSE status or content type')
        while line := reply.readline(1 << 20):
            if len(line) == (1 << 20):
                raise ValueError('oversized timing SSE frame')
            if not line.startswith(b'data:'):
                continue
            timestamp = clock()
            data = line[5:].strip()
            if done is not None:
                raise ValueError('unexpected SSE data after DONE')
            if data == b'[DONE]':
                done = timestamp
                if retain_ids:
                    continue  # consume to EOF; no trailing data events are legal
                break
            row = json.loads(data)
            meta = row['meta_info']
            produced = meta['completion_tokens']
            if cached_tokens is None and type(meta.get('cached_tokens')) is int:
                cached_tokens = meta['cached_tokens']
            if (finish is not None or meta['id'] != rid or meta['prompt_tokens'] != n
                    or type(produced) is not int or not count <= produced <= out):
                raise ValueError('invalid timing stream identity or token count')
            termination = meta.get('finish_reason')
            emitted = row.get('output_ids')
            # E0's non-incremental interim frame can reference a mutable list:
            # serialized IDs may lead that frame's count. Quarantine the preview;
            # every token must later be witnessed at the corresponding count.
            # This never licenses a fabricated EOS, a missing delta, or a TTFT.
            if quality_only and natural_eos and retain_ids and isinstance(emitted, list) and len(emitted) > produced:
                if (termination is not None or len(emitted) > out or emitted[:len(reconstructed)] != reconstructed
                        or emitted[:min(len(pending),len(emitted))] != pending[:min(len(pending),len(emitted))]
                        or not all(type(t) is int and 0 <= t < 131072 for t in emitted)):
                    raise ValueError('invalid cumulative output preview')
                if len(emitted) > len(pending):
                    pending = emitted.copy()
                emitted = emitted[:produced]
            reconstructed = merge_stream_output(reconstructed, emitted, produced, final=termination is not None)
            if pending:
                common = min(len(reconstructed),len(pending))
                if reconstructed[:common] != pending[:common] or (termination is not None and common < len(pending)):
                    raise ValueError('output preview not confirmed on the same stream')
                if common == len(pending):
                    pending = []
            if produced > count:
                if first is None:
                    first = timestamp
                    first_chunk_tokens = produced
                elif record_itl and last is not None:
                    if second is None:
                        second = timestamp
                        second_chunk_tokens = produced
                    delta_tok = produced - count
                    chunk_lat = timestamp - last
                    chunk_latencies_ns.append(chunk_lat)
                    decode_intervals.append((last, timestamp, delta_tok))
                    per_tok = chunk_lat / delta_tok
                    itls_ns.extend([per_tok] * delta_tok)
                last = timestamp
                count = produced
                if answer_codec is not None and answer is None:
                    if reasoning_end is None and 4 in reconstructed:
                        reasoning_end = reconstructed.index(4)
                    if reasoning_end is not None and answer_codec.decode(
                            reconstructed[reasoning_end+1:],skip_special_tokens=True).strip():
                        answer = timestamp
            if termination is not None:
                reason = termination['type']
                normal = (natural_eos and reason == 'stop' and 0 < count <= out
                          and type(termination.get('matched')) is int and termination['matched'] == 1 and reconstructed[-1] == 1)
                if (not normal and (reason != 'length' or count != out)) or len(reconstructed) != count:
                    raise ValueError('invalid timing stream termination')
                output_pin = fingerprint(reconstructed)
                spec_metrics = speculation(meta)
                finish = timestamp
    if not (first and last and finish and done and start < first <= last <= finish <= done
            and 1 <= first_chunk_tokens <= count
            and (quality_only or (first < last if count > first_chunk_tokens else first == last))):
        raise ValueError('incomplete timing stream')
    result = dict(rid=rid, input=n, output=count, sha256=output_pin, input_sha256=fingerprint(ids), start_ns=start,
                  first_ns=first, last_ns=last, done_ns=done, first_token_unambiguous=True,
                  first_chunk_tokens=first_chunk_tokens, stream_complete=True,
                  reported_speculation=spec_metrics)
    if natural_eos:
        result.update(finish_reason=reason, output_cap=out)
    if retain_ids:
        if not natural_eos or any(not 0 <= t < 131072 for t in reconstructed) or 1 in reconstructed[:-1] or (reason == 'stop' and reconstructed[-1] != 1):
            raise ValueError('invalid observed vocabulary or tokens after EOS')
        result['observed_ids'] = reconstructed
        result['observed_finish'] = termination
    if answer_codec is not None:
        result['visible_answer_ns'] = answer
    if record_itl:
        result['cached_tokens'] = 0 if cached_tokens is None else cached_tokens
        if second is not None:
            result['second_ns'] = second
            result['second_chunk_tokens'] = second_chunk_tokens
        if itls_ns:
            ordered = sorted(itls_ns)
            idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
            result['p95_itl_ms'] = ordered[idx] / 1e6
            if len(itls_ns) >= 8:
                qlen = len(itls_ns) // 4
                result['progress_tpot_quartiles_ms'] = [
                    sum(itls_ns[i * qlen:(i + 1) * qlen if i < 3 else len(itls_ns)])
                    / ((qlen if i < 3 else (len(itls_ns) - 3 * qlen)) * 1e6)
                    for i in range(4)
                ]
        else:
            result['p95_itl_ms'] = 0.0
        if chunk_latencies_ns:
            c_ord = sorted(chunk_latencies_ns)
            c95 = min(len(c_ord) - 1, int(0.95 * (len(c_ord) - 1)))
            c99 = min(len(c_ord) - 1, int(0.99 * (len(c_ord) - 1)))
            result['chunk_p95_ms'] = c_ord[c95] / 1e6
            result['chunk_p99_ms'] = c_ord[c99] / 1e6
        else:
            result['chunk_p95_ms'] = 0.0
            result['chunk_p99_ms'] = 0.0
        result['_decode_intervals'] = decode_intervals
    return result


def build_wave_decode_curve(results, *, target_bin_s=2.0, max_bins=48):
    """Build elapsed-time vs active Decode Batch Size + associated per-lane TPS curve."""
    if not results:
        return []
    wave_start = min(r['start_ns'] for r in results)
    wave_end = max(r['done_ns'] for r in results)
    span_ns = max(1, wave_end - wave_start)
    bin_ns = 1_000_000_000 if span_ns < 16_000_000_000 else int(round(target_bin_s * 1_000_000_000))
    if (span_ns + bin_ns - 1) // bin_ns > max_bins:
        bin_ns = (span_ns + max_bins - 1) // max_bins
    num_bins = max(1, (span_ns + bin_ns - 1) // bin_ns)
    curve = []
    for b in range(num_bins):
        b0 = wave_start + b * bin_ns
        b1 = min(wave_end, b0 + bin_ns)
        dt_ns = max(1, b1 - b0)
        dt_s = dt_ns / 1e9
        inf_ns = sum(max(0, min(b1, r['done_ns']) - max(b0, r['start_ns'])) for r in results)
        dec_ns = 0
        dec_tok = 0.0
        for r in results:
            for t0, t1, dtok in (r.get('_decode_intervals') or ()):
                if t1 > t0:
                    ov = min(b1, t1) - max(b0, t0)
                    if ov > 0:
                        dec_ns += ov
                        dec_tok += dtok * (ov / (t1 - t0))
        active_inflight = inf_ns / dt_ns
        active_decode = dec_ns / dt_ns
        total_decode_tps = dec_tok / dt_s
        per_lane_tps = (dec_tok / (dec_ns / 1e9)) if dec_ns > 0 else 0.0
        curve.append(dict(
            t_s=round(((b0 + b1) * 0.5 - wave_start) / 1e9, 3),
            dt_s=round(dt_s, 3),
            active_inflight=round(active_inflight, 3),
            active_decode=round(active_decode, 3),
            total_decode_tps=round(total_decode_tps, 3),
            per_lane_tps=round(per_lane_tps, 3),
        ))
    return curve


def _wait_ready(timeout=360):
    from time import monotonic, sleep
    end = monotonic() + timeout
    client = build_opener(ProxyHandler({}))
    while monotonic() < end:
        try:
            with client.open('http://127.0.0.1:30091/health', timeout=2) as reply:
                if reply.status == 200:
                    return
        except OSError:
            sleep(0.25)
    raise RuntimeError('no candidate health witness')


def main():
    root = Path('/observer')
    plan = json.loads((root / 'workload.json').read_bytes())
    inputs = json.loads((root / 'inputs.json').read_bytes())
    _wait_ready(360)
    codec = None
    if plan.get('w3_visible_answer') == 'spark_after_reasoning_end':
        from tokenizers import Tokenizer

        codec = Tokenizer.from_file('/model/tokenizer.json')
        if codec.encode('</think>',add_special_tokens=False).ids != [4]:
            raise ValueError('unexpected Spark reasoning boundary')
    scene_warm = plan.get('scene_warm_waves') or {}
    for scene, shape in plan['scenes'].items():
        warm_n = scene_warm.get(scene, plan['warm_waves'])
        for turn, wave in enumerate(inputs[scene]):
            bounds = plan.get('w3_input_range') if scene == 'W3' else None
            ranges=plan['lane_ranges'][scene] if 'lane_ranges' in plan else [bounds or (n,n) for n,_ in shape]
            if len(wave)!=len(shape) or len(ranges)!=len(shape) or any(not lo<=len(ids)<=hi for ids,(lo,hi) in zip(wave,ranges)):
                raise ValueError('timing inputs no longer match request shapes')
            with ThreadPoolExecutor(max_workers=len(shape)) as pool:
                gate = Barrier(len(shape))
                wb = bool(plan.get('workbuddy_sla'))
                wb_v2 = bool(plan.get('workbuddy_v2'))
                jobs = [pool.submit(request, ids, out, gate, natural_eos=plan.get('timing_mode') == 'natural_eos',
                                    answer_codec=codec if (scene=='W3' and not wb) else None,
                                    retain_ids=bool(plan.get('replay_protocol')), record_itl=wb,
                                    delay_s=(0.7 if (wb_v2 and scene == 'W4' and lane >= 6) else 0.0))
                        for lane, (ids, (_, out)) in enumerate(zip(wave, shape))]
                results = [job.result() for job in jobs]
            row_out = dict(scene=scene, index=turn, timed=turn >= warm_n, requests=results)
            if wb:
                row_out['decode_curve'] = build_wave_decode_curve(results)
                for r in results:
                    r.pop('_decode_intervals', None)
            print(json.dumps(row_out), flush=True)


if __name__ == '__main__':
    main()
