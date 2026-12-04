"""Run registered FP8 timing requests through the trusted streaming parser."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns
from urllib.request import ProxyHandler, Request, build_opener

def checked_sampling(params):
    """Validate the effective stochastic sampler without inheriting model defaults."""
    ranges = {'temperature': (1e-6, float('inf')), 'top_p': (0, 1), 'min_p': (0, 1),
              'repetition_penalty': (0, 2), 'presence_penalty': (-2, 2), 'frequency_penalty': (-2, 2)}
    if type(params) is not dict or set(params) != {*ranges, 'top_k'}:
        raise ValueError('expected the registered stochastic sampling parameters')
    for name, (lo, hi) in ranges.items():
        value = params[name]
        if type(value) not in (int, float) or not lo <= value <= hi or value == float('inf'):
            raise ValueError(f'invalid registered {name}')
    if params['top_p'] == 0 or params['repetition_penalty'] == 0:
        raise ValueError('registered top_p and repetition_penalty must be positive')
    top_k = params['top_k']
    if type(top_k) is not int or not (top_k == -1 or top_k >= 2):
        raise ValueError('registered top_k must allow stochastic sampling')
    return params.copy()


class SamplingClient:
    def __init__(self, sampling):
        self.sampling = checked_sampling(sampling)
        self.client = build_opener(ProxyHandler({}))

    def open(self, message, *, timeout):
        body = json.loads(message.data)
        controlled = body['sampling_params']
        controlled.update(self.sampling)
        message = Request(message.full_url, json.dumps(body).encode(), dict(message.header_items()))
        return self.client.open(message, timeout=timeout)


class ChunkProgressClient(SamplingClient):
    """Record SSE delivery times on the same client clock as the timing receipt."""
    def __init__(self, sampling):
        super().__init__(sampling)
        self.progress = []
        self.frame_ns = None

    @contextmanager
    def open(self, message, *, timeout):
        with super().open(message, timeout=timeout) as response:
            self.response = response
            yield self

    @property
    def status(self):
        return self.response.status

    @property
    def headers(self):
        return self.response.headers

    def readline(self, limit):
        line = self.response.readline(limit)
        if line.startswith(b'data:') and len(line) < limit:
            self.frame_ns = perf_counter_ns()
            data = line[5:].strip()
            if data != b'[DONE]':
                count = json.loads(data)['meta_info']['completion_tokens']
                if type(count) is int and count > (self.progress[-1][1] if self.progress else 0):
                    self.progress.append([self.frame_ns, count])
        return line

    def clock(self):
        if self.frame_ns is None:
            return perf_counter_ns()
        timestamp, self.frame_ns = self.frame_ns, None
        return timestamp


def measure_request(ids, out, gate, *, sampling, natural_eos=False):
    from observe_text_timing import request

    client = ChunkProgressClient(sampling)
    row = request(ids, out, gate, client=client, clock=client.clock, natural_eos=natural_eos)
    row['chunk_progress'] = client.progress
    return row


def main():
    from observe_timing import wait_ready

    root = Path('/observer')
    plan = json.loads((root / 'workload.json').read_bytes())
    inputs = json.loads((root / 'inputs.json').read_bytes())
    sampling = checked_sampling(plan['input_plan']['sampling'])
    wait_ready()
    for scene, shape in plan['scenes'].items():
        for turn, wave in enumerate(inputs[scene]):
            if [len(ids) for ids in wave] != [length for length, _ in shape]:
                raise ValueError('timing inputs no longer match request shapes')
            with ThreadPoolExecutor(max_workers=len(shape)) as pool:
                gate = Barrier(len(shape))
                jobs = [pool.submit(measure_request, ids, out, gate, sampling=sampling,
                                    natural_eos=plan.get('timing_mode') == 'natural_eos')
                        for ids, (_, out) in zip(wave, shape)]
                results = [job.result() for job in jobs]
            row = dict(scene=scene, index=turn, timed=turn >= plan['warm_waves'], requests=results)
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
