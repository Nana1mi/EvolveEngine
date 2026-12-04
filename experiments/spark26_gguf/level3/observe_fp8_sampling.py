"""Observe independent FP8 draws using the registered service sampler."""
import json
from pathlib import Path
from secrets import randbits
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

import numeric


def main():
    plan = json.loads(Path(__file__).with_name('sampling-only.json').read_bytes())
    end = monotonic() + 360
    client = build_opener(ProxyHandler({}))
    while monotonic() < end:
        try:
            with client.open('http://127.0.0.1:30091/health', timeout=2) as response:
                if response.status == 200:
                    break
        except OSError:
            sleep(.25)
    else:
        raise RuntimeError('no candidate health witness')
    batch = plan['batch_size']
    for case in sorted(plan['cases'], key=int):
        prefix = plan['cases'][case]
        sequences = []
        for start in range(0, plan['samples'], batch):
            rids = [uuid4().hex for _ in range(min(batch, plan['samples'] - start))]
            params = [dict(plan['sampling'], max_new_tokens=3, ignore_eos=False,
                           sampling_seed=randbits(63)) for _ in rids]
            with numeric.call('generate', dict(rid=rids, input_ids=[prefix] * len(rids), sampling_params=params)) as reply:
                rows = json.load(reply)
            if type(rows) is not list or len(rows) != len(rids):
                raise ValueError('missing sampled requests')
            by_id = {row['meta_info']['id']: row for row in rows}
            if by_id.keys() != set(rids):
                raise ValueError('sample request identities differ')
            for rid in rids:
                row = by_id[rid]
                ids, meta = row['output_ids'], row['meta_info']
                if meta['prompt_tokens'] != len(prefix) or meta['completion_tokens'] != len(ids):
                    raise ValueError('sample token accounting differs')
                sequences.append(ids)
        numeric.emit('sampling', case=int(case), sequences=sequences)


if __name__ == '__main__':
    main()
