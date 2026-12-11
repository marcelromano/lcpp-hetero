#!/usr/bin/env python3
"""Compare full vocabulary logits for the F-512 forced batch/rollback cells.

Each probe is compiled against the headers of the libraries that it uses.
The corresponding LD_LIBRARY_PATH includes that build's libllama/libggml.
    repro-gdn-logits.py OUT (--capture NAME PROBE LIBS MODEL | --compare)
Capture `sealed-a`, `sealed-b`, and `candidate` into fresh subdirectories.
"""

from array import array
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

SHAPES = {'singleton': 5, 'verify-no-rollback': 4, 'verify-rollback': 4, 'after-reject': 2}
BASE = [561, 5122, 364, 7803, 220]


def capture(out, name, probe, libs, model):
    dst = out / name
    dst.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith('PROBE_')}
    env.update(PROBE_LOGITS_DIR=str(dst.resolve()), CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='',
               ROCR_VISIBLE_DEVICES='', LD_LIBRARY_PATH=libs + ':' + env.get('LD_LIBRARY_PATH', ''))
    with (dst / 'stdout.log').open('wb') as stdout, (dst / 'stderr.log').open('wb') as stderr:
        subprocess.run([str(Path(probe).resolve()), model], env=env, stdout=stdout, stderr=stderr, check=True)


def load(path):
    log = (path / 'stdout.log').read_text()
    if not re.search(r'^kind=2 n_rs_seq=3 prompt=351 ', log, re.M):
        raise ValueError(f'{path}: missing replay cell')
    metadata = re.findall(r'^shape=([\w-]+) rows=(\d+) vocab=(\d+)$', log, re.M)
    if len(metadata) != len(SHAPES) or {s: int(n) for s, n, _ in metadata} != SHAPES:
        raise ValueError(f'{path}: missing/incompatible shapes')
    result = {}
    for shape, rows, vocab in metadata:
        rows, vocab = int(rows), int(vocab)
        source = path / f'{shape}.f32'
        if vocab <= max(BASE) or source.stat().st_size != rows * vocab * 4:
            raise ValueError(f'{source}: invalid length')
        with source.open('rb') as f:
            for row in range(rows):
                values = array('f')
                values.fromfile(f, vocab)
                if not all(map(math.isfinite, values)):
                    raise ValueError(f'{source}: non-finite logits in row {row}')
                result[shape, row] = values
    return result


def delta(reference, compared):
    max_abs, sum_sq, norm = 0.0, 0.0, 0.0
    for a, b in zip(reference, compared, strict=True):
        d = abs(a-b)
        max_abs, sum_sq, norm = max(d, max_abs), sum_sq + d*d, norm + a*a
    if not norm:
        raise ValueError('degenerate reference logits')
    return [max_abs, sum_sq/norm]


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def compare(out):
    a, repeat, cand = (load(out / name) for name in ('sealed-a', 'sealed-b', 'candidate'))
    failures, rows = [], {}
    for (shape, row), ref in a.items():
        key = shape, row
        target = BASE[row + 3 if shape == 'after-reject' else row]
        ids = [argmax(values) for values in (ref, repeat[key], cand[key])]
        aa = delta(ref, repeat[key])
        ab = delta(ref, cand[key])
        # Two times the observed repeat variation, independently per metric and
        # row. Deterministic A/A means a zero budget; never absorb a top-1 change.
        limit = [2 * x for x in aa]
        name = f'{shape}/{row}'
        rows[name] = dict(expected_top1=target, top1_ref_repeat_candidate=ids,
                          aa_maxabs_nmse=aa, ab_maxabs_nmse=ab, limits=limit)
        if any(i != target for i in ids):
            failures.append(f'{name}: top-1 {ids} != {target}')
        if any(actual > bound for actual, bound in zip(ab, limit, strict=True)):
            failures.append(f'{name}: maxabs/NMSE {ab} > A/A envelope {limit}')
    report = json.dumps(dict(rows=rows, failures=failures), indent=2) + '\n'
    (out / 'logits-report.json').write_text(report)
    print(report, end='')
    return bool(failures)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--capture', nargs=4, metavar=('NAME', 'PROBE', 'LIBS', 'MODEL'))
    g.add_argument('--compare', action='store_true')
    args = p.parse_args()
    if args.capture:
        capture(args.out, *args.capture)
        return 0
    return compare(args.out)


if __name__ == '__main__':
    sys.exit(main())
