#!/usr/bin/env python3
"""CPU server greedy gate for hybrid MTP. First build is the reference.

spec-parity-hybrid.py OUT_DIR LABEL=BIN_DIR[@ENV=VAL,...] [LABEL=BIN_DIR ...]
spec-parity-hybrid.py OUT_DIR --reports LABEL=PARITY_REPORT.json [LABEL=REPORT ...]
Set PARITY_MODEL (35B IQ3_S for the F-512 regression), optionally PARITY_DEPTH
(default 3), PARITY_ARGS, and PARITY_REQUIRE_REPLAY (a candidate label).
Compare the historical prompt/cuts and a second prompt that exercises rejection.
Use repro-gdn-logits.py for the full-vocabulary A/A gate by forced batch shape.
"""

import contextlib
import json
import os
from pathlib import Path
import re
import select
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

KEY = 'hybrid-parity-synthetic-000'
ID_SLOT = 2
TEXT = ' '.join(f'The reading for station {i} equals {i * 37 % 101} units.' for i in range(28))
PROMPTS = {'base': TEXT, 'rejection': TEXT + ' The next reading equals'}


def request(port, uri, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}{uri}', data=data,
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
    try:
        response = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, json.load(exc)
    with response:
        return response.status, None if response.status == 204 else json.load(response)


def ok(result):
    code, body = result
    if code != 200:
        raise RuntimeError(f'HTTP {code}: {body!r}')
    return body


@contextlib.contextmanager
def serve(out, name, model, bindir, spec, extra_env, extra_args=()):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, **extra_env)
    env.update(LD_LIBRARY_PATH=f'{bindir}:{env.get("LD_LIBRARY_PATH", "")}',
               CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
    cmd = [str(bindir / 'llama-server'), '-m', str(model), '--host', '127.0.0.1',
           '--port', str(port), '-ngl', '0', '-ngld', '0', '-t', '4', '-c', '6144',
           '-np', '3', '--slots', '-b', '256', '-ub', '128', '-ctk', 'q8_0',
           '-ctv', 'q8_0', '-fa', 'on', '--fit', 'off', '--no-repack', '--no-warmup',
           '-ctxcp', '8', '--no-kv-unified', '--api-key', KEY]
    if spec:
        cmd += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', os.environ.get('PARITY_DEPTH', '3')]
    cmd += shlex.split(os.environ.get('PARITY_ARGS', '')) + list(extra_args)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f'{name}.log'
    with log_path.open('wb') as log:
        (out / f'{name}.argv.json').write_text(json.dumps(cmd) + '\n')
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    if request(port, '/health')[0] == 200:
                        break
                except (OSError, ValueError):
                    pass
                select.select([], [], [], 0.1)
            else:
                raise RuntimeError(f'{name}: server not ready; inspect {log_path}')
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def completion(port, prompt):
    response = ok(request(port, '/completion', dict(prompt=prompt, n_predict=8, temperature=0,
                  return_tokens=True, id_slot=ID_SLOT, cache_prompt=True, ignore_eos=True)))
    if response['id_slot'] != ID_SLOT or len(response['tokens']) != 8:
        raise RuntimeError(f'invalid addressed completion: {response!r}')
    return response


def run_cell(out, name, model, bindir, spec, env):
    with serve(out, name, model, bindir, spec, env) as port:
        props = ok(request(port, '/props'))
        if Path(props['model_path']).name != model.name:
            raise RuntimeError('wrong model')
        cases = {}
        for case, prompt in PROMPTS.items():
            r = completion(port, prompt)
            timing = r['timings']
            cases[case] = {'tokens': r['tokens'], 'draft_n': timing.get('draft_n', 0),
                           'accepted': timing.get('draft_n_accepted', 0)}
    log = (out / f'{name}.log').read_text(errors='replace')
    depths = [int(n) for n in re.findall(r'\bn_rs_seq\s*=\s*(\d+)', log)]
    result = {'cases': cases, 'n_rs_seq': props.get('n_rs_seq', depths[0] if depths else None),
              'logged_depths': depths, 'state_contract': props.get('state_contract')}
    replay = replay_depth(result)
    if result['n_rs_seq'] is None and replay:
        result['n_rs_seq'] = replay
    return result


def replay_depth(cell):
    descriptor = (cell['state_contract'] or {}).get('state_layout_descriptor', '')
    setting = re.search(r';rs_seq=(\d+);rs_replay=1;', descriptor)
    return int(setting[1]) if setting else 0


def verdict(cells, labels, require_replay):
    failures = []
    ref = labels[0]
    if require_replay and require_replay not in labels:
        failures.append(f'missing required replay build {require_replay}')
    for label in labels:
        plain, spec = (cells[f'{label}-{mode}'] for mode in ('plain', 'spec'))
        for case in PROMPTS:
            p, s = plain['cases'][case], spec['cases'][case]
            if not 0 < s['draft_n'] or not 0 <= s['accepted'] <= s['draft_n'] or p['draft_n']:
                failures.append(f'{label}/{case}: invalid MTP coverage')
            for arm, other, expected in [
                ('spec/plain', s, p),
                ('plain/reference', p, cells[f'{ref}-plain']['cases'][case]),
                ('spec/reference', s, cells[f'{ref}-spec']['cases'][case]),
            ]:
                for i, (a, b) in enumerate(zip(other['tokens'], expected['tokens'], strict=True)):
                    if a != b:
                        failures.append(f'{label}/{case}/{arm} token[{i}] {a} != {b}')
        if label == require_replay:
            depth = replay_depth(spec)
            if not depth or spec['n_rs_seq'] not in (None, depth):
                failures.append(f'{label}: target recurrent replay not active')
            if not any(c['accepted'] < c['draft_n'] for c in spec['cases'].values()):
                failures.append(f'{label}: no rejected draft')
    return failures


def main(args):
    out = Path(args[0])
    from_reports = args[1:2] == ['--reports']
    out.mkdir(parents=True, exist_ok=True)
    cells, labels = {}, []
    for arg in args[2 if from_reports else 1:]:
        spec, _, envs = arg.partition('@')
        label, sep, bindir = spec.partition('=')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', label) or not sep or not bindir or label in labels:
            raise ValueError(f'invalid or duplicate build: {arg}')
        labels.append(label)
        env = dict(item.split('=', 1) for item in envs.split(',')) if envs else {}
        previous = json.loads(Path(bindir).read_text())['cells'] if from_reports else None
        for mode in ('plain', 'spec'):
            key = f'{label}-{mode}'
            if from_reports:
                cells[key] = previous[key]
            else:
                print(f'running {key}', flush=True)
                cells[key] = run_cell(out, key, Path(os.environ['PARITY_MODEL']),
                                      Path(bindir).resolve(), mode == 'spec', env)
    if not labels:
        raise ValueError('no builds given')
    failures = verdict(cells, labels, os.environ.get('PARITY_REQUIRE_REPLAY'))
    report = json.dumps({'cells': cells, 'failures': failures}, indent=2) + '\n'
    (out / 'parity-report.json').write_text(report)
    print(report, end='')
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
