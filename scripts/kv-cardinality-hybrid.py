#!/usr/bin/env python3
"""Real concurrent-slot cardinality under --kv-admission for hybrid models.

Starts one server with the requested -np and fires N concurrent completions,
then records which requests were admitted and which were refused with
"KV admission refused: capacity exceeded". The recurrent reservation is a
conservative peak (tools/server/kv_planner.cpp: applied per request, peak=2
recurrent rows), so a hybrid model admits fewer concurrent requests than its
-np: the number has to be measured, not inferred.

Measured (CPU, test host, 2026-12-03, IQ3_S Qwen3.5-35B MoE, --kv-admission
--kv-admission-restore, draft-mtp depth 2, --kv-unified, -c 6144):

  np  conc  sealed lineage (production)  unif/g2
   2    2          1 admitted              1 admitted
   3    2          1 admitted              1 admitted
   3    3          1 admitted              1 admitted
   3    3 (c 24576) 1 admitted             1 admitted
   4    3          2 admitted              2 admitted

The candidate never admits less concurrency than the build it replaces with the
same -np; the conservative reservation is production semantics, not a port
regression, and the refusal stays honest.

Usage:
  kv-cardinality-hybrid.py BIN_DIR MODEL OUT_DIR NP CONC
      [--no-kv-unified] [--draft N] [ENV=VAL ...]
"""

import argparse
import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('bin', type=Path)
ap.add_argument('model', type=Path)
ap.add_argument('out', type=Path)
ap.add_argument('np', type=int)
ap.add_argument('conc', type=int)
ap.add_argument('--no-kv-unified', action='store_true')
ap.add_argument('--draft', type=int, default=2)
ap.add_argument('env', nargs='*')
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

extra_env = {}
for kv in args.env:
    k, _, v = kv.partition('=')
    extra_env[k] = v


def req(port, path, body=None, timeout=600):
    request = urllib.request.Request(f'http://127.0.0.1:{port}' + path,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.load(e)


@contextlib.contextmanager
def serve():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'HIP_VISIBLE_DEVICES': '',
                        'ROCR_VISIBLE_DEVICES': '', 'LLAMA_DECODE_WARMUP': '0',
                        'LD_LIBRARY_PATH': str(args.bin)}
    env.update(extra_env)
    cmd = [str(args.bin / 'llama-server'), '-m', str(args.model), '-ngl', '0', '-ngld', '0',
           '--host', '127.0.0.1', '--port', str(port), '-t', '4',
           '-np', str(args.np), '-c', os.environ.get('PARITY_CTX', '6144'), '-b', '256', '-ub', '128',
           '-ctk', 'q8_0', '-ctv', 'q8_0', '-fa', 'on', '-ctxcp', '8', '-cms', '0',
           '--fit', 'off', '--no-repack', '--no-warmup', '--slots',
           '--kv-admission', '--kv-admission-restore']
    if not args.no_kv_unified:
        cmd += ['--kv-unified']
    if args.draft:
        cmd += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(args.draft)]
    (args.out / 'cmd.json').write_text(json.dumps({'cmd': cmd, 'env': extra_env}) + '\n')
    log = (args.out / 'server.log').open('wb')
    p = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
    try:
        deadline = time.monotonic() + 600
        while p.poll() is None and time.monotonic() < deadline:
            try:
                if req(port, '/health', timeout=20)[0] == 200:
                    break
            except (OSError, ValueError):
                pass
            select.select([], [], [], 0.08)
        else:
            raise RuntimeError('server did not start')
        yield port
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        log.close()


def prompt_text(i):
    words = [f'key{(i * 31 + j * 17) % 997}value{j}' for j in range(220)]
    return 'Recorded entries: ' + ' '.join(words) + '. The next entry is'


report = {}
with serve() as port:
    props = req(port, '/props')
    report['props_status'] = props[0]
    report['kv_admission'] = props[1].get('kv_admission')
    report['n_rs_seq'] = props[1].get('n_rs_seq')
    report['slot_n_ctx'] = props[1].get('default_generation_settings', {}).get('n_ctx')


    def one(i):
        body = dict(prompt=prompt_text(i), id_slot=i, n_predict=24, temperature=0,
                    ignore_eos=True, cache_prompt=True, return_tokens=True)
        status, out = req(port, '/completion', body)
        rec = {'status': status, 'id_slot': i}
        if status == 200:
            rec['tokens'] = out['tokens'][:6]
            rec['n_gen'] = len(out['tokens'])
            rec['draft_n'] = out['timings'].get('draft_n', 0)
            rec['draft_n_accepted'] = out['timings'].get('draft_n_accepted', 0)
        else:
            rec['error'] = out.get('error', out)
        return rec

    with concurrent.futures.ThreadPoolExecutor(args.conc) as ex:
        fut = [ex.submit(one, i) for i in range(args.conc)]
        results = [f.result() for f in fut]
    report['cells'] = results

logs = (args.out / 'server.log').read_text(errors='replace')
report['admission_lines'] = [ln for ln in logs.splitlines()
                             if 'KV_ADMISSION' in ln or 'capacity exceeded' in ln
                             or 'recurrent' in ln.lower()][:40]
report['accepted'] = sum(1 for r in results if r['status'] == 200)
report['refused'] = sum(1 for r in results if r['status'] != 200)
(args.out / 'card-report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report[k] for k in ('np', 'accepted', 'refused', 'cells') if k in report} or
                 {k: report[k] for k in ('accepted', 'refused', 'cells')}, indent=1))
