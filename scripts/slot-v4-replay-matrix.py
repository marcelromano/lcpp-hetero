#!/usr/bin/env python3
"""CPU HTTP v4 matrix: sealed/candidate self; atomic refusal in both cross directions."""

import hashlib
import importlib.util
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import sys
import uuid

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('parity', HERE / 'spec-parity-hybrid.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

LEGACY = 0x67677371
REPLAY = 0x67677372


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def framing(path):
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as b:
        magic, version = struct.unpack_from('<II', b)
        assert version == 4 and magic in (LEGACY, REPLAY), (magic, version)
        layout = 'ss-%08x%08x' % struct.unpack_from('<II', b, 8) if magic == REPLAY else ''
        draft = b.rfind(b'SDFT\x01\0\0\0')
        assert draft > 0
        dft_size, = struct.unpack_from('<Q', b, draft + 8)
        spec_size, = struct.unpack_from('<Q', b, draft + 16 + dft_size)
        assert dft_size > 0 and draft + 24 + dft_size + spec_size == len(b)
        i = b.rfind(b'SCKP\x01\0\0\0', 0, draft)
        assert i > 0
        count, = struct.unpack_from('<I', b, i + 8)
        assert 0 < count <= 8
        i += 12
        for _ in range(count):
            i += 16  # int64_t n_tokens; int32_t pos_min, pos_max
            for plane in ('tgt', 'dft', 'spec'):
                size, = struct.unpack_from('<Q', b, i)
                assert plane != 'tgt' or size > 0
                i += 8 + size
        assert i == draft
    return dict(magic=f'{magic:#010x}', version=version, state_layout=layout,
                checkpoints=count, live_draft_bytes=dft_size, speculative_bytes=spec_size,
                bytes=path.stat().st_size, sha256=digest(path))


def slot(port, candidate, action, filename=None):
    uri = f'/slots/{p.ID_SLOT}?action={action}'
    payload = {} if filename is None else {'filename': filename}
    if not candidate:
        return p.request(port, uri, payload)
    cap = p.ok(p.request(port, '/slot-operations'))
    payload.update({k: cap[k] for k in ('owner', 'engine_id', 'engine_epoch')})
    payload.update(owner_seq=cap['next_seq'], op_id=str(uuid.uuid4()))
    status, env = p.request(port, uri, payload)
    assert status == 200 and env.get('status') in ('completed', 'failed'), (status, env)
    ack = {k: env[k] for k in ('owner', 'engine_id', 'engine_epoch', 'owner_seq')}
    assert p.request(port, f"/slot-operations/{env['op_id']}/ack", ack)[0] == 204
    return (200, env['result']) if env['status'] == 'completed' else (status, env)


def completed(reply):
    status, body = reply
    assert status == 200 and body.get('status') != 'failed', reply
    return body


def prove_refusal(port, candidate, name, filename, directory, code=None):
    before, after = f'{name}-before.bin', f'{name}-after.bin'
    completed(slot(port, candidate, 'save', before))
    status, body = slot(port, candidate, 'restore', filename)
    if candidate:
        assert status == 200 and body.get('status') == 'failed' and code in json.dumps(body), (status, body)
    else:
        assert status == 400, (status, body)
    assert p.request(port, '/health')[0] == 200
    completed(slot(port, candidate, 'save', after))
    sha = digest(directory / before)
    assert sha == digest(directory / after), 'failed restore mutated dirty destination'
    for artifact in (before, after):
        (directory / artifact).unlink()
    return dict(status=status, body=body, dirty_before_after_sha256=sha)


def self_roundtrip(port, candidate, name, directory):
    p.completion(port, p.PROMPTS['base'])
    saved = completed(slot(port, candidate, 'save', name))
    blob = framing(directory / name)
    props = p.ok(p.request(port, '/props'))
    contract = props['state_contract']
    assert contract['state_version'] == 4 and contract.get('state_layout', '') == blob['state_layout']
    assert bool(blob['state_layout']) == candidate, (name, blob)
    warm = p.completion(port, p.PROMPTS['rejection'])
    completed(slot(port, candidate, 'erase'))
    restored = completed(slot(port, candidate, 'restore', name))
    assert restored['n_restored'] == saved['n_saved'] > 0
    if candidate:
        assert saved['n_checkpoints'] == restored['n_checkpoints'] == blob['checkpoints']
    resumed = p.completion(port, p.PROMPTS['rejection'])
    assert warm['tokens'] == resumed['tokens'], (warm, resumed)
    assert 0 < resumed['timings']['prompt_n'] < 100, resumed['timings']
    return dict(blob=blob, contract=contract, saved=saved, restored=restored,
                continued=warm['tokens'], prompt_n_after_restore=resumed['timings']['prompt_n'])


def main():
    out, sealed, cand = (Path(x).resolve() for x in sys.argv[1:4])
    directory = out / 'slots'
    directory.mkdir(parents=True, exist_ok=False)
    model = Path(os.environ['PARITY_MODEL'])
    common = ('--slot-save-path', str(directory) + '/')
    candidate_args = common + ('--slot-operation-engine-id', 'v4-replay-matrix')
    report = {}
    try:
        with p.serve(out, 'sealed', model, sealed, True, {}, common) as port:
            report['sealed_to_sealed'] = self_roundtrip(port, False, 'sealed.bin', directory)
        print('sealed self passed', flush=True)
        with p.serve(out, 'candidate', model, cand, True, {}, candidate_args) as port:
            report['candidate_to_candidate'] = self_roundtrip(port, True, 'candidate.bin', directory)
            report['sealed_to_candidate'] = prove_refusal(port, True, 'sealed-cross', 'sealed.bin', directory,
                                                          'state_layout_mismatch')
            tampered = directory / 'wrong-layout.bin'
            shutil.copyfile(directory / 'candidate.bin', tampered)
            with tampered.open('r+b') as f:
                f.seek(8)
                first = f.read(1)
                f.seek(8)
                f.write(bytes([first[0] ^ 1]))
            report['bad_replay_fingerprint'] = prove_refusal(port, True, 'bad-layout', tampered.name, directory,
                                                             'state_layout_mismatch')
            tampered.unlink()
        print('candidate self and negative cases passed', flush=True)
        # The old unbounded HTTP path clears a destination even before checking
        # magic. Use its existing B3 bounded reader for a dirty-slot check; a
        # caller targeting an old unbounded server must skip the POST entirely.
        bounded = common + ('--kv-admission', '--kv-admission-restore', '--kv-admission-scope', 'restore')
        with p.serve(out, 'sealed-reopen', model, sealed, True, {}, bounded) as port:
            p.completion(port, p.PROMPTS['base'])
            report['candidate_to_sealed_bounded'] = prove_refusal(port, False, 'candidate-cross',
                                                                   'candidate.bin', directory)
        log = (out / 'sealed-reopen.log').read_text(errors='replace')
        assert all(line in log for line in ('B3_RESTORE reserved', 'B3_RESTORE fence=1 release=1',
                                            'B3_RESTORE terminal=failed after_fence'))
        print('candidate -> sealed bounded atomic refusal passed', flush=True)
        for name in ('sealed', 'candidate'):
            log = (out / f'{name}.log').read_text(errors='replace')
            assert 'restored the draft state' in log, name
    finally:
        (out / 'matrix-report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
