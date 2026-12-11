#!/usr/bin/env python3
"""CPU-only HTTP A/A: Qwen4 MTP slot files across np=1 and np=2 in both directions."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bin', type=Path, help='CPU llama-server binary directory (with SLOT_DFT)')
    parser.add_argument('model', type=Path, help='Qwen4 MTP GGUF path (first shard)')
    parser.add_argument('out', type=Path, help='new evidence and slot file directory')
    parser.add_argument('--port', type=int, default=18323)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir()
    prompt = 'A quick brown fox jumps over a lazy dog. ' * 14
    followup = prompt + '\nThe story continues with a'

    def request(route, body=None, *, expected=200, timeout=240):
        req = Request(f'http://127.0.0.1:{args.port}{route}',
                      None if body is None else json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
        try:
            with urlopen(req, timeout=timeout) as response:
                status, data = response.status, json.load(response)
        except HTTPError as exc:
            status, data = exc.code, json.load(exc)
        assert status == expected, (route, status, data)
        return data

    def record(name, data):
        (out / (name + '.json')).write_text(json.dumps(data, indent=2) + '\n')
        return data

    @contextmanager
    def engine(np, name):
        bindir = args.bin.resolve()
        env = dict(os.environ, LD_LIBRARY_PATH=f'{bindir}:{os.environ.get("LD_LIBRARY_PATH", "")}',
                   CUDA_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1')
        cmd = [str(bindir / 'llama-server'), '-m', str(args.model.resolve()),
               '--device', 'none', '-ngl', '0', '-ngld', '0', '--no-kv-offload',
               '-c', str(512 * np), '-np', str(np), '-b', '64', '-ub', '64',
               '-t', str(args.threads), '-tb', str(args.threads), '--no-kv-unified',
               '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q4_0', '--cache-ram', '0',
               '--ctx-checkpoints', '2', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3',
               '--host', '127.0.0.1', '--port', str(args.port), '--no-warmup', '--slot-save-path', str(out)]
        record(name + '-argv', cmd)
        with (out / (name + '.log')).open('w') as log, subprocess.Popen(cmd, env=env, stdout=log, stderr=log) as proc:
            try:
                for _ in range(180):
                    assert proc.poll() is None, f'{name} exited; inspect {log.name}'
                    try:
                        req = Request(f'http://127.0.0.1:{args.port}/health')
                        with urlopen(req, timeout=1) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError(f'{name} not healthy; inspect {log.name}')
                props = record(name + '-props', request('/props'))
                assert props['total_slots'] == np, props['total_slots']
                contract = props['state_contract']
                assert ';seq_scope=portable;' in contract['state_layout_descriptor'], contract
                yield contract
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def completion(slot, text, n=8, probs=0):
        return request('/completion', {'prompt': text, 'id_slot': slot, 'cache_prompt': True,
                                      'temperature': 0, 'seed': 42, 'return_tokens': True,
                                      'n_predict': n, 'n_probs': probs, 'post_sampling_probs': False})

    def slot_action(slot, action, filename=None, expected=200):
        return request(f'/slots/{slot}?action={action}', {'filename': filename} if filename else {},
                       expected=expected)

    def save(np, slot):
        label = f'np{np}-s{slot}'
        filename = label + '.bin'
        c = record(label + '-prefill', completion(slot, prompt))
        assert c['timings']['draft_n'] > 0, c['timings']
        saved = record(label + '-save', slot_action(slot, 'save', filename))
        assert saved['n_written'] == (out / filename).stat().st_size, saved
        assert saved['n_written_dft'] > 0 and saved['n_checkpoints'] > 0, saved
        with (out / filename).open('rb') as f:
            magic, version, _, _, ntok = struct.unpack('<5I', f.read(20))
            # ntok counts packed server_tokens words, including framing.
            assert magic == 0x67677372 and version == 4 and ntok >= saved['n_saved']
            f.seek(ntok * 4, os.SEEK_CUR)
            streams, *leading = struct.unpack('<' + 'I' * (2 + slot), f.read(4 * (2 + slot)))
            assert streams == np and leading[:-1] == [0] * slot and leading[-1] > 0
        return filename, saved

    def restore(label, slot, state):
        filename, saved = state
        slot_action(slot, 'erase')
        result = record(label + '-restore', slot_action(slot, 'restore', filename))
        for read, wrote in [('n_restored', 'n_saved'), ('n_read', 'n_written'),
                            ('n_read_dft', 'n_written_dft'), ('n_checkpoints', 'n_checkpoints')]:
            assert result[read] == saved[wrote], (read, result, saved)

    def dist(result):
        row, = result['completion_probabilities']
        entries = row['top_logprobs']
        assert 100_000 < len(entries) < 1_000_000, len(entries)
        p = {item['id']: math.exp(item['logprob']) for item in entries}
        assert len(p) == len(entries) and abs(math.fsum(p.values()) - 1) < 0.002
        return p

    def kl(ref, result):
        assert ref.keys() == result.keys()
        p_total, q_total = math.fsum(ref.values()), math.fsum(result.values())
        return max(0., math.fsum(p/p_total * math.log((p/p_total)/(result[i]/q_total))
                                 for i, p in ref.items() if p))

    def evaluate(label, slot, state=None):
        if state:
            restore(label + '-first', slot, state)
        else:
            slot_action(slot, 'erase')
        first = completion(slot, followup, n=1, probs=1_000_000)
        if state:
            restore(label + '-greedy', slot, state)
        else:
            slot_action(slot, 'erase')
        greedy = record(label + '-greedy', completion(slot, followup))
        assert len(greedy['tokens']) == 8, greedy
        assert first['tokens'] == greedy['tokens'][:1], (first['tokens'], greedy['tokens'])
        if state:
            assert 0 < first['timings']['prompt_n'] <= 24, first['timings']
            assert 0 < greedy['timings']['prompt_n'] <= 24, greedy['timings']
        return {'prompt_n': first['timings']['prompt_n'], 'greedy_prompt_n': greedy['timings']['prompt_n'],
                'tokens': greedy['tokens'], 'dist': dist(first)}

    def compare(label, cold, same, cross):
        summary = {f'prompt_n_{k}': v['prompt_n'] for k, v in [('cold', cold), ('local', same), ('cross', cross)]}
        summary.update(vocab=len(cross['dist']), kld_cold_cross=kl(cold['dist'], cross['dist']),
                       kld_cold_local=kl(cold['dist'], same['dist']), kld_local_cross=kl(same['dist'], cross['dist']),
                       greedy_local_cross=same['tokens'] == cross['tokens'],
                       greedy_cold_cross=cold['tokens'] == cross['tokens'], tokens=cross['tokens'])
        record(label, summary)
        print(label, summary, flush=True)
        assert summary['greedy_local_cross'] and summary['kld_local_cross'] < 1e-5, summary

    with engine(1, 'source-np1') as one:
        a = save(1, 0)
        cold_a = evaluate('cold-np1', 0)
        local_a = evaluate('local-np1', 0, a)
    with engine(2, 'cross-np2') as two:
        assert one['state_layout'] == two['state_layout'], (one, two)
        assert one['state_layout_descriptor'] == two['state_layout_descriptor'], (one, two)
        b = [save(2, slot) for slot in range(2)]
        for slot in range(2):
            cold = evaluate(f'cold-np2-s{slot}', slot)
            local = evaluate(f'local-np2-s{slot}', slot, b[slot])
            label = f'cross-np1-s0-to-np2-s{slot}'
            compare(label, cold, local, evaluate(label, slot, a))
    with engine(1, 'cross-np1') as again:
        assert one['state_layout'] == again['state_layout']
        for slot in range(2):
            label = f'cross-np2-s{slot}-to-np1-s0'
            compare(label, cold_a, local_a, evaluate(label, 0, b[slot]))
        # Fingerprint checks must still fail closed on the remapping path.
        filename = b[1][0]
        with (out / filename).open('r+b') as f:
            f.seek(8)
            byte = f.read(1)
            f.seek(8)
            f.write(bytes([byte[0] ^ 1]))
            f.flush()
            try:
                err = record('bad-layout', slot_action(0, 'restore', filename, expected=400))
                assert 'state_layout_mismatch' in err['error']['message'], err
            finally:
                f.seek(8)
                f.write(byte)


if __name__ == '__main__':
    main()
