#!/usr/bin/env bash
# Run inside a model-hosting CT, outside the GPU queue: CPU target and draft.
set -euo pipefail
bin=${1:?binary directory}; model=${2:?GGUF shard 1}; out=${3:?new output directory}
port=${4:-18295}; ckpt=${5:-2}; spec=${6:-draft-mtp}; dash=${7:-3}
mkdir "$out"
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1
url="http://127.0.0.1:$port"
"$bin/llama-server" -m "$model" --device none -ngl 0 --no-kv-offload \
    -c 512 -np 1 -b 64 -ub 64 -t 4 -tb 4 --no-kv-unified --cache-ram 0 \
    --host 127.0.0.1 --port "$port" --no-warmup --ctx-checkpoints "$ckpt" \
    --spec-type "$spec" --spec-draft-n-max "$dash" -ngld 0 \
    --slot-save-path "$out" >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || :; wait "$pid" 2>/dev/null || :' EXIT
python3 - "$url" "$pid" "$out" "$ckpt" "$spec" <<'PY'
import json, os, sys, time, urllib.error, urllib.request
from pathlib import Path
url, pid, directory, ckpt, spec = sys.argv[1:]
out = Path(directory)
def req(route, data=None, timeout=120):
    r = urllib.request.Request(url + route, None if data is None else json.dumps(data).encode(),
                               {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)
def record(name, response, expected=200):
    status, body = response
    (out / f'{name}.json').write_text(json.dumps(body, indent=2) + '\n')
    print(name, status, {k: v for k,v in body.items() if k in
          ('n_saved','n_written','n_written_dft','n_read','n_read_dft','n_restored','n_checkpoints','error','timings')}, flush=True)
    assert status == expected, body
    return body
for _ in range(60):
    os.kill(int(pid), 0)
    try:
        if req('/health', timeout=1)[0] == 200:
            break
    except (urllib.error.URLError, TimeoutError):
        pass
    time.sleep(1)
else:
    raise RuntimeError('server did not become healthy')
record('props', req('/props'))
req_body = {'prompt': 'A quick brown fox jumps over a lazy dog. ' * 14,
            'n_predict': 8, 'cache_prompt': True, 'temperature': 0, 'id_slot': 0}
completion = record('completion', req('/completion', req_body))
if spec == 'draft-mtp':
    assert completion['timings']['draft_n'] > 0, completion['timings']
args = {'filename': 'slot.bin'}
saved = record('save', req('/slots/0?action=save', args))
assert bool(saved['n_checkpoints']) == bool(int(ckpt)), saved
assert saved['n_written'] == (out / 'slot.bin').stat().st_size
record('erase', req('/slots/0?action=erase', {}))
restored = record('restore', req('/slots/0?action=restore', args))
assert restored['n_restored'] == saved['n_saved']
assert restored['n_read'] == saved['n_written']
assert restored['n_checkpoints'] == saved['n_checkpoints']
if spec == 'draft-mtp':
    assert saved.get('n_written_dft', 1) > 0, saved
    assert restored.get('n_read_dft') == saved.get('n_written_dft'), restored
    with (out / 'slot.bin').open('r+b') as f:
        assert f.read(4) == b'rsgg', 'expected little-endian ggsr replay magic'
        # The high hash word follows the magic/version. Invalidate the layout
        # without changing the payload and confirm the header check wins.
        f.seek(8)
        original = f.read(1)
        f.seek(8)
        f.write(bytes([original[0] ^ 1]))
    msg = record('bad-layout', req('/slots/0?action=restore', args), 400)['error']['message']
    assert 'state_layout_mismatch' in msg, msg
    with (out / 'slot.bin').open('r+b') as f:
        f.seek(8)
        f.write(original)
        f.truncate(saved['n_written'] - 1)
    msg = record('short-draft', req('/slots/0?action=restore', args), 400)['error']['message']
    assert 'invalid slot checkpoint/draft trailer' in msg, msg
PY
