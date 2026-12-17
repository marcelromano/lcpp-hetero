# Fork para RTX 3090, AMD MI50 e RX 7900 XT

## Base e escopo

Esta linha deriva do upstream `ggml-org/llama.cpp` (MIT). O `master` mantém a
série curada sobre `de699957b92f490efebad149665b0dccf127eaff` (base de
2026-08-01). O histórico upstream permanece intacto; os commits de integração
não substituem a atribuição aos autores do código de origem.

As branches `prod/*` são snapshots de árvores de produção pessoal, para três
alvos físicos: **RTX 3090 (sm_86)**, **AMD MI50 (gfx906)** e **RX 7900 XT
(gfx1100)** emparelhada com duas MI50 (gfx906). Não são releases nem
validação numérica; ver "Validação e limites".

| branch | árvore de produção | alvo |
|---|---|---|
| `prod/mi50-v1` + tag `prod/mi50-t2101` | série curada gfx906 sobre `v1.0.0` | 2× MI50 |
| `prod/3090-v1` + tag `prod/3090-t2087` | série curada sm86 | RTX 3090 |
| `prod/multiarch-t2112` | `prod/mi50-v1` + receita multi-arquitetura | MI50 + RX 7900 XT |
| `prod/35b-t2458` + tag `prod/35b-t2458` | `prod/multiarch-t2112` + 5 patches do par 35B | MI50 + RX 7900 XT (par) |
| `prod/27b-t2443` + tag `prod/27b-t2443` | snapshot da linha 27B sobre upstream `e626db7ca` | RTX 3090 |

Cada commit de snapshot corresponde à árvore declarada da receita de build do
fork; o `tree` do git é o mesmo que gera o binário instalado. O topo das
branches acrescenta apenas este documento e a seção "Sobre este fork" do
`README`, que não entram no binário.

`prod/27b-t2443` é um snapshot único: a linha interna de desenvolvimento do
27B (base `2fc2733ca`, 2026-11-28) é publicada achatada sobre o commit upstream
`e626db7ca` (2026-11-20), porque os commits intermediários carregam histórico
de trabalho privado. A equivalência com a produção é verificável pelo `tree`
declarado `7e4a9720820ee28cb93cee320df5635e42eaedf0`, com duas alterações de
sanitização declaradas em "Validação e limites".

## Origem dos patches

| Patch | Origem e adaptação |
|---|---|
| Recursos de memória, checkpoint limitado e restore híbrido | Original deste fork, sobre serialização e memória upstream. Mantém limites de leitura antes de escritas, contabilidade por recurso e snapshots recorrentes. |
| Estado especulativo | Original: preservação/limpeza da linha oculta MTP e estado Eagle3 nas operações de slot. |
| Operações de slot e admissão KV | Original: protocolo transacional, fencing, limites por recurso e escopo de admissão. |
| Sampling esparso e greedy rápido | Original sobre samplers upstream; mantém fallback para cadeias não elegíveis. Não inclui experimentos de prefilter. |
| Fusões GPU de decode e quantização compartilhada | Original sobre as primitivas upstream; macros opt-in preservam os caminhos comuns. |
| Tabela MMQ GCN | Backport do [PR #27841](https://github.com/ggml-org/llama.cpp/pull/27841), por thelittlefireman, commit `2df4b9551bbc2e1a4600fb85cf180c91aa3d7a2f`. |
| Extensões gfx906 | Extensões locais originais: geometria wave64, MMVQ/IQ, LDS/SWAR, reutilização de cargas e tabelas de prefill, sobre o MMQ/vecdot upstream e a tabela GCN acima. A pilha histórica também é usada com o runtime [ML-gfx906](https://github.com/mixa3607/ML-gfx906); não se importa aqui a receita de empacotamento desse projeto. |
| COLA/estado de convolução | Implementação local. A inspiração explícita no código para a fusão do estado de convolução é [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), não uma importação de seu backend inteiro. |
| Fusão canais-primeiro do estado de convolução (ikcs) | Implementação local sobre o item acima: matcher e kernel com os strides do layout de replay (par 35B, F-042). |
| Flash Attention KVQ/GQA | Original: K q8_0, V q4_0, dimensão 256, query quantizada e reuse de tiles GQA. [PR #30792](https://github.com/ggml-org/llama.cpp/pull/30792) e [issue #29935](https://github.com/ggml-org/llama.cpp/issues/29935) são trabalho relacionado, não doadores. |
| GDN MMA | Backport de [#29353](https://github.com/ggml-org/llama.cpp/pull/29353), commit upstream `62df1815bc053066761f4eac58e288f23778e164`, com origem anterior em qvac-fabric PR257, commit `53f0027d8070715fe9ad2131f3201bb0001d4eed`. Helpers isolados de swizzle/ldmatrix, adaptação local de IDs de estado, replay escalar dos últimos snapshots e produto BF16 low-low opcional. Aviso de copyright ggml preservado. |
| AllReduce HIP BF16 | Original: staging pinned/copy-only de dois dispositivos, tensores F32 e transporte BF16. Suporte HIP upstream [#27825](https://github.com/ggml-org/llama.cpp/pull/27825) é contexto relacionado; CUDA conserva seu pipeline existente. O arredondamento do parcial remoto não é numericamente exato em F32. |
| KV span por sequência | Original: seleção de janela, colocação por sequência, máscara e views relativas à janela. |
| Pré-liberação especulativa e cancelamento de proxy | Originais: liberar cauda obsoleta antes do novo prompt; abortar upstream somente enquanto a requisição está em voo. |
| Redação de conteúdo e teto de linha de log | Original (F-053/F-084): o snapshot de slot descarta texto de prompt/geração e cada linha de log é limitada a 8 KiB, para não vazar conteúdo de cliente no journal. |
| Prefiltro top-k no host | Original (F-047): decisão de top-k no host para o decode especulativo, com o caminho comum preservado. |
| Contadores do prefiltro em `/metrics` | Original (F-112): séries `llamacpp:host_topk_*` a partir do último top-k observado. |
| 401 atribuível | Original (F-091): a linha de 401 identifica a chave/cliente por `sha256[:12]`, IP e método/rota, sem nunca imprimir o token. |
| QaSplit adaptativo | Original (F-041): limita o `n_batch` de trabalho misto quando há linha de decode no batch; opt-in por variável de ambiente, produção bit a bit sem ela. |
| Identidade de layout do estado por slot | Original (t2415): identificador de layout (`ss-<hex>`) no `/slots` e no envelope da operação de slot. |
| Testes e perfis de build | Integração original deste fork. |

Parte dos kernels foi desenvolvida com auxílio de agentes de IA. Não se
reivindica exclusividade sobre código upstream ou sobre as ideias citadas.
A licença MIT em `LICENSE` e os avisos de terceiros existentes foram mantidos.

## Rótulos internos

Comentários e prefixos de log preservam rótulos de desenvolvimento (`tNNNN`,
`F-###`) e nomes de macro `GGML_EXP_*`/`T20xx`. São referências internas de
proveniência, mantidas para que a árvore publicada corresponda ao binário de
produção; não têm semântica pública nem implicam suporte. Renomeá-las exigiria
rebuild e nova validação da receita.

## Compilação

Perfis explícitos; use diretórios de build separados. Sem perfil, as macros
experimentais não são habilitadas em bloco.

RTX 3090, CUDA 12.8 e compilador host compatível:

```sh
cmake -S . -B build-3090 -DLLAMA_FORK_TARGET=rtx3090 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_GDN_MMA_FOUR_TERM=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build-3090 --target llama-server test-backend-ops -j3
```

O perfil seleciona sm_86 e FA all-quants. `GGML_CUDA_GDN_MMA=1` habilita
GDN MMA em runtime; o padrão continua desligado. O backport exige um prefixo
suficiente e uma sequência elegível; decode pequeno, KDA e shapes não
suportados conservam fallback. Quatro termos recompõem o produto das duas
componentes BF16, não todos os bits dos operandos F32 originais.

MI50, ROCm 7.2.4 com bibliotecas que suportem gfx906:

```sh
cmake -S . -B build-mi50 -DLLAMA_FORK_TARGET=mi50 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build-mi50 --target llama-server test-backend-ops -j3
```

O perfil seleciona gfx906, FA all-quants e as macros da pilha histórica.
O arquivo GDN MMA CUDA não é compilado pelo backend HIP. COLA, GCN e os
predicados de dispatch mantêm seus controles de runtime. Usar `-D` CMake
sem uma opção conectada não habilita uma macro C/C++; os perfis acima fazem
essa ligação explicitamente, inclusive entre common, llama e backend.

Par 35B (2× MI50 + RX 7900 XT), ROCm 7.2.4 e as mesmas macros do perfil
gfx906, com dois alvos no mesmo binário:

```sh
cmake -S . -B build-pair -DGGML_HIP=ON "-DAMDGPU_TARGETS=gfx906;gfx1100" \
  -DGGML_CUDA_FA_QUANTS=q4_0-q4_0,q8_0-q4_0,q8_0-q8_0,f16-f16 \
  -DGGML_HIP_C1_HANDOFF=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-pair --target llama-server test-backend-ops -j3
```

O 35B usa o par heterogêneo: o split de camadas e o handoff C1 são parte do
contrato binário desta linha. Não misture bibliotecas de arquiteturas ou
perfis diferentes no mesmo par.

27B (RTX 3090), CUDA 12.8:

```sh
cmake -S . -B build-27b -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-27b --target llama-server -j3
```

O `prod/27b-t2443` usa `GGML_COLA`/`GGML_IKCS_TMP` e o knobs de decodificação
`LLAMA_DECODE_WARMUP=0` em ROCm; os mesmos `-D` do perfil sm_86 acima são o
ponto de partida. `GGML_CUDA_FA_ALL_QUANTS=OFF` mantém só os pares de FA
usados em produção.

NCCL/RCCL são opcionais e dependem da instalação. Os builds de integração
podem desabilitar NCCL; isso não testa sua comunicação nem seu desempenho.
Não misture bibliotecas de árvores ou perfis diferentes: o estado e os
layouts dos recursos fazem parte do contrato binário desta linha.

## Validação e limites

A revisão de publicação exige build completo de `llama-server` e
`test-backend-ops` para os perfis correspondentes, além dos testes CPU de
recursos e admissão sem modelos externos. Os casos de restore com modelo
devem receber um GGUF de teste; seus caminhos de exemplo não representam
instalações reais. Os geradores em `tests/b3` produzem pesos sintéticos, não
modelos treinados.

Build em máquinas sem GPU não prova execução de kernels, fidelidade,
serving, AllReduce de dois dispositivos ou segurança de checkpoints
não confiáveis. Revalidar numericalidade, snapshots, concorrência e
performance na revisão exata antes de promover a combinação. Não estão
incluídos experimentos rejeitados de GDN wave64, overlap INT8, compact-mask,
MTP adaptativo/launch ou prefilter de sampling.

Os snapshots de produção são pessoais e sem suporte. Duas alterações de
sanitização em `prod/27b-t2443` afastam a árvore publicada do `tree`
declarado, e só elas:

* `tools/server/tests/unit/test_b2_slot_contract.py`: o diretório padrão do
  teste de contrato era um caminho de máquina de desenvolvimento; passou a
  `/tmp/t1977` (o mesmo teste aceita `T1977_ROOT`).
* `docs/moe-async-experimental.md`: o rótulo do host de teste virou descrição
  funcional ("host AMD com RX 7900 XT"), sem id de container.

Nenhum arquivo de código-fonte do binário foi alterado por essa limpeza.

## gfx906 decode and small-batch MTP (llama.cpp #31772)

The lane-packed MMVQ design packs `64 / lanes_per_row` rows into each wave64,
with quant-specific compile-time geometry and, where applicable, multiple
serial rows per lane. DPP (`quad_perm`, `row_half_mirror`, `row_mirror`),
`ds_swizzle` and `v_readlane` replace a chain of dependent `ds_bpermute`
operations. The `__launch_bounds__` waves-per-EU parameter and the optional
GCN2 V2 waves-per-EU setting constrain the compiler's VGPR allocation; some
variants also trade occupancy against LDS use. These are controls, not proof
of unchanged occupancy: no per-kernel occupancy or VGPR measurements were
recorded. Changing reduction order can change greedy output.

There is no promoted wave64 GDN/MoE speedup to claim for `n_tokens = 2–3`
with MTP. The chunked WY GDN kernel was a prefill experiment (PP8192 −90.72%,
PP32768 −78.91%) and was rejected. The separate colthread+DPP decode kernel
showed +9.41% TG c2 in a follow-up, but failed the quality gate (top-1 0.9094
against a 0.915 threshold). TG c2 is not a direct measurement for two draft
tokens. The dedicated MoE decode port regressed TG c1 by 0.97%; production
keeps the multi-column i-quant MMVQ path on the upstream dispatch for MTP
verification because model-level quality regressed even though the isolated
kernel passed. The per-shape graph experiment (`LLAMA_MTP_LAUNCH`) was not
promoted: RTX 3090 ABBA was +0.05%, and the launch timeline already showed
overlap. That experiment is separate from MTP itself.

## December production lineage

The 35B HIP build on RX 7900 XT + MI50 moved to the unified engine lineage,
with checkpoint memory limits, per-slot capacity accounting in unified KV,
shared prefixes and a fix for byte strides in the gfx906 quantized-V attention
path. The recorded shared-prefix test with a common system prompt reduced
TTFT by 60% for the second and third clients and VRAM by 1 GiB per board,
with identical output in that test. This is not a general decode speedup.

Qwen4 runs on RTX 3090 (CUDA) and on the RX 7900 XT + MI50 pair (HIP).
The HIP lineage includes masked-V handling on RDNA3 and HIP graph
re-instantiation rather than updating an existing executable graph. The
27B RTX 3090 deployment remains on the existing `prod/27b-t2443` lineage.
These are source descriptions, not a release of the deployed executables.

| Source snapshot | Accelerator | What it captures |
| --- | --- | --- |
| `series/hip-35b` | RX 7900 XT (gfx1100) + MI50 (gfx906) | Unified 35B build with the quantized-V byte-stride correction. |
| `series/qwen4-hip` | RX 7900 XT + MI50 | Qwen4 HIP build with masked-V and executable-graph corrections. |
| `series/qwen4-cuda` | RTX 3090 (sm_86) | Qwen4 CUDA build with portable slot state across KV stream counts. |
| `series/inkling-cuda` | RTX 3090 | Inkling CUDA build with odd-K MMQ and warp-based Q8_0 `set_rows`; recorded gains were +5.2% dec512 and +12.5% dec32k for that build comparison. |

Each branch is a curated source snapshot against its upstream base, not a
mirror of internal commit history. Local build-host references and internal
experiment notes were removed; no binary is bundled. The older `prod/*`
branches and tags are not replaced by these refs.

## December 2026 refresh (17 December)

This refresh publishes current engine source trees as one snapshot commit on
top of each branch's previous public tip. Provenance is named for verification
only: the private development commits are not part of the published history.
All production snapshots remain rooted in upstream `7a7142b20f012d06e9a351e3ab0bc9b6553b9475`,
the same upstream base used by the `series/*` export of 11 December.

| Public branch | Previous public tip | Provenance (private fork) | New snapshot commit | Tree | Scope |
| --- | --- | --- | --- | --- | --- |
| `series/hip-35b` | `0f9a4012bf0e39b3679088a05ea8f1514f158dcb` | `60fea1ed109bf609fe6c64adf62b35ea102a6170`, the 35B unified-KV lineage (its ancestor `9e6369c7c64ee17299c9cb51ac126daa77a257d0` plus the gfx906 quantized-V stride correction) | `13b41d3fb647d54f188e0561c60faba988702405` | `040d2cef8e1a29b84468a905864279946b4674e0` | RX 7900 XT + MI50 production source |
| `series/qwen4-hip` | `c77af798a09d58fec08534e3cc3d1d7950baeb5c` | `e07a7be9f6e35f2f3fa6d9fabbaf2bc35517df85`, the Qwen4 AMD source deployed in the pair's on-demand service | `550dc768fea8a5108a040cdd1e93dbeede984351` | `d128e14c0270ead7abc802d75b480b2488ac2793` | RX 7900 XT + MI50 production source |
| `series/qwen4-cuda` | `8c019898b74e7b51c57d27f29aaf4e80e91a0b59` | `6531dc137f6af325f75e6286b12aacd082a3830c`, the portable slot-state variant deployed on the RTX 3090 | `68ff7905829d4045c6881532430418dc01d5dcce` | `4f230730c5e728e424c8263adf121ca34636aed5` | RTX 3090 production source |
| `eval/f1052-alavancas-n1` | `550dc768fea8a5108a040cdd1e93dbeede984351` (the refreshed `series/qwen4-hip`) | `168c90d318202b42093b1295903212dd877fc85e`, an opt-in change that separates MTP lookup from hysteresis | `7c95f5e1dd87d685748e6834238fcd3c1971d453` | `76613b0142cc22776db33a729f4dc699328adbfa` | **Evaluation only**, RX 7900 XT + MI50 |

The annotated tag `prod/35b-t2781` points at the refreshed `series/hip-35b`
snapshot. It labels the source lineage only: no binary is bundled and no binary
hash was re-measured by this documentation refresh.

`eval/f1052-alavancas-n1` is published so the experiment can be inspected; it
was **not promoted to production** because its fidelity comparison was
inconclusive. It must not be read as a deployed source tree or as a claim about
the current service. `series/inkling-cuda`, `eval/c1-q8-load32`,
`eval/c2-moe-halfwave`, `eval/c3-two-rows-b1` and all `prod/*` branches and tags
are unchanged by this refresh. The earlier `eval/c2-moe-halfwave` branch already
carries the half-wave dispatch change that is now also present in the refreshed
`series/qwen4-hip` production snapshot; that branch is not rewritten.

### Publication transformations

The snapshots follow the sanitization rules documented above. Internal-only
reproduction notes (`scripts/f512-gdn-state-gates.md`,
`scripts/repro-gdn-sealed-fingerprint.md` and `scripts/repro-gdn-verify.md`)
are omitted. Line endings are normalized to LF. A small set of comments and
documentation strings that named internal test hosts or container identifiers
was rewritten to functional descriptions; no executable statement was changed.
Internal task labels (`tNNNN`, `F-###`) and build macro names remain, as in the
existing public refs. No binary, environment file or service unit is included.

No build or GPU measurement was performed as part of this documentation
refresh. The build and quality gates recorded for the underlying engine
lineages still apply; source availability here is not validation of a binary
or of numerical fidelity.
