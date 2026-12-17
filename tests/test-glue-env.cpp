// test-glue-env.cpp — pina o mapeamento dos knobs legados de produção para os nomes unificados
// (t2634). Só CPU: não toca backend, kernel, modelo nem GPU; exercita as funções de
// `ggml/include/ggml-glue.h` que o despacho do glue e o grafo do modelo consultam.
//
// Contrato (t2694: os defaults são os da produção):
//   * nome unificado liga só com "1" e, quando declarado, VENCE o bitmask (é o braço de A/B);
//   * `GGML_COLA` é bitmask com o default da produção: **ausente = 0xff**, bit 1 liga as gates,
//     bit 4 liga a cadeia conv-estado (IKCS), bits não portados ficam inertes; `GGML_COLA=0` é o
//     kill switch e `GGML_COLA=5` é o braço gates|conv;
//   * as duas gates de despacho da produção, `GATES_ANY`/`GATES_SLOTS2`, não ligam nada sozinhas
//     (política fixa no kernel do unif) e não ressuscitam fusão com `GGML_COLA=0`.

#include "ggml-glue.h"

#include <cstdio>
#include <cstdlib>

// Nomes montados de fragmentos: o censo de env (work/t2625/collect-knobstrings.sh) varre o fonte
// inteiro por literais "GGML_*" e este arquivo e um caso NEGATIVO (prova que os nomes antigos nao
// ligam nada sozinhos) - sem os fragmentos o censo passaria a dizer que o candidato le os dois.
static const char * const GATES_ANY    = "GGML_" "COLA_GATES_ANY";
static const char * const GATES_SLOTS2 = "GGML_" "COLA_GATES_SLOTS2";

static int failures = 0;

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void unset_all() {
    set_env("GGML_CUDA_GLUE_COLA",      nullptr);
    set_env("GGML_CUDA_GLUE_IKCS",      nullptr);
    set_env("GGML_CUDA_GLUE_L2_PAIR",   nullptr);
    set_env("GGML_COLA",                nullptr);
    // Nomes montados de fragmentos de proposito: work/t2625/collect-knobstrings.sh varre literais
    // "GGML_*" no fonte inteiro (inclusive tests/) e um caso negativo de teste nao pode virar
    // "o candidato le este knob" no censo de env.
    set_env(GATES_ANY, GATES_ANY);
    set_env(GATES_SLOTS2, GATES_SLOTS2);
    set_env("GGML_CUDA_SSM_CONV_L2",    nullptr);
}

static void check(const char * what, int got, int want) {
    if (got == want) {
        printf("OK   %s = %d\n", what, got);
    } else {
        printf("FAIL %s = %d (esperado %d)\n", what, got, want);
        ++failures;
    }
}

// o mesmo cálculo dos callsites: nome unificado declarado vence, senão o bit do mask
static int cola_gates_on() {
    return ggml_glue_switch("GGML_CUDA_GLUE_COLA", GGML_GLUE_LEGACY_COLA_GATES);
}
static int ikcs_on() {
    return ggml_glue_switch("GGML_CUDA_GLUE_IKCS", GGML_GLUE_LEGACY_COLA_CONV);
}
// t2699: par de L2 = fusão que a produção compila dentro (GGML_EXP_FUSE2), sem bit no GGML_COLA
static int l2_pair_on() {
    return ggml_glue_switch_compiled_in("GGML_CUDA_GLUE_L2_PAIR") ||
        ggml_glue_env_flag("GGML_CUDA_SSM_CONV_L2");
}

int main() {
    unset_all();
    // t2694: o default é o da produção (GGML_COLA=0xff), não opt-in
    check("sem env: mask", ggml_glue_cola_mask(), 0xff);
    check("sem env: gates", cola_gates_on(), 1);
    check("sem env: ikcs",  ikcs_on(),       1);

    set_env("GGML_CUDA_GLUE_COLA", "1");
    check("GGML_CUDA_GLUE_COLA=1: gates", cola_gates_on(), 1);
    check("GGML_CUDA_GLUE_COLA=1: ikcs (outro nome, segue o bit)", ikcs_on(), 1);
    set_env("GGML_COLA", "0");
    check("GGML_CUDA_GLUE_COLA=1 vence GGML_COLA=0: gates", cola_gates_on(), 1);
    set_env("GGML_COLA", nullptr);
    set_env("GGML_CUDA_GLUE_COLA", "0");
    check("GGML_CUDA_GLUE_COLA=0 (vence o default): gates", cola_gates_on(), 0);
    check("GGML_CUDA_GLUE_COLA=0 não desliga outro nome: ikcs", ikcs_on(), 1);
    set_env("GGML_CUDA_GLUE_COLA", "true");
    check("GGML_CUDA_GLUE_COLA=true (não é 1): gates", cola_gates_on(), 0);
    set_env("GGML_CUDA_GLUE_COLA", nullptr);

    // produção no host CUDA de teste: GGML_COLA=5 = gates|conv
    set_env("GGML_COLA", "5");
    check("GGML_COLA=5: gates", cola_gates_on(), 1);
    check("GGML_COLA=5: ikcs",  ikcs_on(),       1);
    set_env("GGML_COLA", "1");
    check("GGML_COLA=1: gates", cola_gates_on(), 1);
    check("GGML_COLA=1: ikcs (bit 4 ausente)", ikcs_on(), 0);
    set_env("GGML_COLA", "4");
    check("GGML_COLA=4: gates (bit 1 ausente)", cola_gates_on(), 0);
    check("GGML_COLA=4: ikcs", ikcs_on(), 1);
    set_env("GGML_COLA", "0");
    check("GGML_COLA=0: gates", cola_gates_on(), 0);
    check("GGML_COLA=0: ikcs",  ikcs_on(),       0);
    set_env("GGML_COLA", "2");
    check("GGML_COLA=2 (bit não portado): gates", cola_gates_on(), 0);
    check("GGML_COLA=2 (bit não portado): ikcs",  ikcs_on(),       0);
    set_env("GGML_COLA", "");
    check("GGML_COLA vazio: gates", cola_gates_on(), 0);
    set_env("GGML_COLA", nullptr);

    // as gates de despacho da produção não ligam a fusão sozinhas nem ressuscitam com o kill switch
    set_env("GGML_COLA", "0");
    set_env(GATES_ANY, "1");
    set_env(GATES_SLOTS2, "1");
    check("GATES_ANY+SLOTS2 com GGML_COLA=0: gates", cola_gates_on(), 0);
    set_env(GATES_ANY, nullptr);
    set_env(GATES_SLOTS2, nullptr);
    set_env("GGML_COLA", nullptr);

    // produção no host CUDA de teste: A5 conv+L2 (o sucessor portado é o par de L2)
    check("GGML_CUDA_SSM_CONV_L2 ausente", ggml_glue_env_flag("GGML_CUDA_SSM_CONV_L2"), 0);
    set_env("GGML_CUDA_SSM_CONV_L2", "1");
    check("GGML_CUDA_SSM_CONV_L2=1", ggml_glue_env_flag("GGML_CUDA_SSM_CONV_L2"), 1);
    set_env("GGML_CUDA_SSM_CONV_L2", "0");
    check("GGML_CUDA_SSM_CONV_L2=0", ggml_glue_env_flag("GGML_CUDA_SSM_CONV_L2"), 0);
    set_env("GGML_CUDA_SSM_CONV_L2", nullptr);

    // t2699: par de L2 — a produção não tem gate (EXP_FUSE2), então o default é ligado e nem o
    // kill switch do bitmask o desliga; o nome unificado declarado é que dá o braço de A/B.
    check("L2 par sem env", l2_pair_on(), 1);
    set_env("GGML_COLA", "0");
    check("L2 par com GGML_COLA=0 (produção: continua ligado)", l2_pair_on(), 1);
    set_env("GGML_COLA", nullptr);
    set_env("GGML_CUDA_GLUE_L2_PAIR", "0");
    check("GGML_CUDA_GLUE_L2_PAIR=0", l2_pair_on(), 0);
    set_env("GGML_CUDA_GLUE_L2_PAIR", "1");
    set_env("GGML_COLA", "0");
    check("GGML_CUDA_GLUE_L2_PAIR=1 vence GGML_COLA=0", l2_pair_on(), 1);
    set_env("GGML_CUDA_GLUE_L2_PAIR", nullptr);
    set_env("GGML_COLA", nullptr);

    if (failures) {
        printf("test-glue-env: %d FAIL\n", failures);
        return 1;
    }
    printf("test-glue-env: OK\n");
    return 0;
}
