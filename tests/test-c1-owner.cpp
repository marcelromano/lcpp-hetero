#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <memory>
#include <stdexcept>
static void check(bool b, const char *m) { if (!b) throw std::runtime_error(m); }
using ctxptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
static std::vector<unsigned char> state(llama_context *c, int s) {
    std::vector<unsigned char> b(llama_state_seq_get_size(c,s));
    check(llama_state_seq_get_data(c,b.data(),b.size(),s)==b.size(),"state read");return b;
}
static std::vector<float> run(llama_context *c,int s,int start,int count,int vocab) {
    auto b=llama_batch_init(count,0,1);
    b.n_tokens=count;
    for(int i=0;i<count;++i) {
        b.token[i]=3+((start+i)*(7*(start+i)+19))%(vocab-3);
        b.pos[i]=start+i;b.n_seq_id[i]=1;b.seq_id[i][0]=s;b.logits[i]=1;
    }
    int rc=llama_decode(c,b);llama_batch_free(b);check(rc==0,"decode");
    auto p=llama_get_logits(c);check(p,"logits");
    std::vector<float> out(p,p+(size_t)count*vocab);
    auto h=llama_get_embeddings_nextn(c);check(h,"h_nextn");
    const int width=llama_model_n_embd_out(llama_get_model(c));
    out.insert(out.end(),h,h+(size_t)count*width);
    return out;
}
int main(int argc,char **argv) {
 try {
    check(argc==2,"model path required");llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],mp),llama_model_free);check(bool(m),"model");
    auto cp=llama_context_default_params();cp.n_ctx=384;cp.n_batch=32;cp.n_ubatch=8;cp.n_seq_max=3;cp.kv_unified=false;
    // t2761: reprodutor do "C1 private arena reserve failed" do par (HTTP 500 com --kv-unified).
    // T2761_KV_UNIFIED=1 forca o pool de KV unificado no MESMO fixture qwen35moe; a unica
    // diferenca para o teste de hoje e o cp.kv_unified.
    if(const char * kv=getenv("T2761_KV_UNIFIED");kv && *kv && strcmp(kv,"0"))cp.kv_unified=true;
    // t2761: geometria de producao para o reprodutor (default = a fixture pequena de hoje)
    if(const char * v=getenv("T2761_NCTX");v && *v)cp.n_ctx=atoi(v);
    if(const char * v=getenv("T2761_NBATCH");v && *v)cp.n_batch=atoi(v);
    if(const char * v=getenv("T2761_NUBATCH");v && *v)cp.n_ubatch=atoi(v);
    if(const char * v=getenv("T2761_SEQMAX");v && *v)cp.n_seq_max=atoi(v);
    if(const char * v=getenv("T2761_NO_FA");v && *v && strcmp(v,"0"))cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // t2772: capacidade por slot da reserva dos planos do C1 com KV unificado (0 = auto local,
    // que no teste e' floor(n_ctx/n_seq_max) = a fatia por slot da producao nao unificada)
    if(const char * v=getenv("T2761_KV_UNIFIED_PER_SLOT");v && *v)cp.kv_unified_per_slot=(uint32_t)atoi(v);
    const bool t2761_fast=getenv("T2761_FAST") && strcmp(getenv("T2761_FAST"),"0");
    cp.n_threads=cp.n_threads_batch=1;cp.offload_kqv=false;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(m.get()));
    for(int share:{0,1}) for(int depth:{1,2}) {
      if(t2761_fast && (share!=0 || depth!=2))continue;   // t2761: so depth=2/share=0
      setenv("LLAMA_C1_SHARE_PRODUCER",share?"1":"0",1);
      unsetenv("LLAMA_C1_PLAN_PROBE");ctxptr ref(llama_init_from_model(m.get(),cp),llama_free);check(bool(ref),"ref");
      setenv("LLAMA_C1_PLAN_PROBE",depth==1?"1":"2",1);ctxptr probe(llama_init_from_model(m.get(),cp),llama_free);check(bool(probe),"probe");
      llama_set_embeddings_nextn(ref.get(),true,false);llama_set_embeddings_nextn(probe.get(),true,false);
      for(int pos=0;pos<64;pos+=32)for(int seq:{0,1,2}) {
        auto a=run(ref.get(),seq,pos,32,vocab),b=run(probe.get(),seq,pos,32,vocab);
        check(a.size()==b.size()&&!memcmp(a.data(),b.data(),a.size()*sizeof(float)),"PP logits differ");
        check(state(ref.get(),seq)==state(probe.get(),seq),"PP state differs");
      }
      for(int seq:{0,1,2}) {
        auto a=run(ref.get(),seq,64,1,vocab),b=run(probe.get(),seq,64,1,vocab);
        check(!memcmp(a.data(),b.data(),a.size()*sizeof(float)),"TG logits differ");
        check(state(ref.get(),seq)==state(probe.get(),seq),"TG state differs");
      }
      const auto neighbor=state(probe.get(),1), third=state(probe.get(),2);
      llama_c1_release_seq(probe.get(),0);
      check(llama_memory_seq_rm(llama_get_memory(ref.get()),0,-1,-1),"ref clear");
      check(llama_memory_seq_rm(llama_get_memory(probe.get()),0,-1,-1),"probe clear");
      check(state(probe.get(),1)==neighbor,"neighbor changed after release");
      check(state(probe.get(),2)==third,"third slot changed after release");
      auto a=run(ref.get(),0,0,32,vocab),b=run(probe.get(),0,0,32,vocab);
      check(a.size()==b.size()&&!memcmp(a.data(),b.data(),a.size()*sizeof(float)),"reused generation logits/h_nextn differ");
      check(state(ref.get(),0)==state(probe.get(),0),"reused generation state differs");
      printf("PASS independent plans depth=%d shared-producer=%d 3 slots no-kv-unified PP64/TG logits h_nextn KV/GDN slot-generation reuse byte-identical\n",depth,share);
    }
    return 0;
 } catch(const std::exception &e){fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
