"""Apply PageMoE only to a clean, pinned llama.cpp experiment checkout."""
import hashlib
from pathlib import Path
import shutil
import sys


def tiled_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!="7e1a239f54f1081226049c18cce6e7f4bb5610b74641cb3978ea84c0fd3182bb":
        raise ValueError("expected b13171 tiled.cpp")
    src=path.read_text().replace('#include "tiled-kernel.h"', '#include "tiled-kernel.h"\n#include "stripe_tile.h"')
    # Only the standard dense window. Preserve upstream quantization, K order,
    # narrow matrices, MoE routing, reference builds and non-K types.
    anchor="            // result buffer zeroed once per macrotile"
    start=src.index(anchor,src.index("static void ggml_compute_forward_mul_mat_tiled_one_chunk("))
    patch="""            constexpr int bits = std::is_same<B,block_q2_K>::value ? 2 :
                std::is_same<B,block_q3_K>::value ? 3 :
                std::is_same<B,block_q4_K>::value ? 4 :
                std::is_same<B,block_q6_K>::value ? 6 : 0;
            if constexpr (bits != 0) {
                if (n_src1 > TILED_MICRO && n_src0 % TILED_MICRO == 0 && pm_stripe_active()) {
                    const int stride = (n_src1+15)&~15;
                    std::memset(ws->acc,0,(size_t)n_src0*stride*sizeof(float));
                    for (int k=0; k<ne00/TILE; ++k) {
                        const B *weights=(const B *)(src0_row+iir0*nb01+k*src0_bs);
                        tiled_unpack_src0(weights,src0_stride,n_src0,&ws->src0,1);
                        tiled_unpack_src1_q8_K(rows,n_src1,&ws->src1,k,1);
                        pm_window<bits,SUBBLK,HAS_MIN,BIAS,ACTBIAS>(*ws,n_src0,n_src1,stride);
                    }
                    tiled_store_window(ws->acc,n_src0,n_src1,stride,
                        (float *)(dst_col+iir0*nb0+i11*nb1),nb1/nb0);
                    continue;
                }
            }
"""
    return src[:start]+patch+src[start:]


def pair_sources(root):
    cpu = root/"ggml/src/ggml-cpu/ggml-cpu.c"
    x86 = cpu.parent/"arch/x86/quants.c"
    for f,expected in ((cpu,"3a272333c875397cd3706f16977610ca8c140b82831da99f6f21465ef451a476"),
                       (x86,"f9ea484711512d9e04d30424593c532a9653af2168e54cdbd67bd1d568876cb6")):
        if hashlib.sha256(f.read_bytes()).hexdigest()!=expected:
            raise ValueError("expected unmodified b13171 CPU sources")
    anchor="    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;"
    source=cpu.read_text()
    if source.count(anchor)!=1:
        raise ValueError("ambiguous CPU chunk stride")
    dispatch=Path(__file__).with_name("pair_dispatch.h").read_text()
    tiled=cpu.parent/"tiled"/"tiled.cpp"
    return [(tiled,tiled_source(tiled)),
            (tiled.with_name("stripe_tile.h"),Path(__file__).with_name("stripe_tile.h").read_text()),
            (tiled.with_name("stripe_avx2_lab.h"),Path(__file__).with_name("stripe_avx2_lab.h").read_text()),
            (cpu,source.replace(anchor,anchor+"\n"+dispatch)),
            (x86,x86.read_text()+"\n"+Path(__file__).with_name("pair.h").read_text())]


def install(root):
    extra = pair_sources(root)
    extra.append((root/"common/relay.h",Path(__file__).with_name("relay.h").read_text()))
    path = root/"common/speculative.cpp"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "dfe72774215ca3a30111af718fcad60dc4665fd49c43e3ca33ffdc61c2cf98d1":
        raise ValueError("expected clean llama.cpp b13171 common/speculative.cpp")
    before, section = path.read_text().split("struct common_speculative_impl_draft_simple :", 1)
    impl, tail = section.split("// EAGLE3 speculative decoding state", 1)

    def insert(old, new):
        nonlocal impl
        if impl.count(old) != 1:
            raise ValueError(f"unexpected upstream anchor {old}")
        impl = impl.replace(old, new)

    insert("    common_batch batch;", "    common_batch batch;\n    pagemoe_policy pm;")
    insert("        // reset here", """        pm.reset();
        if (pm.active() && (n_seq != 1 || seq_id != 0 || params.n_min > 1)) {
            throw std::runtime_error("PageMoE requires one draft-simple slot and minimum draft <= 1");
        }
        // reset here""")
    insert("        // copy the entries", """        // Relay owns all draft prefill and replay in draft(). The first
        // prompt process() precedes begin(), so the flag is read at construction.
        if (pm.relay.enabled) return true;
        // b13171 rewinds the draft KV before verification. Defer its replay
        // until we know the committed prefix, then merge with the next call.
        if (pm.active() && pm.pending >= 0) {
            if (batch_in.size() == 0 || batch_in.tokens[0].pos[0] != pm.pending) {
                throw std::runtime_error("PageMoE requires contiguous single-request decoding");
            }
            pm.pending = -1;
            return true;
        }
        // With one prediction left the server bypasses draft() completely.
        // A skipped prefix may leave a gap in the draft KV. No subsequent
        // proposal can use this final input in our one-request server.
        const int frontier = pm.strategy == pagemoe_policy::screen ? pm.last_position : pm.clock.position;
        if (frontier >= 0 && batch_in.size() == 1 && batch_in.tokens[0].pos[0] > frontier) {
            return true;
        }
        // copy the entries""")
    insert("            batch.add(dp.id_last, dp.pos0, seq_id, true);", """            if (pm.active()) {
                if (dp.result_q || !dp.prompt || int(dp.prompt->size()) != dp.pos0) {
                    throw std::runtime_error("PageMoE requires greedy contiguous text without shifts");
                }
                if (pm.relay.enabled) {
                    auto & r = pm.relay;
                    const int kv = llama_memory_seq_pos_max(llama_get_memory(ctx_dft),seq_id)+1;
                    const auto now = ggml_time_us();
                    const auto elapsed = r.step ? now-r.start : 0;
                    const int take = r.plan(dp.pos0,kv,now);
                    if (take) {
                        if (take>int(llama_n_batch(ctx_dft)))
                            throw std::runtime_error("relay slice exceeds batch capacity");
                        for (int j=kv;j<kv+take;++j)
                            batch.add((*dp.prompt)[j], j, seq_id, j==kv+take-1);
                        if (llama_process(ctx_dft,LLAMA_PROCESS_TYPE_DECODE,batch.get())!=0)
                            throw std::runtime_error("failed relay slice");
                        batch.clear();
                    }
                    const bool offer = r.commit(kv,take,ggml_time_us()-now);
                    std::fprintf(stderr,"\\nPMRELAY %d %d %lld %lld %d %lld %d\\n",
                        dp.pos0,kv,(long long)elapsed,(long long)r.single,take,(long long)r.slice,int(offer));
                    if (!offer) return;
                }
                const int cursor = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id)+1;
                const int debt = dp.pos0-cursor;
                if (debt < 0 || debt+1 > int(llama_n_batch(ctx_dft))) {
                    throw std::runtime_error("PageMoE draft frontier out of range");
                }
                pm.begin(dp.pos0, debt, ggml_time_us());
                if (pm.strategy == pagemoe_policy::pulse && !pm.clock.depth) return;
                const int limit = dp.n_max > 0 ? std::min(dp.n_max, params.n_max) : params.n_max;
                if (debt+limit+2 < int(llama_n_batch(ctx_dft)) &&
                    pm.extend(*dp.prompt, dp.id_last, *dp.result, limit)) {
                    pm.draft_us = ggml_time_us()-pm.start_us;
                    return;
                }
                for (int j=cursor; j<dp.pos0; ++j) {
                    batch.add((*dp.prompt)[j], j, seq_id, false);
                }
            }
            batch.add(dp.id_last, dp.pos0, seq_id, true);""")
    # For a batch with debt, only its final input produced logits. llama.cpp
    # takes an input row index, not the compacted output index.
    insert("common_sampler_sample(smpl, ctx_dft, i_batch, true)",
           "common_sampler_sample(smpl, ctx_dft, pm.active() && i == 0 ? pm.catchup : i_batch, true)")
    insert("                if ((params.n_max <= (int) result.size()) ||", """                bool pm_stop = false;
                if (pm.active()) {
                    double z = 0;
                    for (size_t j=0; j<cur_p->size; ++j) {
                        z += std::exp(double(cur_p->data[j].logit)-cur_p->data[0].logit);
                    }
                    pm_stop = pm.stop(1.0/z);
                    if (pm.strategy >= pagemoe_policy::ledger) {
                        const bool offer = pm.learner.decide(dp.pos0,pm.catchup,pm.start_us,ggml_time_us(),
                            dp.id_last,id,int(1000000.0/z),pm.strategy == pagemoe_policy::censored,
                            pm.strategy == pagemoe_policy::always,pm.trace_ids);
                        if (!offer) result.clear();
                        pm_stop = true;
                    }
                    if (pm.strategy == pagemoe_policy::screen) {
                        if (!pm.offer(1.0/z)) result.clear();
                        pm_stop = true;
                    }
                    const int limit = dp.n_max > 0 ? std::min(dp.n_max, params.n_max) : params.n_max;
                    // A partial model proposal may now identify a unique source
                    // span. Splice it into THIS verification, even at cutoff.
                    if (pm.extend(*dp.prompt, dp.id_last, result, limit)) pm_stop = true;
                }
                if (pm_stop || (params.n_max <= (int) result.size()) ||""")
    insert("        for (auto & dp : dparams) {", """        if (pm.active()) pm.draft_us = ggml_time_us()-pm.start_us;
        for (auto & dp : dparams) {""")
    insert("uint16_t /*n_accepted*/, bool /*is_other*/) override {\n        // noop",
           "uint16_t accepted, bool other) override {\n        if (pm.active() && !other) pm.finish(accepted, ggml_time_us());")
    # Independent draft-free experiment, leaving all stock modes untouched.
    start, section = tail.split("struct common_speculative_impl_ngram_simple :", 1)
    ngram, end = section.split("struct common_speculative_impl_ngram_map_k :", 1)
    ngram = ngram.replace("    common_ngram_simple_config config;", """    common_ngram_simple_config config;
    pagemoe_repair edit;
    pagemoe_device device;""")
    ngram = ngram.replace("const llama_tokens & /*prompt*/) override {", """const llama_tokens & prompt) override {
        edit.reset(int(prompt.size()));
        device.reset(int(prompt.size()));
        if ((device.active || edit.active) && n_seq != 1) throw std::runtime_error("PageMoE requires one slot");""")
    anchor = "            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);"
    if ngram.count(anchor)!=1 or any(ngram.count(part)!=1 for part in
            ("edit.reset","device.reset","pagemoe_repair edit;","pagemoe_device device;")):
        raise ValueError("unexpected upstream lookup implementation")
    ngram = ngram.replace(anchor, """            if (device.active) {
                if (dp.result_q || !dp.prompt || int(dp.prompt->size()) != dp.pos0)
                    throw std::runtime_error("device requires one greedy text request");
                const int cap = dp.n_max > 0 ? std::min(dp.n_max, int(params.size_m)) : int(params.size_m);
                *dp.result = device.draft(*dp.prompt, dp.id_last, cap, ggml_time_us());
            } else if (edit.active) {
                if (dp.result_q || !dp.prompt || int(dp.prompt->size()) != dp.pos0) {
                    throw std::runtime_error("PageMoE requires greedy contiguous text without shifts");
                }
                const int cap = dp.n_max > 0 ? std::min(dp.n_max, int(params.size_m)) : int(params.size_m);
                *dp.result = edit.metered ? edit.meter(*dp.prompt, dp.id_last, cap)
                                          : edit.draft(*dp.prompt, dp.id_last, cap);
                if (edit.guarded) {
                    *dp.result = edit.guard(*dp.prompt, dp.id_last, dp.n_max, *dp.result,
                        [&](const llama_tokens & history, llama_token last) {
                            return common_ngram_simple_draft(config, history, last);
                        });
                }
            } else {
                *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
            }""")
    tail = (start+"struct common_speculative_impl_ngram_simple :"+ngram+
            "struct common_speculative_impl_ngram_map_k :"+end)
    header = path.with_name("pagemoe_policy.h")
    repair = path.with_name("pagemoe_repair.h")
    pulse = path.with_name("pulse.h")
    device = path.with_name("pagemoe_device.h")
    ledger = path.with_name("ledger.h")
    if ledger.exists() or device.exists() or header.exists() or repair.exists() or pulse.exists():
        raise ValueError("refusing to overwrite a previous adapter")
    for f,text in extra:
        f.write_text(text)
    shutil.copyfile(Path(__file__).with_name("ledger.h"), ledger)
    shutil.copyfile(Path(__file__).with_name("device.h"), device)
    shutil.copyfile(Path(__file__).with_name("pulse.h"), pulse)
    shutil.copyfile(Path(__file__).with_name("policy.h"), header)
    shutil.copyfile(Path(__file__).with_name("repair.h"), repair)
    path.write_text('#include "pagemoe_device.h"\n#include "pagemoe_repair.h"\n#include "pagemoe_policy.h"\n'+before+"struct common_speculative_impl_draft_simple :"+
                    impl+"// EAGLE3 speculative decoding state"+tail)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
