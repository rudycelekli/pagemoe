"""Apply PageMoE only to a clean, pinned llama.cpp experiment checkout."""
import hashlib
from pathlib import Path
import shutil
import sys


def install(root):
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
    insert("        // copy the entries", """        // b13171 rewinds the draft KV before verification. Defer its replay
        // until we know the committed prefix, then merge with the next call.
        if (pm.active() && pm.pending >= 0) {
            if (batch_in.size() == 0 || batch_in.tokens[0].pos[0] != pm.pending) {
                throw std::runtime_error("PageMoE requires contiguous single-request decoding");
            }
            pm.pending = -1;
            return true;
        }
        // copy the entries""")
    insert("            batch.add(dp.id_last, dp.pos0, seq_id, true);", """            if (pm.active()) {
                if (dp.result_q || !dp.prompt || int(dp.prompt->size()) != dp.pos0) {
                    throw std::runtime_error("PageMoE requires greedy contiguous text without shifts");
                }
                const int cursor = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id)+1;
                const int debt = dp.pos0-cursor;
                if (debt < 0 || debt+1 > int(llama_n_batch(ctx_dft))) {
                    throw std::runtime_error("PageMoE draft frontier out of range");
                }
                pm.begin(dp.pos0, debt, ggml_time_us());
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
    header = path.with_name("pagemoe_policy.h")
    if header.exists():
        raise ValueError("refusing to overwrite a previous adapter")
    shutil.copyfile(Path(__file__).with_name("policy.h"), header)
    path.write_text('#include "pagemoe_policy.h"\n'+before+"struct common_speculative_impl_draft_simple :"+
                    impl+"// EAGLE3 speculative decoding state"+tail)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
