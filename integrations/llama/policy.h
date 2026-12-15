// PageMoE CPU research controller. One greedy, single-slot text request.
// No target logits, KV contents, prompt fragments or acceptance labels are saved.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include "pulse.h"
#include "ledger.h"
#include "relay.h"

struct pagemoe_policy {
    using ids = std::vector<int32_t>;
    enum mode { stock, deferred, splice, adaptive, pulse, screen, ledger, censored, always };
    pagemoe_ledger learner;
    pagemoe_relay relay;
    bool trace_ids = false;
    pagemoe_pulse clock;
    // A one-candidate alternative: pay for the draft, optionally decline
    // verification, and measure both action prices including draft replay.
    double plain_us = 0, offer_us = 0;
    int last_position = -1, last_offer = 0;
    int64_t last_elapsed = 0;
    void observe(int pos, int64_t now) {
        if (last_position >= 0) {
            last_elapsed = now-start_us;
            if (pos <= last_position || pos > last_position+1+last_offer || last_elapsed<=0)
                throw std::runtime_error("discontinuous screen interval");
            double & price = last_offer ? offer_us : plain_us;
            price = price ? .875*price + .125*last_elapsed : double(last_elapsed);
        }
        last_position = pos;
    }
    bool offer(double probability) {
        const double price = plain_us && offer_us ? offer_us/plain_us-1 : .65;
        const int threshold = int(1000000*std::clamp(price+.08,.55,.96));
        const int confidence = int(1000000*probability);
        last_offer = confidence >= threshold;
        std::fprintf(stderr,"PMSCREEN %d %d %lld %d %d %d\n",last_position,catchup,
                     (long long)last_elapsed,confidence,threshold,last_offer);
        return last_offer;
    }
    mode strategy = stock;
    int pending = -1, catchup = 0, copied = 0;
    int trials[4] = {}, hits[4] = {};
    int copy_limit = 28;
    std::vector<int> bins;
    int64_t start_us = 0, draft_us = 0;
    double cost_ratio = 0.14, survival = 1.0, gain = 1.0;
    void reset() {
        *this = pagemoe_policy();
        const char * value = std::getenv("PAGEMOE_POLICY");
        if (!value) return;
        if (!std::strcmp(value, "deferred")) strategy = deferred;
        if (!std::strcmp(value, "splice")) strategy = splice;
        if (!std::strcmp(value, "ledger")) strategy = ledger;
        if (!std::strcmp(value, "censored")) strategy = censored;
        if (!std::strcmp(value, "always")) strategy = always;
        trace_ids = std::getenv("PAGEMOE_PUBLIC_TRIAL") != nullptr;
        if (!std::strcmp(value, "screen")) strategy = screen;
        if (!std::strcmp(value, "pulse")) strategy = pulse;
        if (!std::strcmp(value, "adaptive")) strategy = adaptive;
    }
    bool active() const { return strategy != stock; }
    void begin(int pos, int debt, int64_t now) {
        if (strategy == screen) observe(pos,now);
        if (strategy >= ledger) last_position = pos;
        if (strategy == pulse) clock.choose(pos, debt, now);
        pending = pos;
        start_us = now;
        catchup = debt;
        copied = 0;
        bins.clear();
        survival = gain = 1;
    }
    // Return a suffix continuation only if the longest usable source match
    // is unambiguous. Never read past an already committed position.
    int extend(const ids & prefix, int32_t last, ids & guesses, int limit) {
        if (strategy >= pulse || strategy < splice || limit - int(guesses.size()) < 3) return 0;
        ids history(prefix);
        history.push_back(last);
        history.insert(history.end(), guesses.begin(), guesses.end());
        const int n = int(history.size());
        int best = 2, src = -1, length = 0;
        for (int end=int(prefix.size())-3; end>=3; --end) {
            if (prefix[end-1] != history.back()) continue;
            int k = 1;
            while (k < 16 && k < end && history[n-1-k] == prefix[end-1-k]) ++k;
            if (k < best || k < 3) continue;
            if (k > best) {
                best = k;
                src = end;
                length = std::min({int(prefix.size())-end, copy_limit, limit-int(guesses.size())});
            } else {
                length = std::min(length, int(prefix.size())-end);
                int j = 0;
                while (j < length && prefix[src+j] == prefix[end+j]) ++j;
                length = j;
            }
        }
        if (length < 3) return 0;
        guesses.insert(guesses.end(), prefix.begin()+src, prefix.begin()+src+length);
        return copied = length;
    }
    bool stop(double confidence) {
        const int b = std::min(3, int(confidence*4));
        bins.push_back(b);
        if (strategy == pulse) return int(bins.size()) >= clock.depth;
        if (strategy != adaptive) return false;
        // Empirical agreement is observed only up to the first rejection.
        const double p = (hits[b] + 5*(0.28+0.70*confidence))/(trials[b]+5);
        survival *= p;
        gain += survival;
        // Another step pays for draft work and another verifier position.
        const double price = std::min(0.9, cost_ratio + 0.055);
        return bins.size() >= 12 || survival*0.83*(1+price*bins.size()) <= gain*price;
    }
    void finish(int accepted, int64_t now) {
        if (strategy == pulse) clock.drafted(draft_us);
        const int model = int(bins.size());
        for (int j=0; j<model && j<=accepted; ++j) {
            ++trials[bins[j]];
            if (j < accepted) ++hits[bins[j]];
        }
        if (strategy == adaptive && copied) {
            if (accepted <= model) copy_limit = std::max(6, copy_limit/2);
            else if (accepted == model+copied) copy_limit = std::min(32, copy_limit+4);
        }
        const int64_t verify_us = std::max<int64_t>(1, now-start_us-draft_us);
        if (model) {
            double price = double(draft_us) / model / verify_us;
            cost_ratio = 0.65*cost_ratio + 0.35*std::min(1., price);
        }
        if (strategy >= ledger) std::fputs("\n", stderr);
        std::fprintf(stderr, "PMROUND %d %d %d %d %lld %lld\n", model, copied, accepted,
                     catchup, (long long) draft_us, (long long) verify_us);
    }
};
