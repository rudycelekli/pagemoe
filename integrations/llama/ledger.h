// One-candidate CPU speculation with feedback from declined guesses.
// All timings are integer microseconds. One greedy slot per request.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

struct pagemoe_ledger {
    int64_t verify[2] = {}, draft[3] = {}, last_start = 0, last_cost = 0;
    int seen[8] = {}, hits[8] = {};
    int last_pos = -1, last_bin = -1, last_id = -1, last_action = 0, step = 0;

    static void update(int64_t &price, int64_t sample) {
        if (!price) price = sample;
        else price += (std::clamp(sample, std::max<int64_t>(1,price/2), price*2)-price)/8;
    }

    bool decide(int pos, int debt, int64_t start, int64_t now, int last_token,
                int candidate, int confidence, bool censored, bool always, bool trace_ids) {
        const int64_t elapsed = step ? start-last_start : 0;
        if (debt<0 || debt>2 || (step && (pos-last_pos != debt || debt<1 || debt>1+last_action ||
            elapsed<last_cost)) || (!step && debt)) throw std::runtime_error("invalid ledger transition");
        if (step) {
            // After a declined offer the next committed token identifies a
            // virtual hit without another target call. No lookahead past it.
            const int hit = last_action ? int(debt==2) : int(last_id==last_token);
            if (last_action || !censored) {
                ++seen[last_bin];
                hits[last_bin] += hit;
            }
            update(verify[last_action], std::max<int64_t>(1,elapsed-last_cost));
        }
        last_cost = std::max<int64_t>(1,now-start);
        update(draft[debt],last_cost);
        // Ignoring the first and terminal boundary terms, an accepted token
        // removes one single round but turns a debt-1 draft into debt-2.
        const int64_t d1 = draft[1] ? draft[1] : draft[0];
        const int64_t d2 = draft[2] ? draft[2] : d1;
        const int64_t value = std::max<int64_t>(1,verify[0]+2*d1-d2);
        const int64_t extra = verify[1]-verify[0];
        const int bin = std::clamp(confidence/125000,0,7);
        const int posterior = (4*confidence+1000000*hits[bin])/(4+seen[bin]);
        const int threshold = int(std::clamp<int64_t>(extra*1000000/value,0,1000001));
        // Two initial samples per verification shape. Rare refresh on a
        // constant schedule, independent of the current agreement label.
        const int phase = step%32;
        const bool offer = always || (step<4 || phase<2 ? phase%2==0 : posterior>=threshold);
        if (trace_ids) {
            std::fprintf(stderr,"\nPMLEDGER %d %d %lld %lld %d %d %d %d %d\n",
                pos,debt,(long long)elapsed,(long long)last_cost,candidate,confidence,posterior,threshold,int(offer));
        }
        last_id = candidate;
        last_action = int(offer);
        last_start = start;
        last_pos = pos;
        last_bin = bin;
        ++step;
        return offer;
    }
};
