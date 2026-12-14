// Online CPU cost model. State is reset per request. Times are microseconds.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

struct pagemoe_pulse {
    int position = -1, depth = 0, rounds = 0, probes = 0, idle = 0, since_plain = 0;
    int64_t start = 0;
    double single = 0, marginal = 0, debt_price = 0;
    double trials[4] = {}, hits[4] = {};
    int last_debt = 0;
    int choose(int pos, int debt, int64_t now) {
        const int64_t elapsed = position < 0 ? 0 : now-start;
        if (position >= 0) {
            int advance = pos-position;
            if (elapsed <= 0 || advance < 1 || advance > depth+1)
                throw std::runtime_error("discontinuous PageMoE timing trace");
            ++rounds;
            if (depth == 0) {
                single = single == 0 ? elapsed : .75*single + .25*elapsed;
                ++idle;
                since_plain = 0;
            } else {
                // Charge the first token of the next draft separately. Catch-up
                // replays the previous committed block, even after a rejection.
                const int accepted = advance-1;
                for (int k=0; k<4; ++k) {
                    // A shorter draft would have had the same accepted prefix
                    // under a fixed transcript. Never infer past a censored hit.
                    if (k >= depth || k > accepted) break;
                    trials[k] = .90*trials[k]+1;
                    hits[k] = .90*hits[k]+(k<accepted);
                }
                double cost = std::max(0., elapsed - single - debt_price*last_debt)/depth;
                cost = std::min(cost, 2*single);
                marginal = probes ? .75*marginal+.25*cost : cost;
                ++probes;
                ++since_plain;
                idle = 0;
            }
        }
        position = pos;
        start = now;
        last_debt = debt;
        depth = select(debt);
        std::fprintf(stderr,"PMPULSE %d %d %lld %d\n",pos,debt,(long long)elapsed,depth);
        return depth;
    }
    int select(int debt) const {
        if (rounds < 3 || since_plain >= 16) return 0;
        if (probes < 2) return 2;
        double survival = 1, expected = 1, best = single*.98;
        int k_best = 0;
        for (int k=1; k<=4; ++k) {
            survival *= (hits[k-1]+2.1)/(trials[k-1]+3.);
            expected += survival;
            double cost = single+k*marginal+debt*debt_price;
            if (cost > single*2.8) break;
            if (cost/expected < best) {
                k_best = k;
                best = cost/expected;
            }
        }
        // Re-open occasionally to detect a change of phase. Stop probing
        // if replaying the deferred prefix itself would be too expensive.
        if (!k_best && idle >= 20 && debt*debt_price < single*.8 && marginal < single)
            return 1;
        return k_best;
    }
    void drafted(int64_t draft_us) {
        // Conservative amortized estimate for one token in a replay batch.
        const double sample = double(draft_us)/(depth+last_debt);
        debt_price = debt_price == 0 ? sample : .8*debt_price+.2*sample;
    }
};
