// Single request, text only. Reconstruct a substitution channel from aligned
// committed tokens. No instruction parser, cross-request memory or extra weights.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

struct pagemoe_repair {
    using ids = std::vector<int32_t>;
    int source = 0;
    bool active = false, learn = false;

    void reset(int n) {
        source = n;
        const char * mode = std::getenv("PAGEMOE_POLICY");
        learn = mode && !std::strcmp(mode, "repair");
        active = learn || (mode && !std::strcmp(mode, "align"));
    }

    ids draft(const ids & prefix, int32_t last, int cap) const {
        const int n = int(prefix.size())+1-source;
        if (n < 3 || source < 4 || cap <= 0) return {};
        auto out = [&](int i) { return i == n-1 ? last : prefix[source+i]; };
        // Anchor the live output suffix to the original input. Allow one
        // recent edit, even at the last position. Abstain on a tied anchor.
        int cursor = -1, best = 2;
        for (int end=3; end<source; ++end) {
            int errors = 0, score = 0;
            for (int j=1; j<=std::min({24, end, n}); ++j) {
                if (prefix[end-j] == out(n-j)) ++score;
                else {
                    if (++errors > 1) break;
                    score -= 2;
                }
            }
            if (score > best) {
                cursor = end;
                best = score;
            } else if (score == best) cursor = -1;
        }
        if (cursor < 0) return {};
        // A substitution is supported only by two exact tokens on each
        // side. An unchanged or conflicting witness vetoes global reuse.
        std::map<int32_t, int32_t> rules;
        if (learn) {
            for (int i=std::max(0,n-cursor)+2; i+2<n; ++i) {
                int p = cursor-n+i;
                if (prefix[p-2] != out(i-2) || prefix[p-1] != out(i-1) ||
                    prefix[p+1] != out(i+1) || prefix[p+2] != out(i+2)) continue;
                auto entry = rules.emplace(prefix[p], out(i)).first;
                if (entry->second != out(i)) entry->second = prefix[p];
            }
        }
        ids result;
        int changes = 0;
        for (int i=cursor; i<source && int(result.size())<cap; ++i) {
            auto it = rules.find(prefix[i]);
            const int32_t token = it == rules.end() ? prefix[i] : it->second;
            changes += token != prefix[i];
            result.push_back(token);
        }
        std::fprintf(stderr, "PMEDIT %d %d %d\n", n, int(result.size()), changes);
        return result;
    }
};
