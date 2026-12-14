// Single request, text only. Reconstruct a substitution channel from aligned
// committed tokens. No instruction parser, cross-request memory or extra weights.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

struct pagemoe_repair {
    using ids = std::vector<int32_t>;
    int source = 0;
    bool paced = false, metered = false, active = false, learn = false, guarded = false;
    int cursor = 1, calls = 0, completed = 0, work = 0, credit = 0, previous = 0;

    void reset(int n) {
        *this = pagemoe_repair();
        source = n;
        const char * mode = std::getenv("PAGEMOE_POLICY");
        guarded = mode && !std::strcmp(mode, "guarded");
        if (mode && !std::strcmp(mode, "paced4")) burst = 4;
        paced = burst == 4 || (mode && !std::strcmp(mode, "paced"));
        metered = paced || (mode && !std::strcmp(mode, "metered"));
        learn = metered || guarded || (mode && !std::strcmp(mode, "repair"));
        active = learn || (mode && !std::strcmp(mode, "align"));
    }

    // Replay the pinned upstream lookup on committed output only. The
    // virtual call starting at cursor had that many more slots available.
    template<typename F>
    ids guard(const ids & prefix, int32_t last, int available, ids candidate, F lookup) {
        ids history(prefix);
        history.push_back(last);
        const int n = int(history.size())-source;
        if (n <= previous || (previous == 0 && n != 1)) {
            throw std::runtime_error("PageMoE requires contiguous calls after prefill");
        }
        previous = n;
        ids remaining;
        int matched = 0;
        for (;;) {
            const int pos = source+cursor-1;
            remaining = lookup(ids(history.begin(), history.begin()+pos), history[pos]);
            if (available > 0 && int(remaining.size()) > available+n-cursor)
                remaining.resize(available+n-cursor);
            matched = 0;
            while (matched < int(remaining.size()) && cursor+matched < n &&
                    remaining[matched] == history[source+cursor+matched]) ++matched;
            if (cursor+matched == n) break;
            ++completed;
            credit += 1+int(remaining.size());
            cursor += matched+1;
        }
        remaining.erase(remaining.begin(), remaining.begin()+matched);
        const int budget = credit+matched+8-work;
        if (budget < 0 || calls > completed) throw std::runtime_error("PageMoE guard invariant");
        int common = 0;
        while (common < int(candidate.size()) && common < int(remaining.size()) &&
               candidate[common] == remaining[common]) ++common;
        if (candidate.empty() || budget == 0 || (calls == completed && common < int(remaining.size()))) {
            candidate = remaining;
        } else if (int(candidate.size()) > common+budget) {
            candidate.resize(common+budget);
        }
        ++calls;
        work += 1+int(candidate.size());
        std::fprintf(stderr, "PMGUARD %d %d %d %d %d\n", n, calls, work, completed, budget);
        return candidate;
    }

    // Spend only savings already established by the target. Even if the
    // first guess fails, a verification advances by one token.
    ids meter(const ids & prefix, int32_t last, int cap) {
        const int n = int(prefix.size())+1-source;
        const int balance = 8+3*(n-1)-calls-2*work;
        if (n <= previous || n-previous > (previous ? last_width : 1) || balance < 0)
            throw std::runtime_error("PageMoE metered prefix inconsistent");
        const int allowed = std::min({cap, 16, balance/2});
        ids guesses = draft(prefix, last, allowed);
        if (paced) {
            if (last_width > 1) pace = n-previous == last_width ? std::min(burst, pace*2) : 1;
            if (int(guesses.size()) > pace) guesses.resize(pace);
            // Both pinned Qwen3 tokenizers have these end markers.
            auto stop = std::find_if(guesses.begin(), guesses.end(),
                                     [](int32_t t) { return t == 151645 || t == 151643; });
            guesses.erase(stop, guesses.end());
        }
        ++calls;
        previous = n;
        last_width = 1+int(guesses.size());
        work += last_width;
        std::fprintf(stderr, "PMMETER %d %d %d %d\n", n, calls, work, balance);
        return guesses;
    }
    int last_width = 0, pace = 1, burst = 16;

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
        if (cursor < 0 || (metered && best < 8)) return {};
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
