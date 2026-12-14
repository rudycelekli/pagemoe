// Target-only CPU scheduling. One slot and one request, no retained text.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

struct pagemoe_device {
    using ids = std::vector<int32_t>;
    static constexpr int widths[] = {0,1,2,4,8,16,32};
    int actions = 5;
    bool active = false, probing = false;
    int source = 0, previous = 0, last = 0, calls = 0;
    int64_t start = 0, spent = 0, reserve = 0;
    std::array<int64_t,7> price{}, live{};

    struct forecast {
        int group = 0;
        ids tokens;
        int matched = 0;
    };
    std::vector<forecast> pending;
    int hits[4][32] = {}, trials[4][32] = {};

    void reset(int n) {
        *this = pagemoe_device();
        const char * mode = std::getenv("PAGEMOE_POLICY");
        if (mode && (!std::strcmp(mode,"wide") || !std::strcmp(mode,"probe32"))) actions=7;
        probing = mode && (!std::strcmp(mode,"probe") || !std::strcmp(mode,"probe32"));
        active = probing || actions==7 || (mode && !std::strcmp(mode,"device"));
        source = n;
        if (!active || probing) return;
        const char * values = std::getenv("PAGEMOE_PRICES");
        for (int i=0; i<actions; ++i) {
            auto & v=price[i];
            if (!values || !*values) throw std::runtime_error("missing PageMoE price");
            char * end = nullptr;
            v = std::strtoll(values,&end,10);
            if (v<1 || v>600000000 || (*end && *end!=','))
                throw std::runtime_error("invalid PageMoE price");
            values = *end ? end+1 : end;
        }
        live = price;
        // Protect the premium of one retry after a weak match fails.
        // Only a strong source anchor can spend this final reserve.
        const char * option = std::getenv("PAGEMOE_RESERVE");
        if (option && !std::strcmp(option,"1")) {
            int64_t cheapest=INT64_MAX;
            for (int i=1;i<actions;++i)
                if (100*price[i]<98*(1+widths[i])*price[0])
                    cheapest=std::min(cheapest,price[i]);
            if (cheapest!=INT64_MAX) reserve=std::max<int64_t>(0,cheapest-price[0]);
        }
    }

    // At prefix length n only h[0:n] may be used, even for a replayed origin.
    forecast predict(const ids & h, int n) const {
        int best=2, cursor=-1;
        for (int end=3;end<n;++end) {
            int errors=0,score=0;
            for (int j=1;j<=std::min({end,n-source,24});++j) {
                if (h[n-j]==h[end-j]) ++score;
                else if (end>=source || ++errors>1) break;
                else score-=2;
            }
            if (end==source || (end>source && end-source<3)) continue;
            if (score>best) { cursor=end; best=score; }
        }
        forecast result;
        if (cursor<0) return result;
        bool input=cursor<source;
        result.group=(input?0:2)+(best>=8);
        for (int p=cursor;p<std::min(cursor+widths[actions-1],input?source:n);++p) {
            int32_t token=h[p];
            // Learn a consistent single-ID rewrite only from supported alignments.
            if (input && best>=8) {
                int32_t replacement=-1;
                for (int j=3;j<=std::min(cursor-2,n-source-2);++j) {
                    if (h[cursor-j]!=token || h[cursor-j-2]!=h[n-j-2] ||
                        h[cursor-j-1]!=h[n-j-1] || h[cursor-j+1]!=h[n-j+1] ||
                        h[cursor-j+2]!=h[n-j+2]) continue;
                    if (replacement>=0 && replacement!=h[n-j]) { replacement=token; break; }
                    replacement=h[n-j];
                }
                if (replacement>=0) token=replacement;
            }
            if (token==151643 || token==151645) break;
            result.tokens.push_back(token);
        }
        return result;
    }

    void observe(int32_t token) {
        // Label exactly one new horizon per pending origin, even after a miss.
        for (auto & q : pending) {
            int j=std::abs(q.matched);
            bool same=q.matched>=0 && q.tokens[j]==token;
            ++trials[q.group][j];
            hits[q.group][j]+=same;
            q.matched=same?j+1:-(j+1);
        }
        pending.erase(std::remove_if(pending.begin(),pending.end(),[](const forecast & q) {
            return std::abs(q.matched)==int(q.tokens.size());
        }),pending.end());
    }

    int choose(const forecast & q, int cap, int64_t credit) const {
        // Prior survival at each horizon in basis points. No training corpus.
        static constexpr int initial[4][8]={
            {6200,4900,4000,3200,2600,2100,1700,1400},
            {9700,9500,9300,9100,8900,8700,8500,8300},
            {5500,4200,3200,2400,1800,1400,1100,900},
            {8800,8000,7300,6600,6000,5400,4900,4400}
        };
        int selected=0, expected=10000, gain=10000, g=q.group;
        for (int a=1;a<actions && widths[a]<=cap && widths[a]<=int(q.tokens.size());++a) {
            for (int j=widths[a-1];j<widths[a];++j) {
                const int prior=j<8?initial[g][j]:std::max(0,initial[g][7]-200*(j-7));
                gain+=(8*prior+10000*hits[g][j])/(8+trials[g][j]);
            }
            if (price[a]+(g==1?0:reserve)>credit+price[0]) continue;
            if (live[a]*1000000>=98*live[0]*gain) continue;
            if (live[a]*expected < live[selected]*gain) {
                selected=a;
                expected=gain;
            }
        }
        return selected;
    }

    ids draft(const ids & prefix,int32_t token,int cap,int64_t now) {
        const int n=int(prefix.size())+1-source;
        const int64_t elapsed=calls?now-start:0;
        if (n<=previous || n-previous>1+widths[last] || (calls && elapsed<=0))
            throw std::runtime_error("invalid device timeline");
        start=now;
        if (probing) {
            // Rotate the widths over five sweeps. One extra call closes the last clock.
            const int stop=actions*5;
            int a=calls<stop?(calls%actions+2*(calls/actions))%actions:0;
            if (widths[a]>cap) throw std::runtime_error("calibration too short");
            if (calls<=stop) std::fprintf(stderr,"PMPROBE %d %lld %d\n",n,(long long)elapsed,widths[a]);
            ++calls;
            previous=n;
            last=a;
            return ids(widths[a],0);
        }
        if (calls) {
            auto & v=live[last];
            v=(7*v+std::clamp<int64_t>(elapsed,price[last]/2,2*price[last]))/8;
        }
        ids h(prefix);
        h.push_back(token);
        for (int i=previous;i<n;++i) {
            if (i>previous) {
                auto q=predict(h,source+i);
                if (!q.tokens.empty()) pending.push_back(q);
            }
            observe(h[source+i]);
        }
        auto q=predict(h,source+n);
        if (!q.tokens.empty()) pending.push_back(q);
        const int64_t credit=(n-1+4)*price[0]-spent;
        if (credit<0) throw std::runtime_error("device budget violated");
        last=choose(q,cap,credit);
        spent+=price[last];
        ++calls;
        previous=n;
        std::fprintf(stderr,"PMDEVICE %d %lld %d %d %lld %d\n",n,(long long)elapsed,
                     q.group,int(q.tokens.size()),(long long)credit,widths[last]);
        q.tokens.resize(widths[last]);
        return q.tokens;
    }
};
