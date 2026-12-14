#include "../integrations/llama/policy.h"
#include "../integrations/llama/repair.h"
#include <cassert>
#include <random>

int main() {
    using Policy = pagemoe_policy;
    Policy p;
    Policy::ids h = {1,2,3,4,5,6,7,8,9,1};
    Policy::ids guesses = {3};
    assert(p.extend(h,2,guesses,6)==0);
    p.strategy=Policy::adaptive;
    p.begin(10,0,1);
    assert(p.extend(h,2,guesses,6)==5);
    assert((guesses==Policy::ids{3,4,5,6,7,8}));
    assert(p.copied==5);
    h = {1,2,3,4,5,6,7,1,2,3,4,5,6,8,1,2};
    p.begin(16,0,1);
    guesses.clear();
    assert(p.extend(h,3,guesses,8)==3);
    assert((guesses==Policy::ids{4,5,6}));
    p.begin(16,0,1);
    guesses.clear();
    h[11]=9;
    assert(p.extend(h,3,guesses,8)==0);
    p.begin(16,0,1);
    for(int i=0;i<6;++i) p.stop(0.99);
    p.draft_us=100;
    p.finish(2,2101);
    assert(p.trials[3]==3 && p.hits[3]==2);
    assert(p.cost_ratio>0 && p.cost_ratio<0.14);
    p.begin(19,3,2200);
    assert(p.bins.empty() && p.catchup==3 && p.copied==0);
    assert(p.hits[3]==2);
    // Same confidence stream, different measured draft / verifier costs.
    int depth[2]={};
    for(int j=0;j<2;++j) {
        Policy a;
        a.strategy=Policy::adaptive;
        a.cost_ratio=j ? 0.8 : 0.01;
        a.begin(10,0,1);
        do { ++depth[j]; } while (!a.stop(.75) && depth[j]<32);
    }
    assert(depth[0]>depth[1] && depth[0]<=12);
    pagemoe_repair edit;
    edit.source=12;
    Policy::ids sample={0,1,2,3,4,5,6,7,2,9,10,11, 0,1,90,3,4,5};
    assert((edit.draft(sample,6,4)==Policy::ids{7,2,9,10}));
    edit.learn=true;
    assert((edit.draft(sample,6,4)==Policy::ids{7,90,9,10}));
    assert(edit.draft(sample,6,1).size()==1);
    // Even a contradictory unchanged occurrence must veto future transfers.
    edit.source=16;
    sample={0,1,2,3,4,5,6,7,2,9,10,11,12,13,2,15, 0,1,90,3,4,5,6,7,2,9,10};
    assert((edit.draft(sample,11,4)==Policy::ids{12,13,2,15}));
    // No uniquely best position.
    edit.source=8;
    assert(edit.draft({1,2,3,4,1,2,3,5,1,2},3,4).empty());
    edit.reset(3);
    auto base = [](const Policy::ids &, int32_t) { return Policy::ids{4,5,6}; };
    assert((edit.guard({1,2,3},1,32,{9,8},base)==Policy::ids{4,5,6}));
    assert((edit.guard({1,2,3,1,4,5,6},7,32,{4,5,6,7},base)==Policy::ids{4,5,6,7}));
    edit.reset(3);
    auto blank = [](const Policy::ids &, int32_t) { return Policy::ids{}; };
    assert(edit.guard({1,2,3},1,32,Policy::ids(25,3),blank).size()==8);
    assert(edit.guard({1,2,3,1},2,31,Policy::ids(25,3),blank).empty());
    // A fully accepted first burst grows the next. One disagreement
    // resets the pace. No proposal may cross the source end marker.
    for (int burst : {0,4,16}) {
        bool paced = burst != 0;
        pagemoe_repair m;
        m.active = m.learn = m.metered = true;
        m.paced = paced;
        if (paced) m.burst = burst;
        Policy::ids src;
        for (int i=0;i<48;++i) src.push_back(i);
        src.push_back(151645);
        src.push_back(123);
        m.source=int(src.size());
        auto trace = src;
        int emitted = 1;
        while (emitted <= 48) {
            auto result = m.meter(trace,emitted-1,48);
            if (emitted < 8) assert(result.empty());
            if (emitted==8) assert(result.size()==(paced ? 1 : 4));
            if (paced && emitted==10) assert(result.size()==2);
            if (paced) assert(std::find(result.begin(),result.end(),151645)==result.end());
            assert(int(result.size())<=m.burst);
            int step = std::min(int(result.size())+1,49-emitted);
            for(int j=0;j<step;++j) trace.push_back(emitted-1+j);
            emitted+=step;
            assert(m.calls+2*m.work<=3*(emitted-1)+8);
        }
    }
    std::mt19937 rng(132);
    for(int i=0;i<3000;++i) {
        Policy::ids prefix(rng()%256);
        for(auto & token:prefix) token=rng()%4;
        edit.source=int(rng()%(prefix.size()+1));
        auto repair=edit.draft(prefix,rng()%4,12);
        assert(repair.size()<=12);
        Policy::ids partial(rng()%8);
        for(auto & token:partial) token=rng()%4;
        const Policy::ids orig=partial;
        const int limit=int(partial.size())+rng()%33;
        p.begin(int(prefix.size()),0,1);
        int n=p.extend(prefix,rng()%4,partial,limit);
        assert(int(partial.size())<=limit && int(partial.size())==int(orig.size())+n);
        assert(std::equal(orig.begin(),orig.end(),partial.begin()));
        if(n) {
            assert(n>=3);
            assert(std::search(prefix.begin(),prefix.end(),partial.end()-n,partial.end())!=prefix.end());
        }
    }
}
