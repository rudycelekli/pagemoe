// One request, one text slot. Prices are monotonic microseconds. The draft
// cursor may lag arbitrarily until the first proposal, then by at most two.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

struct pagemoe_relay {
    bool enabled = std::getenv("PAGEMOE_RELAY") != nullptr;
    // Only the research runner sets these. Hold the controller and build
    // constant while changing one mechanism at a time.
    bool bulk=std::getenv("PAGEMOE_RELAY_BULK")!=nullptr;
    bool fixed=std::getenv("PAGEMOE_RELAY_FIXED")!=nullptr;
    bool persist=std::getenv("PAGEMOE_RELAY_PERSIST")!=nullptr;
    bool aligned=std::getenv("PAGEMOE_RELAY_ALIGNED")!=nullptr;
    int step=0, previous=-1, cursor=0, rounds=0, produced=0, losses=0;
    int64_t start=0, slice=0, samples[3]={}, single=0, spent=0;
    int width=32;
    bool paired=false, retired=false;

    // Returning zero means a target-only step unless paired is already set.
    int plan(int pos,int kv,int64_t now) {
        const int delta=pos-previous;
        const int64_t elapsed=step ? now-start : 0;
        if (pos<0 || kv<0 || kv>pos || (!paired && !retired && kv!=cursor) ||
            (step && (elapsed<slice || delta<1 || delta>1+int(paired))))
            throw std::runtime_error("invalid relay frontier");
        // Preserve eager proposal positions for the diagnostic. Move only
        // the full, single-batch draft prompt across first-token emission.
        if (aligned) {
            previous=pos;
            start=now;
            slice=0;
            return step++==0 ? pos-kv : 0;
        }
        if (step && step<=3) {
            samples[step-1]=std::max<int64_t>(1,elapsed);
            if (step==3) {
                std::sort(samples,samples+3);
                single=samples[1];
            }
        }
        if (paired && !retired) {
            spent+=elapsed-slice;
            produced+=delta;
            if (++rounds==12) {
                const int64_t reference=single*produced;
                losses=100*spent>105*reference ? losses+1 : 0;
                if (!persist && (losses>=2 || 100*spent>120*reference)) retired=true;
                rounds=produced=0;
                spent=0;
            }
        }
        previous=pos;
        start=now;
        slice=0;
        ++step;
        return !paired && single ? std::min(bulk ? 1536 : fixed ? 32 : width,pos-kv) : 0;
    }

    bool commit(int kv,int take,int64_t duration) {
        if (take) {
            slice=std::max<int64_t>(1,duration);
            // Aim for at most 60% of one target interval. This is a prediction,
            // not a deadline. Round down to the 16-column tile boundary.
            width=int(std::clamp<int64_t>(3*single*take/(5*slice*16),1,8))*16;
            cursor=kv+take;
            paired=cursor==previous;
        }
        return paired && !retired;
    }
};
