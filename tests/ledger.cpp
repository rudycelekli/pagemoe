#include "../integrations/llama/ledger.h"
#include <cstdlib>

int main(int argc,char **argv) {
    if (argc!=3) return 1;
    int price = std::atoi(argv[1]), variant = std::atoi(argv[2]);
    pagemoe_ledger policy;
    int pos = 6, debt = 0;
    int64_t clock = 1000;
    // Token t is 100+t. A drift in agreement midway through the trace
    // makes ignoring the non-offered tokens observable.
    for (int i=0; i<115; ++i) {
        int q = (i%3==0 ? 980000 : 485000);
        bool hit = i<25 ? i%5==0 : i%6!=2;
        int64_t now = clock + 40 + 19*debt + i%7;
        bool offer = policy.decide(pos,debt,clock,now,100+pos-6,
                hit ? 101+pos-6 : 12, q,variant==1,variant==2,true);
        if (offer) std::printf("1 0 %d %d %lld 500\n",int(hit),debt,(long long)(now-clock));
        clock = now + 500 + offer*price + i%13;
        debt = 1 + int(offer && hit);
        pos += debt;
    }
    if (variant==3) {
        try { policy.decide(pos+4,debt,clock,clock+50,0,0,0,false,false,false); }
        catch (const std::runtime_error &) { return 0; }
        return 2;
    }
    return 0;
}
