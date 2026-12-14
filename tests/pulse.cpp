#include "../integrations/llama/policy.h"
#include <cassert>
#include <cstdlib>

// Feed two virtual machines the same perfect agreement. Only clock prices differ.
int main(int argc, char **argv) {
    assert(argc==2);
    if(std::atoi(argv[1])==0) {
        pagemoe_policy screen;
        screen.strategy=pagemoe_policy::screen;
        screen.begin(22,0,100);
        assert(!screen.offer(.40));
        screen.begin(23,1,1100);
        assert(screen.offer(.85));
        screen.begin(25,2,3000);
        assert(!screen.offer(.90));
        screen.begin(26,1,4200);
        assert(screen.offer(.99));
        return 0;
    }
    pagemoe_pulse policy;
    int64_t now=100;
    int pos=91, debt=0;
    for(int i=0;i<48;++i) {
        int depth=policy.choose(pos,debt,now);
        assert(depth>=0 && depth<=4);
        int64_t price=std::atoi(argv[1]);
        int64_t draft=depth?10*(debt+depth):0;
        if(depth) {
            policy.drafted(draft);
            std::fprintf(stderr,"PMROUND %d 0 %d %d %lld %lld\n",depth,depth,debt,
                         (long long)draft,(long long)(1000+price*depth));
        }
        now+=1000+price*depth+draft;
        pos+=1+depth;
        debt=depth?depth+1:debt+1;
    }
}
