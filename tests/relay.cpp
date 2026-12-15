#include "../integrations/llama/relay.h"

int main(int argc,char **argv) {
    if (argc!=5) return 1;
    pagemoe_relay r;
    const int duration=std::atoi(argv[1]), cost=std::atoi(argv[2]);
    r.bulk=std::atoi(argv[3])==1;
    r.fixed=std::atoi(argv[3])==2;
    r.persist=std::atoi(argv[3])==3;
    int pos=std::atoi(argv[4]),kv=0;
    int64_t now=10000;
    for (int i=0;i<64;++i) {
        const auto elapsed=i ? now-r.start : 0;
        int take=r.plan(pos,kv,now);
        bool offer=r.commit(kv,take,take*duration);
        std::printf("%d %d %lld %lld %d %lld %d\n",pos,kv,(long long)elapsed,
            (long long)r.single,take,(long long)r.slice,int(offer));
        kv=offer ? pos : kv+take;
        now+=r.slice+(offer ? cost : 1000);
        ++pos;
    }
    return 0;
}
