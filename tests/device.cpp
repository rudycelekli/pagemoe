#include "../integrations/llama/device.h"
#include <iostream>
#include <sstream>
#include <string>

// Compare candidate IDs and decisions against the independent Python implementation.
// The test driver supplies one recorded prefix per call, without target logits.
int main() {
    std::string line;
    int source;
    if (!(std::cin >> source)) return 1;
    pagemoe_device ctl;
    ctl.reset(source);
    int64_t t=0,elapsed;
    int cap;
    while (std::cin >> elapsed >> cap && std::getline(std::cin,line)) {
        std::istringstream row(line);
        pagemoe_device::ids prefix;
        int token;
        while (row >> token) prefix.push_back(token);
        token=prefix.back();
        prefix.pop_back();
        t+=elapsed;
        auto guesses=ctl.draft(prefix,token,cap,t);
        for (int x:guesses) std::cout << x << " ";
        std::cout << "\n";
    }
}
