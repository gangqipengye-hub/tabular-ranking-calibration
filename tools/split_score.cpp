// CPU scoring only. Both sides are recorded before any policy is applied.
// A mask uses 0 for the first subset, 1 for the second and 2 for unused rows.
#include <algorithm>
#include <cmath>
#include <cstdint>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" EXPORT void split_score(
        int draws, int n, int size, const std::uint8_t* masks,
        const double* loss, const double* residual,
        const std::uint8_t* bin15, const std::uint8_t* bin20, double* out) {
    for (int r=0; r<draws; ++r) {
        const std::uint8_t* mask = masks + static_cast<std::size_t>(r) * n;
        double sums[3] = {};
        double err15[3][15] = {};
        double err20[3][20] = {};
        // Block sums keep long log-loss reductions stable.
        for (int a=0; a<n; a+=512) {
            double block[3] = {};
            int end=std::min(n, a+512);
            for (int i=a; i<end; ++i) {
                const int j=mask[i];
                block[j]+=loss[i];
                err15[j][bin15[i]]+=residual[i];
                err20[j][bin20[i]]+=residual[i];
            }
            sums[0]+=block[0];
            sums[1]+=block[1];
        }
        for(int j=0;j<2;++j) {
            double e15=0, e20=0;
            for (double v:err15[j]) e15+=std::abs(v);
            for (double v:err20[j]) e20+=std::abs(v);
            *out++=sums[j]/size;
            *out++=e15/size;
            *out++=e20/size;
        }
    }
}
