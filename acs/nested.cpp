// Paired finite-subset means and binned residuals at two evaluation sizes.
// No input/output, random number generation, fitting or rule selection.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void nested(
    int draws, int n, const std::uint8_t* a, const std::int64_t* sizes,
    const double* ll, const double* residual,
    const std::uint8_t* b15, const std::uint8_t* b20, double* out) {
    for (int d=0; d<draws; ++d) {
        const std::uint8_t* mask = a + static_cast<std::size_t>(d)*n;
        double losses[3]={}, x[3][15]={}, y[3][20]={};
        for (int start=0; start<n; start+=512) {
            double block[3]={};
            for (int i=start; i<std::min(n,start+512); ++i) {
                const int h=mask[i];
                block[h]+=ll[i];
                x[h][b15[i]]+=residual[i];
                y[h][b20[i]]+=residual[i];
            }
            losses[0]+=block[0];
            losses[1]+=block[1];
        }
        for (int h=0; h<2; ++h) {
            if (h) {
                losses[1]+=losses[0];
                for(int k=0;k<15;++k)x[1][k]+=x[0][k];
                for(int k=0;k<20;++k)y[1][k]+=y[0][k];
            }
            double e=0,f=0;
            for (double z:x[h])e+=std::abs(z);
            for (double z:y[h])f+=std::abs(z);
            const double m=static_cast<double>(sizes[2*d+h]);
            *out++=losses[h]/m;
            *out++=e/m;
            *out++=f/m;
        }
    }
}
