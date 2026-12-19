// g++ -O3 -std=c++17 -ffp-contract=off -shared -static -o fixed.dll fixed.cpp
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API void fixed(const int draws, const int n, const uint8_t *w, const uint8_t *bins,
               const double *res, const double *loss, double *scores) {
    for(int b=0; b<draws; ++b) {
        double a[15]={}, ll=0.;
        for(int i=0; i<n; ++i) {
            const double wi=w[(long long)b*n+i];
            a[bins[i]]+=wi*res[i];
            ll+=wi*loss[i];
        }
        double ec=0.;
        for(double t:a)ec+=std::abs(t);
        scores[b*2]=ll/n; scores[b*2+1]=ec/n;
    }
}
