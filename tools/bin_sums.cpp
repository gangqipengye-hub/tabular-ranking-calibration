// Aggregate 60 equal-width groups, preserving the original test row order.
#include <cstdint>
#ifdef _WIN32
#define EX extern "C" __declspec(dllexport)
#else
#define EX extern "C"
#endif
EX void sums(const uint8_t* w,const uint8_t* bin,const double* err,double* out,int n,int B){
 for(int b=0;b<B;b++){
  auto row=w+static_cast<long long>(b)*n;
  auto dst=out+60*b;
  for(int i=0;i<n;i++)dst[bin[i]]+=row[i]*err[i];
 }
}
