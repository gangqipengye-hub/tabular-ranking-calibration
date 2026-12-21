// CPU replay of calibration on the original bootstrap rows.
// group_unique, clipping and 15-bin indexing are the original routines.
#include "iso_scipy.cpp"

inline int bin20(double p, const double* edges) {
    int k = std::min(19, int(p*20));
    if (k > 0 && p < edges[k]) --k;
    if (k < 19 && p >= edges[k+1]) ++k;
    return k;
}

struct DualScore {
    double e15[15] = {}, e20[20] = {};
    void add(double p, int y, int w, const double* g15, const double* g20) {
        const double d = w*(p-y);
        e15[id(p,g15)] += d;
        e20[bin20(p,g20)] += d;
    }
    void finish(int n, double* dst) const {
        double a = 0, b = 0;
        for (double z : e15) a += std::abs(z);
        for (double z : e20) b += std::abs(z);
        dst[0] = a/n;
        dst[1] = b/n;
    }
};

// T is the temperature fitted for this classifier, seed and calibration draw.
// Pool adjacent equal isotonic levels and interpolate across gaps exactly
// as in eval_iso. Internal bin boundaries belong to the bin on their right.
API int dual_grid(int n, int h, const double* x, const double* level, const U8* w,
                  const int* ti, const double* pt, const double* zt, const U8* yt,
                  const double* g15, const double* g20, double T, double* out) {
    if (n < 1 || h < 1 || !std::isfinite(T) || T <= 0) return 1;
    struct Span { double a, b, value; };
    std::vector<Span> spans;
    spans.reserve(500);
    for (int i=0; i<n;) {
        const int start=i;
        const double v=level[i];
        if (!(v >= 0 && v <= 1)) return 2;
        while (i<n && level[i]==v) ++i;
        spans.push_back({x[start],x[i-1],v});
    }
    DualScore temp, iso;
    size_t j=0;
    for (int t=0; t<h; ++t) {
        const int mass=w[ti[t]];
        if (!mass) continue;
        const double p=pt[t];
        while (j+1<spans.size() && p>spans[j].b) ++j;
        const Span& b=spans[j];
        double v=b.value;
        if (j>0 && p<b.a) {
            const Span& a=spans[j-1];
            v=a.value+((b.value-a.value)/(b.a-a.b))*(p-a.b);
        }
        iso.add(v,yt[t],mass,g15,g20);
        temp.add(sigm(zt[t]/T),yt[t],mass,g15,g20);
    }
    temp.finish(h,out);
    iso.finish(h,out+2);
    return 0;
}
