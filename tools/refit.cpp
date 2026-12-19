// Weighted binomial calibration on fixed logits, with test probabilities scored on the fly.
// Compile from refit_scores.py with contraction disabled. No external numerical library.
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <limits>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using U8=uint8_t;
struct Block {double left,right; long long size,pos;};
struct Scores {
    double errors[15]={},loss=0;
    inline void add(double p,double y,int wt,int k,double ll) {
        errors[k]+=wt*(p-y);
        loss+=wt*ll;
    }
    double ece(int n){double e=0;for(double v:errors)e+=std::abs(v);return e/n;}
};
inline int id(double p,const double *edges) {
    int k=std::min(14,int(p*15));
    if(k>0 && p<edges[k]) --k;
    if(k<14 && p>=edges[k+1]) ++k;
    return k;
}
inline double clip(double p){return std::min(1.-1e-15,std::max(1e-15,p));}
inline double sigm(double v){return 1./(1.+std::exp(-v));}
struct Iso {
    double edge, value, loss0,loss1;
    int bin;
};
API int refit(int draws,int n,int h,const U8 *wc,const U8 *wt,
    const int *ci,const int *ti,const double *pc,const double *pt,
    const double *zc,const double *zt,const U8 *yc,const U8 *yt,const double *edges,
    double start,double *dest) {
    std::vector<Block> stack(n);
    std::vector<Iso> level(n);
    std::vector<double> zs(n);
    std::vector<int> ww(n);
    for(int b=0;b<draws;b++){
        auto cw=wc+(long long)b*n;
        auto tw=wt+(long long)b*h;
        int nblk=0,nz=0;
        double zy=0.;
        // Sum multiplicities for equal calibration scores before PAV.
        for(int i=0;i<n;){
            if(!cw[ci[i]]){++i;continue;}
            double x=pc[i];
            long long pos=0,num=0;
            do {
                int w=cw[ci[i]];
                if(w) {
                    pos+=w*yc[i];num+=w;
                    zy+=w*yc[i]*zc[i];
                    ww[nz]=w;zs[nz++]=zc[i];
                }
                ++i;
            }while(i<n && pc[i]-x<1.e-15);
            Block curr{x,x,num,pos};
            while(nblk>0){
                const Block &prev=stack[nblk-1];
                if(prev.pos*curr.size<curr.pos*prev.size)break;
                curr.size+=prev.size;curr.pos+=prev.pos;curr.left=prev.left;--nblk;
            }
            stack[nblk++]=curr;
        }
        if(!nblk)return 1;
        for(int k=0;k<nblk;k++){
            double v=double(stack[k].pos)/stack[k].size;
            level[k]={stack[k].right,v,-std::log1p(-clip(v)),-std::log(clip(v)),id(v,edges)};
        }
        // Log loss is convex in inverse temperature. Newton steps are bracketed.
        double lo=std::exp(-3.),hi=std::exp(3.),q=start;
        for(int it=0;it<60;it++){
            double grad=0.,hess=0.;
            for(int i=0;i<nz;i++){
                double x=zs[i],p=sigm(q*x),a=ww[i]*x*p;
                grad+=a;hess+=a*x*(1.-p);
            }
            grad-=zy;
            if(std::abs(grad)<1e-8)break;
            if(grad>0)hi=q;else lo=q;
            if(hi-lo<1e-12)break;
            double next=q-grad/hess;
            if(!(next>lo && next<hi))next=(hi+lo)/2;
            if(std::abs(next-q)<2e-13)break;
            q=next;
        }
        if(!std::isfinite(q))return 2;
        Scores temp,iso;
        int j=0;
        for(int t=0;t<h;t++){
            int w=tw[ti[t]];
            if(!w)continue;
            int y=yt[t];
            double p=sigm(zt[t]*q);
            temp.add(p,y,w,id(p,edges),-std::log(y?clip(p):1.-clip(p)));
            double x=pt[t];
            while(j+1<nblk && x>level[j].edge)++j;
            if(j==0 || x>=stack[j].left){
                const auto &a=level[j];
                iso.add(a.value,y,w,a.bin,y?a.loss1:a.loss0);
            }else{
                const auto &prev=level[j-1];
                double v=prev.value+(x-prev.edge)*((level[j].value-prev.value)/(stack[j].left-prev.edge));
                iso.add(v,y,w,id(v,edges),-std::log(y?clip(v):1.-clip(v)));
            }
        }
        double *a=dest+b*5;
        a[0]=temp.loss/h; a[1]=temp.ece(h); a[2]=iso.loss/h; a[3]=iso.ece(h);a[4]=1./q;
    }
    return 0;
}
