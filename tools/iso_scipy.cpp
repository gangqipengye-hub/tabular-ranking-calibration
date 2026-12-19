// Pair with scipy.optimize.isotonic_regression for the same floating point
// treatment of ties at a bin boundary as the sklearn reference estimator.
#include "refit.cpp"
API int group_unique(int n,const U8* w,const int* ci,const double* p,const U8* y,
                     double* X,double* a,double* b) {
    int j=0;
    for(int i=0;i<n;){
        if(!w[ci[i]]){++i;continue;}
        double x=p[i];
        int sz=0,pos=0;
        do {
            int wi=w[ci[i]];
            sz+=wi;pos+=wi*y[i];++i;
        }while(i<n && p[i]-x<1.e-15);
        X[j]=x;a[j]=double(pos)/sz;b[j]=sz;++j;
    }
    return j;
}
API int eval_iso(int n,int h,const double* x,const double* y,
        const U8* w,const int* ti,const double* pt,const U8* yt,const double* edges,double* out) {
    std::vector<Iso> lv;
    std::vector<double> left;
    lv.reserve(400);left.reserve(400);
    int nedge=0;
    for(int i=0;i<n;){
        int first=i;
        double v=y[i];
        while(i<n && y[i]==v)++i;
        left.push_back(x[first]);
        lv.push_back({x[i-1],v,-std::log1p(-clip(v)),-std::log(clip(v)),id(v,edges)});
        if(v>0.01 && v<0.99 && std::abs(v*15-std::round(v*15))<1e-12)nedge++;
    }
    Scores sc;int j=0;int count=int(lv.size());
    for(int t=0;t<h;t++){
        int wt=w[ti[t]];if(!wt)continue;
        double z=pt[t];
        int yi=yt[t];
        while(j+1<count && z>lv[j].edge)++j;
        if(j==0 || z>=left[j]){
            const auto& a=lv[j];
            sc.add(a.value,yi,wt,a.bin,yi?a.loss1:a.loss0);
        }else{
            const auto& prev=lv[j-1];
            double v=prev.value+((lv[j].value-prev.value)/(left[j]-prev.edge))*(z-prev.edge);
            sc.add(v,yi,wt,id(v,edges),-std::log(yi?clip(v):1.-clip(v)));
        }
    }
    out[0]=sc.loss/h;out[1]=sc.ece(h);out[2]=nedge;
    return 0;
}
