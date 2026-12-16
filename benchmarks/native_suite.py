"""Native C++ and equal-time compiled solver comparisons."""
import argparse,json,time,subprocess,tempfile,shutil,statistics
from pathlib import Path
import numpy as np
from scipy import sparse
import numba
from benchmarks.competitor_suite import local,inc
CPP=r"""
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
int main(){
 int n,m,k; if(!(std::cin>>n>>m>>k))return 1;
 std::vector<int> p(n+1),ix(m),order(k);
 std::vector<double>w(m),s(n);
 for(auto &v:p)std::cin>>v;for(auto &v:ix)std::cin>>v;
 for(auto &v:w)std::cin>>v;for(auto &v:s)std::cin>>v;for(auto &v:order)std::cin>>v;
 for(int mode=0;mode<2;mode++){
 auto x=s;std::vector<double>h(n);
 auto t=std::chrono::steady_clock::now();
 if(mode)for(int i=0;i<n;i++)for(int a=p[i];a<p[i+1];a++)h[i]+=w[a]*x[ix[a]];
 for(int i:order){double f=mode?h[i]:0.;if(!mode)for(int a=p[i];a<p[i+1];a++)f+=w[a]*x[ix[a]];
 if(x[i]*f<0){double d=-2*x[i];x[i]=-x[i];if(mode)for(int a=p[i];a<p[i+1];a++)h[ix[a]]+=d*w[a];}}
 std::cout<<std::setprecision(17)<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<"\n";
 for(auto v:x)std::cout<<v<<" ";std::cout<<"\n";
 }
}
"""
def run(case):
    nl=numba.njit(local);ni=numba.njit(inc);rows=[]
    with tempfile.TemporaryDirectory() as d:
        exe=Path(d)/"solver.exe"
        if case=="cpp":
            compiler=shutil.which("g++")
            if not compiler:raise RuntimeError("g++ unavailable")
            src=Path(d)/"solver.cpp";src.write_text(CPP)
            subprocess.run([compiler,"-O3","-std=c++17",str(src),"-o",str(exe)],check=True,capture_output=True,timeout=60)
        for seed in range(3):
            rng=np.random.default_rng(seed);n=10000;u=rng.integers(n,size=3*n);v=rng.integers(n,size=3*n);w=rng.normal(size=len(u))
            j=sparse.coo_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr();j.setdiag(0);j.eliminate_zeros()
            s=rng.choice([-1.,1.],n);order=np.concatenate([rng.permutation(n) for _ in range(5)])
            args=(j.indptr,j.indices,j.data,s,order);h=j@s;nl(*args);ni(*args,h)
            if case=="cpp":
                payload=" ".join(map(str,[n,j.nnz,len(order)]))+"\n"+"\n".join(" ".join(map(str,a)) for a in args)
                times={"cpp_local":[],"cpp_incremental":[],"numba_incremental":[]}
                ref=nl(*args)
                for _ in range(3):
                    lines=subprocess.check_output([str(exe)],input=payload,text=True,timeout=30).splitlines()
                    for i,key in enumerate(("cpp_local","cpp_incremental")):
                        times[key].append(float(lines[i*2]));np.testing.assert_array_equal(np.fromstring(lines[i*2+1],sep=" "),ref)
                    t=time.perf_counter();x=ni(*args,j@s);times["numba_incremental"].append(time.perf_counter()-t);np.testing.assert_array_equal(x,ref)
                rows.append(dict(seed=seed,seconds={k:statistics.median(v) for k,v in times.items()}))
            elif case=="equal":
                metrics={}
                for name,fn in [("local",lambda x,o:nl(j.indptr,j.indices,j.data,x,o)),("incremental",lambda x,o:ni(j.indptr,j.indices,j.data,x,o,j@x))]:
                    x=s.copy();count=0;t=time.perf_counter()
                    while time.perf_counter()-t<.1:
                        x=fn(x,order[:10000]);count+=10000
                    metrics[name]=dict(attempts=count,seconds=time.perf_counter()-t,energy=float(-.5*x@(j@x)))
                rows.append(dict(seed=seed,methods=metrics))
            else:
                rows.append(dict(seed=seed,csr_bytes=j.data.nbytes+j.indices.nbytes+j.indptr.nbytes,spin_bytes=s.nbytes,incremental_field_bytes=h.nbytes,order_bytes=order.nbytes))
    return dict(trials=rows,correct=True,scope="native kernel timing excludes process IO and compilation; equal-time batches include field initialization; memory is array storage not peak RSS")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",required=True);p.add_argument("--device",default="cpu");a=p.parse_args()
    if a.device!="cpu":raise ValueError("CPU only")
    print(json.dumps(run(a.case)))
