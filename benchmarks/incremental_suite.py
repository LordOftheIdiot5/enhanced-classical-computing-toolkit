"""CPU algorithmic acceptance experiments; bounded deterministic workloads."""
import argparse,json,time,statistics
import numpy as np
from scipy import sparse

def run(case):
    rng=np.random.default_rng(42)
    def timed(fn):
        fn()
        ts=[]
        for _ in range(3):
            t=time.perf_counter(); out=fn(); ts.append(time.perf_counter()-t)
        return out,statistics.median(ts)
    def graph(n):
        u=rng.integers(n,size=4*n); v=rng.integers(n,size=4*n); w=rng.normal(size=len(u))
        j=sparse.coo_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
        j.setdiag(0); j.eliminate_zeros(); return j
    def energy(j,s): return float(-.5*s@(j@s))
    def solve(j,s,order,incremental):
        s=s.copy(); h=j@s; c=j.tocsc()
        for i in order:
            if s[i]*h[i]<0:
                delta=-2*s[i]; s[i]=-s[i]
                if incremental:
                    a,b=c.indptr[i:i+2]; h[c.indices[a:b]]+=delta*c.data[a:b]
                else: h=j@s
        return s,h
    out={"case":case,"device":"cpu"}
    if case in ("solver","sparse","equal"):
        n=10000 if case=="sparse" else 512
        j=graph(n); s=rng.choice([-1.,1.],n); order=rng.integers(n,size=2000 if case=="sparse" else 1024)
        (a,h),t=timed(lambda:solve(j,s,order,True))
        (b,k),u=timed(lambda:solve(j,s,order,False))
        np.testing.assert_allclose(h,j@a,atol=1e-10)
        np.testing.assert_array_equal(a,b)
        out.update(nodes=n,initial_energy=energy(j,s),final_energy=energy(j,a),incremental_seconds=t,full_seconds=u,median_speedup=u/t)
        if case=="equal":
            rows=[]
            for mode in (False,True):
                state=s.copy(); count=0; start=time.perf_counter()
                while time.perf_counter()-start<.2:
                    state,_=solve(j,state,order[:32],mode); count+=32
                rows.append(dict(incremental=mode,attempts=count,seconds=time.perf_counter()-start,energy=energy(j,state)))
            out["equal_time"]=rows
    elif case=="fraction":
        n=2048; j=graph(n); s=rng.choice([-1.,1.],n); h=j@s; rows=[]
        for fraction in (.001,.01,.05,.1,.25,.5):
            idx=rng.choice(n,max(1,int(n*fraction)),replace=False); new=s.copy(); new[idx]*=-1
            a,t=timed(lambda:h+j[:,idx]@(-2*s[idx]))
            b,u=timed(lambda:j@new)
            np.testing.assert_allclose(a,b,atol=1e-10)
            rows.append(dict(fraction=fraction,incremental_seconds=t,full_seconds=u,speedup=u/t))
        out["fractions"]=rows
    elif case=="adaptive":
        rows=[]
        for n in (256,1024,4096):
            j=graph(n); s=rng.choice([-1.,1.],n); h=j@s
            for k in (1,16,n//2):
                idx=rng.choice(n,k,replace=False); new=s.copy(); new[idx]*=-1
                a,t=timed(lambda:h+j[:,idx]@(-2*s[idx])); b,u=timed(lambda:j@new)
                np.testing.assert_allclose(a,b,atol=1e-10)
                rows.append(dict(n=n,changed=k,incremental_seconds=t,full_seconds=u,preferred="incremental" if t<u else "full"))
        out["calibration"]=rows
    elif case=="color":
        n=1024; half=n//2
        a=sparse.random(half,half,density=.01,random_state=42, data_rvs=lambda k:rng.normal(size=k)).tocsr()
        j=sparse.bmat([[None,a],[a.T,None]],format="csr"); s=rng.choice([-1.,1.],n)
        def run_color(inc):
            x=s.copy(); h=j@x
            for _ in range(10):
                for idx in (np.arange(half),np.arange(half,n)):
                    old=x[idx].copy(); x[idx]=np.where(h[idx]>=0,1.,-1.)
                    h=h+j[:,idx]@(x[idx]-old) if inc else j@x
            return x,h
        (x,h),t=timed(lambda:run_color(True)); (y,k),u=timed(lambda:run_color(False))
        np.testing.assert_allclose(h,j@x,atol=1e-10); np.testing.assert_array_equal(x,y)
        out.update(initial_energy=energy(j,s),final_energy=energy(j,x),incremental_seconds=t,full_seconds=u,median_speedup=u/t)
    elif case=="database":
        n=1000000; keys=rng.integers(1000,size=n); values=rng.integers(100,size=n); idx=rng.choice(n,1000,replace=False); delta=rng.integers(-10,11,size=len(idx))
        base=np.bincount(keys,weights=values,minlength=1000); new=values.copy(); new[idx]+=delta
        a,t=timed(lambda:base+np.bincount(keys[idx],weights=delta,minlength=1000))
        b,u=timed(lambda:np.bincount(keys,weights=new,minlength=1000))
        np.testing.assert_array_equal(a,b)
        out.update(rows=n,updates=len(idx),incremental_seconds=t,full_seconds=u,median_speedup=u/t)
    elif case=="scale":
        rows=[]
        for n in (100000,1000000):
            j=graph(n); s=rng.choice([-1.,1.],n); h,t=timed(lambda:j@s)
            if not np.isfinite(h).all():raise AssertionError("nonfinite")
            idx=rng.choice(n,32,replace=False); new=s.copy(); new[idx]*=-1
            a,u=timed(lambda:h+j[:,idx]@(-2*s[idx])); np.testing.assert_allclose(a,j@new,atol=1e-10)
            rows.append(dict(nodes=n,nnz=j.nnz,csr_bytes=j.data.nbytes+j.indices.nbytes+j.indptr.nbytes,full_seconds=t,incremental_seconds=u))
        out["scaling"]=rows
    else: raise ValueError(case)
    out["correct"]=True; return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",required=True);p.add_argument("--device",default="cpu");a=p.parse_args()
    if a.device!="cpu":raise ValueError("CPU only")
    print(json.dumps(run(a.case)))
