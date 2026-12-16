"""Bounded exploratory benchmarks. No installs or external data."""
import argparse,json,time,statistics
import torch

def run(case,device):
    g=torch.Generator().manual_seed(42)
    dev=torch.device("cpu")
    if device=="directml":
        import torch_directml as d
        idx=next(i for i in range(d.device_count()) if "6650 XT" in d.device_name(i))
        dev=d.device(idx)
    elif device!="cpu": raise ValueError("Unsupported backend")
    def measure(fn):
        fn()
        times=[]
        for _ in range(5):
            t=time.perf_counter(); out=fn(); times.append(time.perf_counter()-t)
        return out,statistics.median(times),times
    result={"case":case,"device":device}
    if case=="scaling":
        rows=[]
        for n in (256,512,1024,2048):
            a=torch.randn(n,n,generator=g); b=torch.randn(n,n,generator=g)
            x,y=a.to(dev),b.to(dev)
            out,t,ts=measure(lambda:(x@y).cpu())
            torch.testing.assert_close(out,a@b,rtol=1e-3,atol=2e-3)
            rows.append(dict(n=n,median_seconds=t,trials=ts))
        result["scaling"]=rows
    elif case=="resident":
        a=torch.randn(512,512,generator=g); b=torch.randn(512,512,generator=g)/512**.5
        x,y=a.to(dev),b.to(dev)
        def resident():
            z=x
            for _ in range(8): z=z@y
            return z.cpu()
        def transfer():
            z=a
            for _ in range(8): z=(z.to(dev)@b.to(dev)).cpu()
            return z
        out,t,ts=measure(resident); ref,u,us=measure(transfer)
        torch.testing.assert_close(out,ref,rtol=1e-3,atol=2e-3)
        result.update(resident_seconds=t,transfer_seconds=u,median_speedup=u/t)
    elif case in ("sparse","hybrid"):
        n=4096; k=8
        idx=torch.randint(n,(n,k),generator=g); w=torch.randn(n,k,generator=g); s=torch.randn(n,generator=g)
        i,v,x=idx.to(dev),w.to(dev),s.to(dev)
        ref=(w*s[idx]).sum(1)
        if case=="sparse":
            out,t,ts=measure(lambda:(v*x[i]).sum(1).cpu())
        else:
            def hybrid():
                half=n//2
                a=(v[:half]*x[i[:half]]).sum(1)
                b=(w[half:]*s[idx[half:]]).sum(1)
                return torch.cat([a.cpu(),b])
            out,t,ts=measure(hybrid)
        torch.testing.assert_close(out,ref,rtol=1e-4,atol=1e-4)
        result.update(nodes=n,neighbors=k,median_seconds=t,trials=ts,scope="indexed local-field kernel, not complete solver")
    elif case=="database":
        n=1000000
        a=torch.rand(n,generator=g); b=torch.rand(n,generator=g)
        x,y=a.to(dev),b.to(dev)
        out,t,ts=measure(lambda:((x>.5).float()*y).sum().cpu())
        torch.testing.assert_close(out,((a>.5).float()*b).sum(),rtol=1e-4,atol=.01)
        result.update(rows=n,median_seconds=t,trials=ts,scope="resident numeric filter and sum, not database engine")
    elif case=="incremental":
        n=1024
        j=torch.randn(n,n,generator=g); j=(j+j.T)/2; j.fill_diagonal_(0)
        s=torch.sign(torch.randn(n,generator=g)); idx=torch.randperm(n,generator=g)[:16]
        x,jj=s.to(dev),j.to(dev); ii=idx.to(dev)
        h=jj@x; new=s.clone(); new[idx]*=-1
        delta=(-2*s[idx]).to(dev); cols=j[:,idx].contiguous().to(dev)
        out,t,ts=measure(lambda:(h+cols@delta).cpu())
        ref,u,us=measure(lambda:(jj@new.to(dev)).cpu())
        torch.testing.assert_close(out,ref,rtol=1e-3,atol=2e-4)
        result.update(nodes=n,changed=16,incremental_seconds=t,full_seconds=u,median_speedup=u/t,scope="precomputed columns and field; excludes preparation")
    elif case=="color":
        n=128
        j=torch.randn(n,n,generator=g); j=(j+j.T)/2; j.fill_diagonal_(0)
        j[:64,:64]=0; j[64:,64:]=0
        x=torch.sign(torch.randn(n,generator=g)).to(dev); jj=j.to(dev)
        def sweep():
            a=x
            for _ in range(20):
                h=jj@a
                a=torch.cat([torch.where(h[:64]>=0,1.,-1.),a[64:]])
                h=jj@a
                a=torch.cat([a[:64],torch.where(h[64:]>=0,1.,-1.)])
            return a.cpu()
        out,t,ts=measure(sweep)
        initial=float(-.5*x.cpu()@(j@x.cpu())); final=float(-.5*out@(j@out))
        if final>initial+1e-3: raise AssertionError("Energy increased")
        result.update(initial_energy=initial,final_energy=final,median_seconds=t,trials=ts,scope="bipartite greedy colored updates; no optimality claim")
    else: raise ValueError(case)
    result["correct"]=True
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--case",required=True); p.add_argument("--device",default="cpu"); a=p.parse_args()
    print(json.dumps(run(a.case,a.device)))
