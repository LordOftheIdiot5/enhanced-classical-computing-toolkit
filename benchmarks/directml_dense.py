"""Bounded dense CPU/DirectML comparison; explicit dedicated adapter."""
import argparse, json, time, statistics
import torch

def run(n, repeats, device):
    g=torch.Generator().manual_seed(42)
    a=torch.randn(n,n,generator=g)
    b=torch.randn(n,n,generator=g)
    expected=a@b
    if device=="directml":
        import torch_directml as d
        names=[d.device_name(i).strip("\x00") for i in range(d.device_count())]
        idx=next((i for i,name in enumerate(names) if "6650 XT" in name),None)
        if idx is None: raise RuntimeError("Dedicated RX 6650 XT not found")
        dev=d.device(idx)
        adapter=names[idx]
    elif device=="cpu":
        dev=torch.device("cpu")
        adapter="CPU"
    else: raise ValueError("Unsupported device")
    x,y=a.to(dev),b.to(dev)
    (x@y).cpu()
    times=[]
    for _ in range(repeats):
        t=time.perf_counter()
        actual=(x@y).cpu()
        times.append(time.perf_counter()-t)
    torch.testing.assert_close(actual,expected,rtol=1e-3,atol=1e-3)
    return dict(device=device,adapter=adapter,nodes=n,seconds=times,median_seconds=statistics.median(times),correct=True,timing="resident inputs; output transfer included")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    p.add_argument("--nodes",type=int,default=512)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if not 1<=a.nodes<=2048 or not 1<=a.repeats<=20: raise ValueError("Bound exceeded")
    print(json.dumps(run(a.nodes,a.repeats,a.device)))
