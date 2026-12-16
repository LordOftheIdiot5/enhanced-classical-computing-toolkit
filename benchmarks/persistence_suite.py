"""Bounded persistence and optimized sparse solver comparisons."""
import argparse,json,time,sqlite3,tempfile,statistics
from pathlib import Path
import numpy as np
from scipy import sparse

def db(case):
    rng=np.random.default_rng(42); n=100000; k=500
    keys=rng.integers(1000,size=n); vals=rng.integers(100,size=n)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"test.db"
        c=sqlite3.connect(path)
        c.executescript("""CREATE TABLE data(id INTEGER PRIMARY KEY,g INTEGER,v INTEGER);
        CREATE TABLE agg(g INTEGER PRIMARY KEY,total INTEGER);
        CREATE TRIGGER ins AFTER INSERT ON data BEGIN INSERT INTO agg VALUES(new.g,new.v) ON CONFLICT(g) DO UPDATE SET total=total+new.v; END;
        CREATE TRIGGER upd AFTER UPDATE ON data BEGIN UPDATE agg SET total=total-old.v WHERE g=old.g; INSERT INTO agg VALUES(new.g,new.v) ON CONFLICT(g) DO UPDATE SET total=total+new.v; END;
        CREATE TRIGGER del AFTER DELETE ON data BEGIN UPDATE agg SET total=total-old.v WHERE g=old.g; END;""")
        c.executemany("INSERT INTO data VALUES(?,?,?)",((i,int(g),int(v)) for i,(g,v) in enumerate(zip(keys,vals)))); c.commit()
        def verify():
            a=dict(c.execute("SELECT g,total FROM agg")); b=dict(c.execute("SELECT g,SUM(v) FROM data GROUP BY g"))
            assert {g:v for g,v in a.items() if v}=={g:v for g,v in b.items() if v}
        reads=[]; full=[]; writes=[]
        for trial in range(5):
            ids=rng.choice(n,k,replace=False)
            t=time.perf_counter()
            c.executemany("UPDATE data SET v=v+1 WHERE id=?",((int(i),) for i in ids))
            if case=="mixed":
                c.executemany("DELETE FROM data WHERE id=?",((int(i),) for i in ids[:50]))
                c.executemany("INSERT INTO data VALUES(?,?,?)",((n+trial*50+i,i%1000,7) for i in range(50)))
            c.commit(); writes.append(time.perf_counter()-t)
            t=time.perf_counter(); list(c.execute("SELECT g,total FROM agg")); reads.append(time.perf_counter()-t)
            t=time.perf_counter(); list(c.execute("SELECT g,SUM(v) FROM data GROUP BY g")); full.append(time.perf_counter()-t)
            verify()
        if case=="recovery":
            c.execute("UPDATE data SET v=v+100 WHERE id=1"); c.rollback(); c.close(); c=sqlite3.connect(path); verify()
        c.close()
        return dict(rows=n,updates=k,write_commit_seconds=statistics.median(writes),materialized_read_seconds=statistics.median(reads),full_read_seconds=statistics.median(full),median_speedup=statistics.median(full)/statistics.median(reads),scope="SQLite trigger-maintained aggregates; no non-trigger write baseline",correct=True)

def solver(case):
    from benchmarks.incremental_suite import run as old
    sizes={"large":[100000],"million":[1000000],"baseline":[10000],"adaptive":[512,10000,100000],"repeat":[10000]}
    rows=[]
    for n in sizes[case]:
        for seed in range(5 if case=="repeat" else 2):
            rng=np.random.default_rng(seed); u=rng.integers(n,size=2*n); v=rng.integers(n,size=2*n); w=rng.normal(size=len(u))
            j=sparse.coo_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr();j.setdiag(0);j.eliminate_zeros();c=j.tocsc()
            s=rng.choice([-1.,1.],n); order=rng.integers(n,size=256)
            def run(mode):
                x=s.copy();h=j@x; flips=0
                for i in order:
                    if x[i]*h[i]<0:
                        delta=-2*x[i];x[i]=-x[i];flips+=1
                        if mode=="incremental":
                            a,b=c.indptr[i:i+2];h[c.indices[a:b]]+=delta*c.data[a:b]
                        elif mode=="full":h=j@x
                        else:
                            # Optimized single-site baseline: recompute only queried field.
                            raise ValueError(mode)
                return x,h,flips
            def local():
                x=s.copy();flips=0
                for i in order:
                    a,b=j.indptr[i:i+2];h=j.data[a:b]@x[j.indices[a:b]]
                    if x[i]*h<0:x[i]=-x[i];flips+=1
                return x,j@x,flips
            times={}; states={}
            for name,fn in [("incremental",lambda:run("incremental")),("local",local)]+([("full",lambda:run("full"))] if n<=100000 else []):
                t=time.perf_counter(); x,h,f=fn();times[name]=time.perf_counter()-t;states[name]=x
                np.testing.assert_allclose(h,j@x,atol=1e-10)
            for x in states.values():np.testing.assert_array_equal(x,states["local"])
            rows.append(dict(nodes=n,seed=seed,attempts=len(order),seconds=times,energy=float(-.5*states["local"]@(j@states["local"])),preferred=min(times,key=times.get)))
    return dict(trials=rows,correct=True,scope="256 attempted single-site updates; not full convergence; graph construction excluded")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",required=True);p.add_argument("--device",default="cpu");a=p.parse_args()
    if a.device!="cpu":raise ValueError("CPU only")
    print(json.dumps(db(a.case) if a.case in ("persistent","sqlite","mixed","recovery") else solver(a.case)))
