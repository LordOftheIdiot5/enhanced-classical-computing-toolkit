"""Bounded paired SQLite workload benchmarks and sparse convergence checks."""
import argparse,json,time,sqlite3,tempfile,statistics,threading
from contextlib import closing
from pathlib import Path
import numpy as np
from scipy import sparse

def database(case):
    n=1000000 if case=="million" else 100000
    rng=np.random.default_rng(42)
    groups=24 if case=="energy" else 521 if case=="finance" else 1000
    data=[(i,int(g),int(v)) for i,(g,v) in enumerate(zip(rng.integers(groups,size=n),rng.integers(100,size=n)))]
    batches=[[(int(i),) for i in rng.choice(n,500,replace=False)] for _ in range(3)]
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        for mode in ("plain","indexed","materialized"):
            path=Path(d)/(mode+".db"); c=sqlite3.connect(path)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE data(id INTEGER PRIMARY KEY,g INTEGER,v INTEGER)")
            c.executemany("INSERT INTO data VALUES(?,?,?)",data)
            if mode=="indexed":c.execute("CREATE INDEX ix ON data(g,v)")
            if mode=="materialized":
                c.executescript("""CREATE TABLE agg(g INTEGER PRIMARY KEY,total INTEGER);
                INSERT INTO agg SELECT g,SUM(v) FROM data GROUP BY g;
                CREATE TRIGGER upd AFTER UPDATE OF v ON data BEGIN UPDATE agg SET total=total+new.v-old.v WHERE g=old.g; END;""")
            c.commit()
            query="SELECT g,total FROM agg ORDER BY g" if mode=="materialized" else "SELECT g,SUM(v) FROM data GROUP BY g ORDER BY g"
            writes=[]; reads=[]; concurrent=[]
            for batch in batches:
                if case=="concurrent":
                    errors=[]; samples=[]
                    def reader():
                        try:
                            with closing(sqlite3.connect(path)) as rc:
                                for _ in range(3):
                                    t=time.perf_counter();list(rc.execute(query));samples.append(time.perf_counter()-t)
                        except Exception as e:errors.append(str(e))
                    th=threading.Thread(target=reader);th.start()
                t=time.perf_counter();c.executemany("UPDATE data SET v=v+1 WHERE id=?",batch);c.commit();writes.append(time.perf_counter()-t)
                if case=="concurrent":
                    th.join()
                    if errors:raise RuntimeError(errors)
                    concurrent.extend(samples)
                t=time.perf_counter();actual=list(c.execute(query));reads.append(time.perf_counter()-t)
                assert actual==list(c.execute("SELECT g,SUM(v) FROM data GROUP BY g ORDER BY g"))
            c.close()
            rows.append(dict(mode=mode,write_seconds=statistics.median(writes),read_seconds=statistics.median(reads),concurrent_read_seconds=concurrent,bytes=path.stat().st_size))
    base=rows[0]; mat=rows[-1]; saving=base["read_seconds"]-mat["read_seconds"]
    return dict(rows=n,groups=groups,updates_per_batch=500,methods=rows,break_even_reads=max(0,mat["write_seconds"]-base["write_seconds"])/saving if saving>0 else None,correct=True,scope="synthetic integer grouped sums; update-only workload; WAL; three batches")

def optimization(case):
    rows=[]
    for seed in range(5 if case=="repeat" else 3):
        rng=np.random.default_rng(seed); n=10000; u=rng.integers(n,size=3*n);v=rng.integers(n,size=3*n);w=rng.normal(size=len(u))
        j=sparse.coo_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr();j.setdiag(0);j.eliminate_zeros();c=j.tocsc()
        s=rng.choice([-1.,1.],n); orders=[rng.permutation(n) for _ in range(5)]
        states={}; metrics={}
        for mode in ("local","incremental","adaptive"):
            t=time.perf_counter(); x=s.copy(); chosen=mode
            if mode=="adaptive":
                # Calibrate on a separate copy; include calibration cost.
                sample=orders[0][:128]; scores={}
                for method in ("local","incremental"):
                    z=s.copy(); start=time.perf_counter();h=j@z if method=="incremental" else None
                    for i in sample:
                        a,b=j.indptr[i:i+2];f=h[i] if h is not None else j.data[a:b]@z[j.indices[a:b]]
                        if z[i]*f<0:
                            delta=-2*z[i];z[i]=-z[i]
                            if h is not None:
                                a,b=c.indptr[i:i+2];h[c.indices[a:b]]+=delta*c.data[a:b]
                    scores[method]=time.perf_counter()-start
                chosen=min(scores,key=scores.get)
            h=j@x if chosen=="incremental" else None; attempts=0
            for order in orders:
                flips=0
                for i in order:
                    a,b=j.indptr[i:i+2];f=h[i] if h is not None else j.data[a:b]@x[j.indices[a:b]]
                    if x[i]*f<0:
                        delta=-2*x[i];x[i]=-x[i];flips+=1
                        if h is not None:
                            a,b=c.indptr[i:i+2];h[c.indices[a:b]]+=delta*c.data[a:b]
                attempts+=len(order)
                if flips==0:break
            elapsed=time.perf_counter()-t; field=j@x
            if h is not None:np.testing.assert_allclose(h,field,atol=1e-10)
            states[mode]=x;metrics[mode]=dict(seconds=elapsed,chosen=chosen,attempts=attempts,energy=float(-.5*x@field),unstable=int(np.sum(x*field< -1e-10)))
        for x in states.values():np.testing.assert_array_equal(x,states["local"])
        rows.append(dict(seed=seed,methods=metrics))
    return dict(trials=rows,correct=True,scope="five sweep cap; calibration included; graph construction excluded; not guaranteed convergence")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",required=True);p.add_argument("--device",default="cpu");a=p.parse_args()
    if a.device!="cpu":raise ValueError("CPU only")
    print(json.dumps(optimization(a.case) if a.case in ("adaptive","convergence","repeat") else database(a.case)))
