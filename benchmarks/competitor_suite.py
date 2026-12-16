"""Independent SQLite summary maintenance and compiled solver baselines."""
import argparse,json,time,sqlite3,tempfile,statistics,subprocess,shutil
from pathlib import Path
import numpy as np
from scipy import sparse

def db(case):
    rng=np.random.default_rng(42); n=100000
    data=[(i,int(g),int(v)) for i,(g,v) in enumerate(zip(rng.integers(1000,size=n),rng.integers(100,size=n)))]
    batches=[[(int(i),) for i in rng.choice(n,500,replace=False)] for _ in range(5)]
    results=[]
    with tempfile.TemporaryDirectory() as d:
        for mode in ("indexed","trigger","explicit"):
            c=sqlite3.connect(Path(d)/(mode+".db"))
            try:
                c.execute("PRAGMA journal_mode=WAL")
                c.execute("CREATE TABLE data(id INTEGER PRIMARY KEY,g INTEGER,v INTEGER)")
                c.executemany("INSERT INTO data VALUES(?,?,?)",data)
                if mode=="indexed":c.execute("CREATE INDEX ix ON data(g,v)")
                else:
                    c.executescript("CREATE TABLE agg(g INTEGER PRIMARY KEY,total INTEGER); INSERT INTO agg SELECT g,SUM(v) FROM data GROUP BY g;")
                if mode=="trigger":c.executescript("CREATE TRIGGER upd AFTER UPDATE OF v ON data BEGIN UPDATE agg SET total=total+new.v-old.v WHERE g=old.g; END;")
                c.commit(); times=[]; reads=[]
                for batch in batches:
                    t=time.perf_counter()
                    if mode=="explicit":
                        c.execute("CREATE TEMP TABLE IF NOT EXISTS changed(id INTEGER PRIMARY KEY)")
                        c.execute("DELETE FROM changed");c.executemany("INSERT INTO changed VALUES(?)",batch)
                        c.execute("UPDATE agg SET total=total+(SELECT COUNT(*) FROM data JOIN changed USING(id) WHERE data.g=agg.g) WHERE g IN (SELECT g FROM data JOIN changed USING(id))")
                    c.executemany("UPDATE data SET v=v+1 WHERE id=?",batch);c.commit();times.append(time.perf_counter()-t)
                    query="SELECT g,SUM(v) FROM data GROUP BY g ORDER BY g" if mode=="indexed" else "SELECT g,total FROM agg ORDER BY g"
                    t=time.perf_counter();actual=list(c.execute(query));reads.append(time.perf_counter()-t)
                    assert actual==list(c.execute("SELECT g,SUM(v) FROM data GROUP BY g ORDER BY g"))
                results.append(dict(mode=mode,write_seconds=statistics.median(times),read_seconds=statistics.median(reads)))
            finally:c.close()
    return dict(methods=results,rows=n,correct=True,scope="update-only integer sums; explicit summary baseline; fixed order")

def local(ind,idx,w,s,order):
    x=s.copy()
    for i in order:
        h=0.
        for k in range(ind[i],ind[i+1]):h+=w[k]*x[idx[k]]
        if x[i]*h<0:x[i]=-x[i]
    return x

def inc(ind,idx,w,s,order,h):
    x=s.copy();h=h.copy()
    for i in order:
        if x[i]*h[i]<0:
            delta=-2*x[i];x[i]=-x[i]
            for k in range(ind[i],ind[i+1]):h[idx[k]]+=delta*w[k]
    return x

def solver(case):
    import numba
    nl=numba.njit(local); ni=numba.njit(inc)
    rows=[]
    for seed in range(3):
        rng=np.random.default_rng(seed);n=10000;u=rng.integers(n,size=3*n);v=rng.integers(n,size=3*n);w=rng.normal(size=len(u))
        j=sparse.coo_matrix((np.r_[w,w],(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr();j.setdiag(0);j.eliminate_zeros()
        s=rng.choice([-1.,1.],n);order=np.concatenate([rng.permutation(n) for _ in range(5)])
        args=(j.indptr,j.indices,j.data,s,order);h=j@s
        nl(*args);ni(*args,h)
        methods=[("python_incremental",lambda:inc(*args,j@s)),("numba_local",lambda:nl(*args)),("numba_incremental",lambda:ni(*args,j@s))]
        states={};times={}
        for name,fn in methods:
            ts=[]
            for _ in range(3):
                t=time.perf_counter();x=fn();ts.append(time.perf_counter()-t)
            states[name]=x;times[name]=statistics.median(ts)
        for x in states.values():np.testing.assert_array_equal(x,states["numba_local"])
        rows.append(dict(seed=seed,seconds=times,energy=float(-.5*states["numba_local"]@(j@states["numba_local"]))))
    return dict(trials=rows,correct=True,scope="Numba compilation excluded; initial field included; fixed 50000 attempts")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",required=True);p.add_argument("--device",default="cpu");a=p.parse_args()
    if a.device!="cpu":raise ValueError("CPU only")
    print(json.dumps(db(a.case) if a.case in ("indexed","summary","mixed") else solver(a.case)))
