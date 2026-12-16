"""External competitor experiments; local disposable data only."""
import argparse, json, time, statistics, tempfile, sqlite3, subprocess, secrets
from pathlib import Path
import numpy as np

def database(case, n):
    rng = np.random.default_rng(42)
    data = [(i,int(g),int(v)) for i,(g,v) in enumerate(zip(rng.integers(1000,size=n),rng.integers(100,size=n)))]
    batches = [rng.choice(n,min(500,n),replace=False).tolist() for _ in range(5)]
    expected = np.array([v for _,_,v in data])
    groups = np.array([g for _,g,_ in data])
    name = None
    with tempfile.TemporaryDirectory() as d:
        try:
            if case == "duckdb":
                import duckdb
                c = duckdb.connect(str(Path(d)/"test.duckdb"))
                marker = "?"
            else:
                import psycopg
                name = "ect-bench-"+secrets.token_hex(6)
                password = secrets.token_hex(20)
                image = "timescale/timescaledb:latest-pg17" if case=="timescale" else "postgres:17.5-bookworm"
                subprocess.run(["docker","run","--pull=never","-d","--name",name,"--cpus","2","--memory","1g","-e","POSTGRES_PASSWORD="+password,"-p","127.0.0.1::5432",image],check=True,capture_output=True,timeout=60)
                port = int(subprocess.check_output(["docker","port",name,"5432/tcp"],text=True).strip().rsplit(":",1)[1])
                for _ in range(60):
                    try:
                        c=psycopg.connect(host="127.0.0.1",port=port,user="postgres",password=password,dbname="postgres",connect_timeout=2)
                        break
                    except psycopg.OperationalError: time.sleep(1)
                else: raise RuntimeError("Database startup timeout")
                marker="%s"
            with c:
                cur=c.cursor()
                if case=="timescale":
                    cur.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")
                    cur.execute("CREATE TABLE data(id BIGINT, g INTEGER,v INTEGER, ts TIMESTAMPTZ NOT NULL, PRIMARY KEY(id,ts))")
                    cur.execute("SELECT create_hypertable('data','ts')")
                    cur.execute("INSERT INTO data SELECT i,0,0, TIMESTAMPTZ '2020-01-01' + i * INTERVAL '1 second' FROM generate_series(0,-1) i")
                    cur.executemany("INSERT INTO data VALUES (%s,%s,%s,TIMESTAMPTZ '2020-01-01' + %s * INTERVAL '1 second')",[(i,g,v,i) for i,g,v in data])
                else:
                    cur.execute("CREATE TABLE data(id BIGINT PRIMARY KEY,g INTEGER,v INTEGER)")
                    if case=="duckdb":
                        ids=np.arange(n,dtype=np.int64)
                        cur.execute("INSERT INTO data SELECT unnest(?),unnest(?),unnest(?)",[ids.tolist(),groups.tolist(),expected.tolist()])
                    else:
                        cur.executemany("INSERT INTO data VALUES ("+",".join([marker]*3)+")",data)
                c.commit()
                if case=="timescale":
                    cur.execute("CREATE MATERIALIZED VIEW hourly WITH (timescaledb.continuous) AS SELECT time_bucket(INTERVAL '1 hour',ts) AS bucket,g,SUM(v) AS total FROM data GROUP BY 1,2 WITH NO DATA")
                    c.commit()
                    c.autocommit=True
                    cur.execute("CALL refresh_continuous_aggregate('hourly',NULL,NULL)")
                    c.autocommit=False
                reads=[]; writes=[]; refreshes=[]; cached_reads=[]
                for ids in batches:
                    t=time.perf_counter()
                    cur.execute("UPDATE data SET v=v+1 WHERE id IN ("+",".join([marker]*len(ids))+")",tuple(map(int,ids)))
                    c.commit(); writes.append(time.perf_counter()-t)
                    expected[ids]+=1
                    t=time.perf_counter()
                    cur.execute("SELECT g,SUM(v) FROM data GROUP BY g ORDER BY g")
                    actual=cur.fetchall(); reads.append(time.perf_counter()-t)
                    truth=sorted((int(g),int(expected[groups==g].sum())) for g in np.unique(groups))
                    assert actual==truth
                    if case=="timescale":
                        c.commit()
                        c.autocommit=True
                        t=time.perf_counter()
                        cur.execute("CALL refresh_continuous_aggregate('hourly',NULL,NULL)")
                        refreshes.append(time.perf_counter()-t)
                        t=time.perf_counter()
                        cur.execute("SELECT g,SUM(total) FROM hourly GROUP BY g ORDER BY g")
                        cached=cur.fetchall(); cached_reads.append(time.perf_counter()-t)
                        assert cached==truth
                        c.autocommit=False
                return dict(case=case,rows=n,correct=True,read_seconds=statistics.median(reads),write_seconds=statistics.median(writes),refresh_seconds=statistics.median(refreshes) if refreshes else None,cached_read_seconds=statistics.median(cached_reads) if cached_reads else None,scope="Set-based committed updates; full grouped sums; explicit continuous aggregate refresh where applicable; setup excluded")
        finally:
            if name:
                subprocess.run(["docker","rm","-f",name],capture_output=True,timeout=60)

def solver(n):
    import torch, neal
    from ect.sparse_solver import GPUSparseAnnealer
    trials=[]
    for seed in range(3):
        rng=np.random.default_rng(seed)
        edges={}
        for a,b,w in zip(rng.integers(n,size=3*n),rng.integers(n,size=3*n),rng.normal(size=3*n)):
            if a!=b:
                key=tuple(sorted((int(a),int(b))))
                edges[key]=edges.get(key,0.)+float(w)
        r=[];c=[];v=[]
        for (a,b),w in edges.items():
            r.extend([a,b]);c.extend([b,a]);v.extend([w,w])
        torch.manual_seed(seed)
        t=time.perf_counter()
        out=GPUSparseAnnealer("cpu").solve(r,c,v,n,n_sweeps=100)
        ect_time=time.perf_counter()-t
        t=time.perf_counter()
        sample=neal.SimulatedAnnealingSampler().sample_ising({i:0. for i in range(n)},{k:-w for k,w in edges.items()},num_reads=1,num_sweeps=100,seed=seed+1).first
        neal_time=time.perf_counter()-t
        a=out["spins"]; b=sample.sample
        ea=-sum(w*float(a[i])*float(a[j]) for (i,j),w in edges.items())
        eb=-sum(w*b[i]*b[j] for (i,j),w in edges.items())
        assert np.isclose(ea,out["energy"],rtol=1e-5,atol=1e-4)
        assert np.isclose(eb,sample.energy)
        budget=.25
        equal={}
        for method in ("ect","neal"):
            best=float("inf"); count=0
            start=time.perf_counter()
            while time.perf_counter()-start<budget:
                if method=="ect":
                    torch.manual_seed(seed*10000+count)
                    x=GPUSparseAnnealer("cpu").solve(r,c,v,n,n_sweeps=100)["spins"]
                    e=-sum(w*float(x[i])*float(x[j]) for (i,j),w in edges.items())
                else:
                    x=neal.SimulatedAnnealingSampler().sample_ising({i:0. for i in range(n)},{k:-w for k,w in edges.items()},num_reads=1,num_sweeps=100,seed=seed*10000+count+1).first
                    e=-sum(w*x.sample[i]*x.sample[j] for (i,j),w in edges.items())
                    assert np.isclose(e,x.energy)
                best=min(best,e); count+=1
            equal[method]=dict(seconds=time.perf_counter()-start,restarts=count,best_energy=best)
        trials.append(dict(seed=seed,ect_seconds=ect_time,neal_seconds=neal_time,ect_energy=ea,neal_energy=eb,equal_budget=equal))
    return dict(case="neal",nodes=n,correct=True,trials=trials,scope="Equal nominal sweeps plus approximate 250ms restart budget; actual elapsed includes final restart overshoot; different update rules")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--case",choices=["duckdb","postgres","timescale","neal"],required=True)
    p.add_argument("--device",choices=["cpu"],default="cpu")
    p.add_argument("--size",type=int)
    a=p.parse_args()
    print(json.dumps(solver(a.size or 512) if a.case=="neal" else database(a.case,a.size or 100000)))
