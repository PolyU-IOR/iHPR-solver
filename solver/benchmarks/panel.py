"""Summarize paired JSONL records after independent checks. No solve is run."""
import json, math, sys
from pathlib import Path
sizes={'Hans49':49,'ASU42':42,'QP253':253,'CBLIB72':72}
def sgm(t):
    return math.expm1(math.fsum(math.log1p(v/10.) for v in t)/len(t))*10
def summarize(panels,rows):
    assert set(panels)==set(sizes)
    pairs={}
    for r in rows:
        k=(r['panel'],r['id'],r['arm'])
        assert k not in pairs and k[1] in panels[k[0]] and k[2] in ('B','C')
        pairs[k]=r
    for panel,n in sizes.items():
        ids=panels[panel]
        assert len(set(ids))==len(ids)==n
        costs=[[],[]]
        for case in ids:
            b,c=[pairs[panel,case,a] for a in ('B','C')]
            assert b['uuid'] and b['uuid']==c['uuid'] and b['input_sha'] and b['input_sha']==c['input_sha']
            for row,t in zip((b,c),costs):
                assert row['clean'] is True and type(row['verified']) is bool
                v=row['solve_time'] if row['verified'] else 1000.
                assert type(v) in (float,int) and math.isfinite(v) and 0<=v<=1000
                t.append(v)
        x,y=map(sgm,costs)
        yield dict(panel=panel,n=n,baseline=x,candidate=y,delta_seconds=y-x,at_most_one=y<=1.)
if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text())
    rows=[json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
    print(json.dumps(list(summarize(data,rows)),indent=2))
