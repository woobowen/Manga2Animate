"""Run from experimenter_b with python -m probes.release_check. Read-only unless --write."""
import csv
import hashlib
import itertools
import json
import random
import statistics as st
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from probes.r07_select import Study, SC, LV, SPLITS, code
from probes.r07_scaling import one

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/'records/R07/benchmark.json'

def check(story):
    s = Study(story)
    data = json.loads((s.P.dir/'select.json').read_text(encoding='utf8'))
    rows = {}
    for sp, (sel, ref) in SPLITS.items():
        result = s.evaluate(sp)
        saved = data['methods'][sp]
        # Runtime simulation can differ in the last decimal across platforms.
        for x, y in zip(result['rows'],saved['rows'],strict=True):
            for k in ['method','path','qualified_J3','calls','tokens','S_heldout_J3','S_heldout_J2']:
                assert x[k]==y[k],(story,sp,k,x,y)
        by = {r['method']:r for r in result['rows']}
        vd = s.P.verdicts(s.u3,sel)
        def ok(u):
            v=vd[u]
            return not (v.pending or v.fact_fail or v.value is None or v.value<0.5)
        paths=list(itertools.product(*s.P.positions))
        good=[p for p in paths if not s.pre.intersection(p) and all(ok(u) for u in LV.path_units(p))]
        best=max(good,key=lambda p: sum(s.V[u] for u in p))
        m=by['VRLV (main)']
        full=by['VRLV-full (same objective)']
        assert code(best)==m['path']==full['path']
        greedy=by['greedy (J3+J1)']
        gp=greedy['path']
        used=s.cands+[SC.edge_key(col[int(gp[i])-1],b) for i,col in enumerate(s.P.positions[:-1]) for b in s.P.positions[i+1] if ok(b)]
        assert greedy['calls']==sum(vd[u].calls for u in used)
        if story!='lovehina' and sp=='A':
            live=json.loads((s.P.dir/'lazy_live.json').read_text(encoding='utf8'))
            assert list(best)==live['path'] and live['calls']==m['calls'] and live['order']==result['vrlv_order']
        edges=[u for u in s.all_units() if '->' in u]
        held=s.P.held_values(s.u3,ref)
        rows[sp]=dict(path=code(best),eligible=len(good),calls=m['calls'],full=full['calls'],greedy_calls=greedy['calls'],
            held=m['S_heldout_J3'],dp=by['J3+J1 DP']['S_heldout_J3'],random=result['random_qualified']['S_heldout_J3'],
            seam_disagreements=sum((vd[u].value>=.5)!=(held[u]>=.5) for u in edges),
            selected_seams={u:[round(float(vd[u].value),4),round(float(held[u]),4)] for u in LV.path_units(best) if '->' in u})
    stress={}
    for sub in itertools.combinations(['s1','s2','s3','s4','s5'],3):
        vd=s.P.verdicts(s.u3,SPLITS['A'][0])
        for u in edges:
            vd[u]=SC.verdict(s.u3[u],sub,[])
        options=[p for p in paths if not s.pre.intersection(p) and all(ok(u) for u in LV.path_units(p))]
        stress[''.join(x[-1] for x in sub)]=code(max(options,key=lambda p: sum(s.V[u] for u in p),default=None))
    rows['vary_seams_only']=stress
    policies=data['b3']['policies']
    for k in range(1,4):
        a,b=policies[f'fixed_k{k}'],policies[f'VRLV at K={k}']
        assert a['qualified_rate']==b['qualified_rate']
        if k==1: assert a['S_heldout_J3']==b['S_heldout_J3']
    return rows

def main():
    if not __debug__: raise RuntimeError('Run without -O')
    d={s:check(s) for s in ('lovehina','kick','elf3')}
    rng=random.Random(20261213)
    for r in json.loads((ROOT/'records/R07/scaling.json').read_text())['rows']:
        sims=[one(rng,r['N'],r['K'],r['p_pass']) for _ in range(200)]
        assert round(st.mean(a[0] for a in sims),2)==r['vrlv_units_mean']
        assert round(st.mean(a[3] for a in sims),3)==r['qualified_rate']
    with (ROOT/'ledger/calls.csv').open(encoding='utf-8-sig') as f:
        ledger=list(csv.DictReader(f))
    videos=[dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                 bytes=p.stat().st_size) for p in sorted((ROOT/'media').rglob('*.mp4'))]
    expected=Counter(r['output_hash'] for r in ledger if r['wave_id'].startswith('W') and r['status']=='SUCCEEDED')
    assert expected==Counter(v['sha256'] for v in videos if '/compare/' not in v['path'])
    d['video_cny']=str(sum(Decimal(r['actual_amount'] or 0) for r in ledger))
    d['media']=videos
    if '--write' in sys.argv:
        TARGET.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    assert d==json.loads(TARGET.read_text(encoding='utf8'))
    print('OK: 6 selections, 18 simulations,',len(videos),'videos,',d['video_cny'],'CNY')
if __name__=='__main__':
    main()
