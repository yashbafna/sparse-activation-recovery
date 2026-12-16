"""Recompute manuscript statistics from original completed result archives."""
import argparse, json, hashlib, zipfile, statistics as st
from pathlib import Path

def audit(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names=z.namelist(); records=[]
        for n in names:
            if not n.endswith('/results.json'): continue
            r=json.loads(z.read(n));
            if 'arms' not in r: continue
            assert r['status']=='completed' and len(r['arms'])==32
            for name,h in r['provenance']['source_hashes'].items():
                matches=[x for x in names if x.rsplit('/',1)[-1]==name]
                assert any(hashlib.sha256(z.read(x)).hexdigest()==h for x in matches), name
            for a in r['arms'].values():
                for m in a['metrics'].values():
                    rows=m['rows']; assert sum(x['tokens'] for x in rows)==m['tokens']; assert abs(sum(x['loss'] for x in rows)/m['tokens']-m['loss'])<1e-9
                    if 'correct' in m: assert abs(st.mean(x['correct'] for x in rows)-m['correct'])<1e-9
            records.append(r)
    records.sort(key=lambda r:r['config']['seed']); assert records
    def metric(r,a,k='primary',v='loss'): return r['arms'][a]['metrics'][k][v]
    methods={'healthy':lambda k,o:'H_none','damaged':lambda k,o:k+'_none','magnitude':lambda k,o:k+'_magnitude','healthy gradient':lambda k,o:k+'_healthy','ordinary gradient':lambda k,o:k+'_'+k+'_damaged','DGR':lambda k,o:k+'_'+k+'_dgr','mismatch DGR':lambda k,o:k+'_'+o+'_dgr','mismatch ordinary':lambda k,o:k+'_'+o+'_damaged','gain only':lambda k,o:k+'_gain_only','LoRA':lambda k,o:k+'_lora_rank1','dense':lambda k,o:k+'_dense'}
    lesions=[(r,k,o) for r in records for k,o in [('A','B'),('B','A')]]
    summary={}
    for name,f in methods.items():
        summary[name]=[st.mean(metric(r,f(k,o),m,v) for r,k,o in lesions) for m,v in [('primary','loss'),('blimp','correct'),('lambada','correct')]]
    summary['random']=[st.mean(metric(r,k+'_random'+str(j),m,v) for r,k,o in lesions for j in range(3)) for m,v in [('primary','loss'),('blimp','correct'),('lambada','correct')]]
    def diff(r,k,o,method): return metric(r,k+'_'+o+'_'+method)-metric(r,k+'_'+k+'_'+method)
    seed_dgr=[st.mean(diff(r,k,o,'dgr') for k,o in [('A','B'),('B','A')]) for r in records]
    seed_ordinary=[st.mean(diff(r,k,o,'damaged') for k,o in [('A','B'),('B','A')]) for r in records]
    seed_adjusted=[st.mean(diff(r,k,o,'dgr')-(metric(r,'H_'+o+'_dgr')-metric(r,'H_'+k+'_dgr')) for k,o in [('A','B'),('B','A')]) for r in records]
    pairs=[{'seed':r['config']['seed'],'lesion':k,'damaged':metric(r,k+'_none'),'dgr':metric(r,k+'_'+k+'_dgr'),'ordinary':metric(r,k+'_'+k+'_damaged'),'dgr_match_adv':diff(r,k,o,'dgr'),'ordinary_match_adv':diff(r,k,o,'damaged')} for r,k,o in lesions]
    healthy_controls={}
    for method in ('damaged','dgr'):
        effects=[(metric(r,k+'_none')-metric(r,k+'_'+k+'_'+method),metric(r,'H_none')-metric(r,'H_'+k+'_'+method)) for r,k,o in lesions]
        healthy_controls[method]={'damaged_improvement':st.mean(a for a,b in effects),'healthy_improvement':st.mean(b for a,b in effects),'difference':st.mean(a-b for a,b in effects)}
    patches=[p for r in records for mech in r['mechanisms'].values() for p in mech['patch']]
    print(path.name,'seeds',len(records),'arms',sum(len(r['arms']) for r in records),'all losses verified')
    print('summary',summary); print('seed DGR',seed_dgr,'ordinary',seed_ordinary,'adjusted',seed_adjusted);print('pairs',pairs); print('patch counts',len(patches),sum(p['patched']<p['unselected_patch'] for p in patches),sum(p['patched']<p['moment_matched'] for p in patches));print('DGR worse than ordinary',sum(p['dgr']>p['ordinary'] for p in pairs))
    return dict(healthy_controls=healthy_controls,summary=summary,seed_dgr=seed_dgr,seed_ordinary=seed_ordinary,seed_adjusted=seed_adjusted,pairs=pairs,patch_counts=[len(patches),sum(p['patched']<p['unselected_patch'] for p in patches),sum(p['patched']<p['moment_matched'] for p in patches)])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpt',type=Path);p.add_argument('gemma',type=Path);p.add_argument('--out',type=Path,default=Path('audit_results.json'));a=p.parse_args();a.out.write_text(json.dumps({'gpt':audit(a.gpt),'gemma':audit(a.gemma)},indent=2))
