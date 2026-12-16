"""Locked analysis: one independent lesion-pair/training shard is one observation."""
import argparse,csv,json,math,statistics,hashlib
from pathlib import Path

def sign_p(xs,threshold=0.):
    # Exact one-sided sign test, ties excluded. No Gaussian assumption.
    nz=[x-threshold for x in xs if x!=threshold];n=len(nz);k=sum(x>0 for x in nz)
    return sum(math.comb(n,i) for i in range(k,n+1))/2**n if n else 1.

def analyze(paths,plan):
    groups={}; incomplete=[]; per=[];seen=set(); lesions={}
    for p in paths:
        r=json.loads(p.read_text());c=r['config'];v=r['provenance'];model=v['model'];key=(model,c['fraction']);seed=c['seed']
        if r['status']!='completed':incomplete.append(dict(file=str(p),status=r['status'],error=r.get('error')));continue
        expected=next((g for g in plan['groups'] if (g['model'],g['fraction'])==key),None)
        assert expected and seed in plan['seeds'] and c['stage']=='confirm',f'Unexpected shard {p}'
        for k,val in plan['fixed'].items():assert c[k]==val,(p,k,c[k],val)
        assert v['stimuli_hash']==plan['stimuli_hash'] and v['localizer_commit']==plan['localizer_commit']
        for k,val in plan['revisions'].items():
            if k in v['dataset_revisions']:assert v['dataset_revisions'][k]==val
            if k==model:assert v['model_revision']==val
        for k,val in plan['source_hashes'].items():assert v['source_hashes'][k]==val,(p,k)
        assert (key,seed) not in seen,f'Duplicate seed {p}';seen.add((key,seed))
        for h in r['lesion_hashes'].values():
            assert h not in lesions.setdefault(key,set()),f'Duplicate lesion {p}'
            lesions[key].add(h)
        ident=(v['model_revision'],r['backbone_sha256'],json.dumps(v['dataset_revisions'],sort_keys=True),r['data_hashes']['primary'],r['data_hashes']['blimp'],r['data_hashes']['lambada'])
        g=groups.setdefault(key,{'identity':ident,'rows':[]});assert g['identity']==ident,f'Inconsistent test split/revision/backbone {p}'
        a=r['arms'];assert len(a)==32;assert len(r['mechanisms'])==2
        def L(n):return a[n]['metrics']['primary']['loss']
        obs=[]
        for k,o in [('A','B'),('B','A')]:
            d=L(k+'_none');h=L('H_none');matched=L(k+'_'+k+'_dgr');wrong=L(k+'_'+o+'_dgr');ordinary=L(k+'_'+k+'_damaged');cross=L(k+'_'+o+'_damaged');random=statistics.mean(L(k+'_random'+str(i)) for i in range(3))
            assert a[k+'_'+k+'_dgr']['allocated_trainable']==a[k+'_'+o+'_dgr']['allocated_trainable']==2*c['budget']
            row=dict(model=model,fraction=c['fraction'],seed=seed,lesion=k,healthy=h,damaged=d,matched_dgr=matched,mismatched_dgr=wrong,matched_ordinary=ordinary,mismatched_ordinary=cross,matched_advantage=wrong-matched,ordinary_matched_advantage=cross-ordinary,dgr_advantage=ordinary-matched,ordinary_vs_random=random-ordinary,healthy_adjusted_matched_advantage=(wrong-matched)-(L('H_'+o+'_dgr')-L('H_'+k+'_dgr')),damage=d-h,recovery_fraction=(d-matched)/(d-h) if d>h else None,gain_only=L(k+'_gain_only'),lora=L(k+'_lora_rank1'),lora_params=a[k+'_lora_rank1']['allocated_trainable'],dense=L(k+'_dense'),blimp_delta=a[k+'_'+k+'_dgr']['metrics']['blimp']['correct']-a[k+'_none']['metrics']['blimp']['correct'],lambada_delta=a[k+'_'+k+'_dgr']['metrics']['lambada']['correct']-a[k+'_none']['metrics']['lambada']['correct'])
            obs.append(row);per.append(row)
        fields=['matched_advantage','ordinary_matched_advantage','dgr_advantage','ordinary_vs_random','healthy_adjusted_matched_advantage','damage','blimp_delta','lambada_delta'];g['rows'].append(dict(seed=seed,**{f:statistics.mean(x[f] for x in obs) for f in fields}))
    summary=[]
    for key,g in groups.items():
        rows=g['rows'];n=len(rows);primary=[x['matched_advantage'] for x in rows];complete=set(x['seed'] for x in rows)==set(plan['seeds']);metrics={f:dict(mean=statistics.mean(x[f] for x in rows),values=[x[f] for x in rows]) for f in rows[0] if f!='seed'}
        summary.append(dict(model=key[0],fraction=key[1],n=n,complete=complete,seeds=[x['seed'] for x in rows],metrics=metrics,primary_one_sided_sign_p=sign_p(primary) if complete else None,practical_threshold=plan['minimum_effect'],all_above_practical_threshold=all(x>plan['minimum_effect'] for x in primary) if complete else None,median_primary=statistics.median(primary),primary_group=key==(plan['groups'][0]['model'],plan['groups'][0]['fraction'])))
    return dict(summary=summary,per_lesion=per,incomplete=incomplete,notes='Primary is mean within-pair matched minus mismatched DGR benefit (positive NLL advantage) on WikiText test; sign test targets median seed-pair advantage, only primary group inferential. n=5 low power; fixed test set and model checkpoint, overlapping lesion sampling pools. All other contrasts descriptive; no automatic publication verdict.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--plan',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);r=analyze(sorted(Path(a.root).rglob('results.json')),json.loads(Path(a.plan).read_text()));(out/'analysis.json').write_text(json.dumps(r,indent=2,allow_nan=False));rows=r['per_lesion']
    if rows:
        with (out/'per_lesion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({'summary':r['summary'],'incomplete':r['incomplete']},indent=2))
