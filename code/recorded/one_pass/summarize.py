"""Seed-block summaries and publication figures; incomplete blocks never imputed."""
import argparse
import itertools
import json
import math
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import t

from final_v1 import original, SEEDS, BUDGETS, FRACTIONS, write_json


def effect(values):
    n=len(values)
    if not n:return {'n':0}
    mean=st.mean(values)
    result={'n':n,'mean':mean,'values':values,'ci95_t':None,'paired_dz':None,'signflip_two_sided':None}
    if n>1:
        sd=st.stdev(values); half=float(t.ppf(.975,n-1))*sd/math.sqrt(n)
        result['ci95_t']=[mean-half,mean+half]
        result['paired_dz']=mean/sd if sd else None
        result['signflip_two_sided']=sum(abs(st.mean(x*s for x,s in zip(values,signs)))>=abs(mean)-1e-12 for signs in itertools.product((-1,1),repeat=n))/2**n
    return result


def sign_one_sided(values,threshold=0.):
    nz=[x for x in values if x!=threshold];n=len(nz);k=sum(x>threshold for x in nz)
    return sum(math.comb(n,i) for i in range(k,n+1))/2**n if n else 1.


def load_primary(root,model,seed):
    p=original(root,model,seed)/'results.json'
    if not p.exists():p=root/'replication'/model/str(seed)/'results.json'
    if not p.exists():return None
    r=json.loads(p.read_text())
    if r['status']!='completed':return None
    assert len(r['arms'])==32
    return r


def collect(root):
    contrasts=[];curves=[];coverage={};details=[];negative=[]
    for model in ['gpt2','gemma']:
        coverage[model]=[];identity=None
        for seed in SEEDS:
            r=load_primary(root,model,seed)
            if r is None:continue
            coverage[model].append(seed)
            ident=(r['backbone_sha256'],r['provenance']['model_revision'],r['provenance']['dataset_revisions'],{k:r['data_hashes'][k] for k in ('primary','blimp','lambada')})
            if identity is None:identity=ident
            assert identity==ident,'Inconsistent model/test set within replication'
            L=lambda n:r['arms'][n]['metrics']['primary']['loss']
            for k,o in [('A','B'),('B','A')]:
                d=L(k+'_none');h=L('H_none');ordinary=L(f'{k}_{k}_damaged');dgr=L(f'{k}_{k}_dgr');random=st.mean(L(f'{k}_random{j}') for j in range(3))
                rec={'model':model,'seed':seed,'lesion':k,'healthy':h,'damaged':d,'ordinary':ordinary,'dgr':dgr,'random':random,'damage':d-h,'ordinary_improvement':d-ordinary,'dgr_improvement':d-dgr}
                for m in ('blimp','lambada'):
                    for method,name in [('healthy','H_none'),('damaged',k+'_none'),('ordinary',f'{k}_{k}_damaged'),('dgr',f'{k}_{k}_dgr')]:rec[f'{m}_{method}']=r['arms'][name]['metrics'][m]['correct']
                details.append(rec)
                values={'DGR_matched_advantage':L(f'{k}_{o}_dgr')-dgr,'ordinary_matched_advantage':L(f'{k}_{o}_damaged')-ordinary,'ordinary_over_DGR':dgr-ordinary,'ordinary_over_random':random-ordinary}
                for method,val in values.items():contrasts.append(dict(model=model,seed=seed,lesion=k,contrast=method,value=val))
                if d<=h or ordinary>=d or dgr>=d or values['DGR_matched_advantage']<=0 or values['ordinary_matched_advantage']<=0:negative.append({**rec,'DGR_matched_advantage':values['DGR_matched_advantage'],'ordinary_matched_advantage':values['ordinary_matched_advantage']})
            folder=root/'followup'/model/str(seed)
            def get(n):
                p=folder/f'{n}.json'
                return json.loads(p.read_text())['metrics']['primary']['loss'] if p.exists() else None
            for k in ('A','B'):
                for method in ('damaged','dgr'):
                    vals=[get(n) for n in ['H_none',f'target_100_{k}_none',f'transfer_{k}_{k}_{method}_D',f'transfer_{k}_{k}_{method}_H']]
                    if all(x is not None for x in vals):
                        h,d,ad,ah=vals
                        for label,value in [('damaged_improvement',d-ad),('healthy_improvement',h-ah),('damage_interaction',(d-ad)-(h-ah))]:contrasts.append(dict(model=model,seed=seed,lesion=k,contrast=f'transfer_{method}_{label}',value=value))
                h=get('H_none')
                if h is None:continue
                for frac in FRACTIONS:
                    tag=f'target_{round(frac*10000):03d}';d=get(f'{tag}_{k}_none')
                    if d is None:continue
                    for budget in (BUDGETS+['dense'] if frac==.01 else [184]):
                        n=f'{tag}_{k}_'+('dense' if budget=='dense' else f'b{budget}');a=get(n)
                        if a is None:continue
                        count=json.loads((folder/f'{n}.json').read_text())['scalars']
                        curves.append(dict(model=model,seed=seed,lesion=k,fraction=frac,budget=str(budget),scalars=count,healthy=h,damaged=d,repaired=a,damage=d-h,improvement=d-a))
                        if a>=d or d<=h:negative.append(dict(model=model,seed=seed,lesion=k,condition=n,healthy=h,damaged=d,repaired=a))
                rand=get(f'random_100_{k}_none');rep=get(f'random_100_{k}_b184');target=get(f'target_100_{k}_none');trep=get(f'target_100_{k}_b184')
                if all(x is not None for x in (rand,rep,target,trep)):
                    for label,val in [('targeted_minus_random_damage',target-rand),('targeted_minus_random_absolute_recovery',(target-trep)-(rand-rep))]:contrasts.append(dict(model=model,seed=seed,lesion=k,contrast=label,value=val))
                random_reps=[get(f'random_100_{k}_random{j}') for j in range(3)]
                if rep is not None and all(x is not None for x in random_reps):contrasts.append(dict(model=model,seed=seed,lesion=k,contrast='random_lesion_ordinary_over_random_support',value=st.mean(random_reps)-rep))
    return pd.DataFrame(contrasts),pd.DataFrame(curves),coverage,pd.DataFrame(details),negative


def complete_pairs(df,keys):
    return df.groupby(keys,sort=True).filter(lambda g:len(g)==2 and set(g.lesion)=={'A','B'})


def report(root):
    out=root/'analysis_final';out.mkdir(parents=True,exist_ok=True)
    c,curves,coverage,details,negative=collect(root)
    c.to_csv(out/'paired_contrasts.csv',index=False);curves.to_csv(out/'curve_lesions.csv',index=False);details.to_csv(out/'primary_lesions.csv',index=False)
    summary={}
    if not c.empty:
        pairs=complete_pairs(c,['model','contrast','seed']).groupby(['model','contrast','seed']).value.mean().reset_index()
        for (model,name),g in pairs.groupby(['model','contrast']):summary[f'{model}/{name}']={**effect(g.value.tolist()),'seeds':g.seed.tolist(),'complete':len(g)==5}
    primary=summary.get('gpt2/DGR_matched_advantage',{})
    if primary.get('complete'):
        primary['original_one_sided_sign_p']=sign_one_sided(primary['values'])
        primary['all_above_original_0_01_threshold']=all(x>.01 for x in primary['values'])
    write_json(out/'statistics.json',{'coverage':coverage,'contrasts':summary,'failure_cases':negative,'notes':'Seed-pair means; approximate t intervals and paired dz, exact two-sided sign-flip test assuming symmetric exchangeable signs. Fixed model and test corpus; not population inference. Followups exploratory; unadjusted p-values descriptive. Missing arms not imputed.'})
    curve_summary=[]
    if not curves.empty:
        groups=['model','fraction','budget','seed'];pairs=complete_pairs(curves,groups)
        for (model,frac,budget),g in pairs.groupby(groups[:-1]):
            x=g.groupby('seed')[['damage','improvement']].mean();damage=float(x.damage.mean());improvement=float(x.improvement.mean())
            curve_summary.append(dict(model=model,fraction=float(frac),budget=budget,scalars=int(g.scalars.iloc[0]),seeds=x.index.tolist(),n=len(x),damage=damage,improvement=improvement,recovery=improvement/damage if damage>0 else None,damage_stats=effect(x.damage.tolist()),improvement_stats=effect(x.improvement.tolist())))
    write_json(out/'curve_statistics.json',curve_summary)
    for axis,title,xlabel,select_rows in [('fraction','Damage severity','Ablated coordinates (%)',lambda r:r['budget']=='184'),('scalars','Parameter efficiency','Trainable scalars',lambda r:r['fraction']==.01)]:
        rows=sorted([r for r in curve_summary if r['model']=='gpt2' and select_rows(r)],key=lambda r:r[axis])
        if not rows:continue
        fig,ax=plt.subplots(figsize=(6.2,3.8));xs=[r[axis]*(100 if axis=='fraction' else 1) for r in rows]
        for metric,label in [('improvement','Recovered NLL'),('damage','Damage excess NLL')]:
            ys=[r[metric] for r in rows];ax.plot(xs,ys,marker='o',label=label)
            for x,y,r in zip(xs,ys,rows):
                ci=r[metric+'_stats']['ci95_t']
                if ci:ax.errorbar(x,y,yerr=[[y-ci[0]],[ci[1]-y]],fmt='none',capsize=3)
        ax.set_xscale('log');ax.set_xlabel(xlabel);ax.set_ylabel('NLL (nats/token)');ax.set_title(title+' — GPT-2');ax.legend();ax.grid(alpha=.2)
        fig.text(.5,.01,'Seed-pair means; t intervals where n > 1. n per point: '+', '.join(str(r['n']) for r in rows),ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(out/f'{axis}.pdf');fig.savefig(out/f'{axis}.png',dpi=180);plt.close(fig)
    print('Coverage:',coverage,'\nAnalysis:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);report(p.parse_args().root)
