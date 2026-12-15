"""Independent CPU reaggregation of the V1 saved evidence. No model execution."""
import argparse, json, itertools, math, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def record(root,m,s):
    p=root/'original_records'/m/(('gpt2_primary_' if m=='gpt2' else 'gemma_replication_')+str(s))/'results.json'
    return p if p.exists() else root/'replication'/m/str(s)/'results.json'
def aggregate(v):
    rows=v['rows']; assert len({r['id'] for r in rows})==len(rows)
    n=sum(r['tokens'] for r in rows); l=math.fsum(r['loss'] for r in rows)/n
    assert n==v['tokens'] and abs(l-v['loss'])<1e-9
    assert all(math.isfinite(r['loss']) and r['tokens']>0 for r in rows)
    for k in ('correct','normalized_correct'):
        if k in v: assert abs(np.mean([r[k] for r in rows])-v[k])<1e-12
    return l

def paired(v):
    a=np.array(v); n=len(a); mu=a.mean(); half=t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)
    p=np.mean([abs(np.mean(a*np.array(s)))>=abs(mu)-1e-12 for s in itertools.product([-1,1],repeat=n)])
    return {'mean':float(mu),'ci_low':float(mu-half),'ci_high':float(mu+half),'p':float(p),'n':n,'blocks':a.tolist()}

def main(root,out,fig):
    out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    rows=[]; transfers=[]; curves=[]; contrasts=[]; counts=0; fcount=0; failures=[]; provenance=[]
    for m,s in tqdm(list(itertools.product(['gpt2','gemma'],range(101,106))),desc='Audit model/seed'):
        path=record(root,m,s); r=json.loads(path.read_text()); assert r['status']=='completed' and len(r['arms'])==32 and len(r.get('completed_arms',r['arms']))==32
        if 'initial_backbone_sha256' in r: assert r['initial_backbone_sha256']==r['backbone_sha256']
        assert json.loads((root/'one_pass_v1_2'/m/f'{s}.json').read_text())['status']=='completed'
        for a in r['arms'].values():
            for v in a['metrics'].values():aggregate(v);counts+=1
        for name,a in r['arms'].items():
            if name!='H_none':
                for k in ('primary','blimp','lambada'):
                    assert [x['id'] for x in a['metrics'][k]['rows']]==[x['id'] for x in r['arms']['H_none']['metrics'][k]['rows']]
        provenance.append({'model':m,'seed':s,'record':str(path.relative_to(root)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'gpu':r['provenance']['gpu'],'backbone':r['backbone_sha256'],'primary_hash':r['data_hashes']['primary']})
        f=root/'followup'/m/str(s); fo={}
        for p in f.glob('*.json'):
            if p.name=='manifest.json':continue
            q=json.loads(p.read_text());assert q['status']=='completed';fo[p.stem]=aggregate(q['metrics']['primary']);fcount+=1
        L=lambda a:r['arms'][a]['metrics']['primary']['loss']
        for k,o in [('A','B'),('B','A')]:
            h,d=L('H_none'),L(k+'_none'); assert d>h
            names={'healthy':['H_none'],'damaged':[k+'_none'],'random':[f'{k}_random{i}' for i in range(3)],'magnitude':[k+'_magnitude'],'healthy gradient':[k+'_healthy'],'ordinary':[f'{k}_{k}_damaged'],'DGR':[f'{k}_{k}_dgr'],'gain only':[k+'_gain_only'],'LoRA':[k+'_lora_rank1'],'dense':[k+'_dense']}
            for method,arms in names.items():
                v=np.mean([L(a) for a in arms]); rows.append(dict(model=m,seed=s,lesion=k,method=method,nll=v,damage=d-h,improvement=d-v,recovery=(d-v)/(d-h),blimp=np.mean([r['arms'][a]['metrics']['blimp']['correct'] for a in arms]),lambada=np.mean([r['arms'][a]['metrics']['lambada']['correct'] for a in arms])))
            ordinary=L(f'{k}_{k}_damaged');dg=L(f'{k}_{k}_dgr')
            values={'ordinary vs random':np.mean([L(f'{k}_random{i}') for i in range(3)])-ordinary,'ordinary vs DGR':dg-ordinary,'ordinary matching':L(f'{k}_{o}_damaged')-ordinary,'DGR matching':L(f'{k}_{o}_dgr')-dg}
            for benchmark in ('blimp','lambada'):
                values[benchmark+' ordinary vs damaged']=r['arms'][f'{k}_{k}_damaged']['metrics'][benchmark]['correct']-r['arms'][k+'_none']['metrics'][benchmark]['correct']
            for method in ['damaged','dgr']:
                a=fo[f'transfer_{k}_{k}_{method}_D']; b=fo[f'transfer_{k}_{k}_{method}_H']; assert abs(a-L(f'{k}_{k}_{method}'))<1e-9
                hh=L(f'H_{k}_{method}'); transfers.append(dict(model=m,seed=s,lesion=k,method=method,healthy=h,damaged=d,DD=a,DH=b,HH=hh,damaged_gain=d-a,healthy_gain=h-b,interaction=(d-a)-(h-b),separate_fit_difference=(d-a)-(h-hh)))
                values[f'{method} transfer interaction']=(d-a)-(h-b)
            if m=='gpt2':
                for frac in [10,50,100,200,500]:
                    for budget in ([16,32,64,128,184,368,'dense'] if frac==100 else [184]):
                        base=fo[f'target_{frac:03d}_{k}_none'];a=fo[f'target_{frac:03d}_{k}_'+('dense' if budget=='dense' else f'b{budget}')];curves.append(dict(seed=s,lesion=k,severity=frac/100,budget=str(budget),damage=base-h,improvement=base-a,recovery=(base-a)/(base-h) if base>h else np.nan))
                rd=fo[f'random_100_{k}_none'];rr=fo[f'random_100_{k}_b184'];values['targeted vs random damage']=d-rd;values['targeted vs random absolute recovery']=(d-ordinary)-(rd-rr);values['random lesion ordinary vs random support']=np.mean([fo[f'random_100_{k}_random{i}'] for i in range(3)])-rr
            for c,v in values.items():
                contrasts.append(dict(model=m,seed=s,lesion=k,contrast=c,value=v))
                if v<=0:failures.append(dict(model=m,seed=s,lesion=k,contrast=c,value=v))
    df=pd.DataFrame(rows);tr=pd.DataFrame(transfers);cu=pd.DataFrame(curves);co=pd.DataFrame(contrasts)
    for name,x in [('primary',df),('transfer',tr),('curves',cu),('contrasts',co),('exceptions',pd.DataFrame(failures)),('provenance',pd.DataFrame(provenance))]:x.to_csv(out/f'{name}.csv',index=False)
    summ={}
    for (m,k),g in co.groupby(['model','contrast']):summ[m+'/'+k]=paired(g.groupby('seed').value.mean())
    (out/'statistics.json').write_text(json.dumps(summ,indent=2)); audit={'main_conditions':len(provenance)*32,'main_metric_records_verified':counts,'followup_metric_records_verified':fcount,'seed_markers':len(provenance),'validation_passed':sum(json.loads(p.read_text())['status']=='passed' for p in (root/'validation').glob('*/*.json'))};(out/'audit.json').write_text(json.dumps(audit,indent=2))
    table=df.groupby(['model','method']).agg(nll=('nll','mean'),damage=('damage','mean'),improvement=('improvement','mean'),mean_recovery=('recovery','mean'),blimp=('blimp','mean'),lambada=('lambada','mean'));table['pooled_recovery']=table.improvement/table.damage;table.to_csv(out/'main_summary.csv')
    ctab=cu.groupby(['severity','budget']).agg(damage=('damage','mean'),improvement=('improvement','mean'),mean_recovery=('recovery','mean'));ctab['pooled_recovery']=ctab.improvement/ctab.damage;ctab.to_csv(out/'curve_summary.csv')
    tr.groupby(['model','method'])[['damaged_gain','healthy_gain','interaction','separate_fit_difference']].mean().to_csv(out/'transfer_summary.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    methods=['random','magnitude','healthy gradient','ordinary','DGR','gain only','LoRA','dense']
    fig1,axs=plt.subplots(1,2,figsize=(8.4,3.8),sharey=True)
    for ax,m in zip(axs,['gpt2','gemma']):
        for i,k in enumerate(methods):
            g=df[(df.model==m)&(df.method==k)];x=g.groupby('seed')[['improvement','damage']].mean();y=100*x.improvement/x.damage;ax.scatter(y,[i]*len(y),s=15,alpha=.65);ax.plot(100*g.improvement.mean()/g.damage.mean(),i,'D',color='black',ms=5)
        ax.set_title(m);ax.axvline(0,c='gray',lw=.7);ax.set_xlabel('Excess NLL recovered (%)');ax.set_yticks(range(len(methods)),methods);ax.invert_yaxis() if m=='gpt2' else None
    fig1.tight_layout();fig1.savefig(fig/'recovery.pdf');plt.close(fig1)
    f,ax=plt.subplots(1,2,figsize=(8,3.4))
    for a,m in zip(ax,['gpt2','gemma']):
        g=tr[(tr.model==m)&(tr.method=='damaged')].groupby('seed')[['damaged_gain','healthy_gain']].mean()
        for _,r in g.iterrows():a.plot([0,1],[r.damaged_gain,r.healthy_gain],marker='o',alpha=.7)
        a.axhline(0,c='gray',lw=.8);a.set_xticks([0,1],['Damaged','Healthy']);a.set_title(m);a.set_ylabel('NLL improvement (nats/token)')
    f.tight_layout();f.savefig(fig/'transfer.pdf');plt.close(f)
    f,ax=plt.subplots(1,2,figsize=(8,3.4))
    for a,sub,key,label in [(ax[0],cu[(cu.severity==1)&(cu.budget!='dense')].assign(b=lambda x:x.budget.astype(int)),'b','Trainable scalars'),(ax[1],cu[cu.budget=='184'],'severity','Lesion fraction (%)')]:
        for seed,g in sub.groupby('seed'):
            z=g.groupby(key)[['damage','improvement']].mean().sort_index();a.plot(z.index,100*z.improvement/z.damage,marker='.',alpha=.4)
        z=sub.groupby(key)[['damage','improvement']].mean().sort_index();a.plot(z.index,100*z.improvement/z.damage,'k-o',label='Pooled');a.set_xscale('log');a.set_xlabel(label);a.set_ylabel('Excess NLL recovered (%)');a.axhline(0,c='gray',lw=.7)
    f.tight_layout();f.savefig(fig/'sweeps.pdf');plt.close(f)
    print(audit);print(table.round(4));print(ctab.round(4))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('analysis'));p.add_argument('--figures',type=Path,default=Path('figures'));a=p.parse_args();main(a.root,a.out,a.figures)
