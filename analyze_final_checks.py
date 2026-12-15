"""CPU audit of the two completed archives and inference-only controls."""
import argparse, json, hashlib, zipfile, math
from pathlib import Path
import pandas as pd
from tqdm.auto import tqdm
from analyze import aggregate, paired

def run(main,checks,out):
 out.mkdir(parents=True,exist_ok=True)
 z=zipfile.ZipFile(main); c=zipfile.ZipFile(checks)
 assert z.testzip() is None and c.testzip() is None
 sha=lambda b:hashlib.sha256(b).hexdigest()
 expected={(m,s,k,t,'reverse') for m in ('gpt2','gemma') for s in range(101,106) for k in ('A','B') for t in ('damaged','dgr')}
 expected|={('gemma',101,'H','none','bos')}|{('gemma',s,k,t,'bos') for s in range(101,106) for k in ('A','B') for t in ('none','damaged')}
 assert json.loads(c.read('progress.json'))==dict(completed=61,total=61,status='completed')
 records={}; scripts=set()
 for n in tqdm([n for n in c.namelist() if n!='progress.json'],desc='Audit final inference records'):
  d=json.loads(c.read(n));m,s,k,t,p=[d[x] for x in ('model','seed','lesion','method','phase')]; key=(m,s,k,t,p);assert key in expected and key not in records and d['status']=='completed'
  folder=f'original_records/{m}/'+('gpt2_primary_' if m=='gpt2' else 'gemma_replication_')+str(s)
  if folder+'/results.json' not in z.namelist():folder=f'replication/{m}/{s}'
  raw=z.read(folder+'/results.json');r=json.loads(raw);a=r['arms']; assert sha(raw)==d['source_record_sha256'];assert r['backbone_sha256']==d['backbone_sha256'];assert r['data_hashes']['primary']==d['primary_hash'];scripts.add(d['script_sha256'])
  v=d['metrics']['primary'];assert abs(aggregate(v)-d['loss'])<1e-9
  h=a['H_none']['metrics']['primary'];assert [(x['id'],x['tokens']) for x in v['rows']]==[(x['id'],x['tokens']) for x in h['rows']];assert d['healthy_baseline_eos']==h['loss']
  arm='H_none' if k=='H' else f'{k}_none' if t=='none' else f'{k}_{k}_{t}'
  assert d['archived_comparison_loss']==a[arm]['metrics']['primary']['loss']
  if k!='H':assert d['damaged_baseline_eos']==a[f'{k}_none']['metrics']['primary']['loss']
  if t!='none':
   cp=f'H_{k}_{t}' if p=='reverse' else arm;assert sha(z.read(folder+'/'+cp+'.pt'))==d['checkpoint_sha256']
   if p=='reverse':assert d['healthy_fit_eos']==a[cp]['metrics']['primary']['loss']
  records[key]=d
 assert set(records)==expected and scripts=={sha(Path(__file__).with_name("final_checks.py").read_bytes())}
 hbos=records['gemma',101,'H','none','bos']['loss'];rev=[];bos=[]
 for (m,s,k,t,p),d in records.items():
  if p=='reverse':
   H,D,DD,HD,HH=[d[x] for x in ('healthy_baseline_eos','damaged_baseline_eos','archived_comparison_loss','loss','healthy_fit_eos')]
   rev.append(dict(model=m,seed=s,lesion=k,method=t,H=H,D=D,DD=DD,HD=HD,HH=HH,advantage=HD-DD,healthy_adapter_gain=D-HD,specific_ratio=(HD-DD)/(D-H)))
  elif t=='damaged':
   D=records[m,s,k,'none','bos']['loss'];H=d['healthy_baseline_eos'];De=d['damaged_baseline_eos'];DDe=d['archived_comparison_loss']; DD=d['loss'];bos.append(dict(seed=s,lesion=k,H_bos=hbos,D_bos=D,DD_bos=DD,H_eos=H,D_eos=De,DD_eos=DDe,gain_bos=D-DD,gain_eos=De-DDe,excess_bos=D-hbos,excess_eos=De-H,recovery_bos=(D-DD)/(D-hbos),recovery_eos=(De-DDe)/(De-H)))
 rev=pd.DataFrame(rev);bos=pd.DataFrame(bos);rev.to_csv(out/'reverse_transfer.csv',index=False);bos.to_csv(out/'bos_sensitivity.csv',index=False)
 summary={}
 for (m,t),g in rev.groupby(['model','method']):
  summary[m+'_'+t]=dict(n=len(g),positive=int((g.advantage>0).sum()),healthy_adapter_gain=g.healthy_adapter_gain.mean(),advantage=g.advantage.mean(),specific_pooled=g.advantage.sum()/(g.D-g.H).sum(),healthy_adapter_pooled=g.healthy_adapter_gain.sum()/(g.D-g.H).sum(),**{'paired':paired(g.groupby('seed').advantage.mean())})
 summary['bos']=dict(positive=int((bos.gain_bos>0).sum()),pooled_bos=bos.gain_bos.sum()/bos.excess_bos.sum(),pooled_eos=bos.gain_eos.sum()/bos.excess_eos.sum(),**{k:float(bos[k].mean()) for k in bos.columns if k not in ['seed','lesion']},paired_gain=paired(bos.groupby('seed').gain_bos.mean()))
 summary['audit']=dict(records=len(records),archive_sha256=sha(Path(checks).read_bytes()),script_sha256=next(iter(scripts)),status='passed')
 (out/'final_checks_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--main',required=True);p.add_argument('--checks',required=True);p.add_argument('--out',type=Path,default=Path('analysis'));a=p.parse_args();run(a.main,a.checks,a.out)
