"""Inference-only post-hoc controls. Run against the completed V1 Drive directory."""
import argparse, gc, json, hashlib, sys, time, zipfile
from pathlib import Path
import torch
from tqdm.auto import tqdm

def run(root,repo):
    sys.path.insert(0,str(root/'runner_v1_2'))
    from final_v1 import setup, original, write_json, sha
    from confirm_recovery import Sparse, evaluate, fingerprint
    from gpt2_experiment import digest
    out=root/'final_checks_v1';out.mkdir(exist_ok=True)
    tasks=[(m,s,k,method,'reverse') for m in ('gpt2','gemma') for s in range(101,106) for k in ('A','B') for method in ('damaged','dgr')]
    tasks += [('gemma',101,'H','none','bos')]+[('gemma',s,k,method,'bos') for s in range(101,106) for k in ('A','B') for method in ('none','damaged')]
    def dest(t):
        m,s,k,method,phase=t;return out/m/str(s)/f'{phase}_{k}_{method}.json'
    source_sha=sha(Path(__file__)); started=time.monotonic()
    with tqdm(total=len(tasks),desc='Overall inference checks',unit='condition') as bar:
        for model in ('gpt2','gemma'):
            mt=[t for t in tasks if t[0]==model];pending=[t for t in mt if not dest(t).exists()]
            for task in mt:
                if dest(task).exists():
                    q=json.loads(dest(task).read_text());assert q['status']=='completed' and q['script_sha256']==source_sha;bar.update(1)
            if not pending:continue
            print('Loading',model,'once; reconstructing pinned evaluation corpus',flush=True)
            a,ctx,info,_=setup(root,repo,model,101)
            m,blocks,be,A,B,mag,cal,train,sets,prov,score=ctx
            zero=torch.zeros_like(A); eos=be.eos; primary={'primary':sets['primary']};fp=fingerprint(m)
            cache={}
            for seed in range(101,106):
                folder=original(root,model,seed)
                if not (folder/'results.json').exists():folder=root/'replication'/model/str(seed)
                rec=json.loads((folder/'results.json').read_text());assert rec['status']=='completed' and fp==rec['backbone_sha256'];assert rec['data_hashes']['primary']==digest(sets['primary'])
                rank=torch.load(folder/'ranking.pt',map_location='cpu',weights_only=True)
                for k in ('A','B'):assert rec['lesion_hashes'][k]==digest(rank[k].tolist())
                cache[seed]=(folder,rec,rank)
            for task in pending:
                _,seed,k,method,phase=task;folder,rec,rank=cache[seed];lesion=zero if k=='H' else rank[k].to(zero.device); mask=zero; state=None; cp=None
                bar.set_postfix_str(f'{model} seed {seed} {phase} {k}/{method}')
                if method!='none':
                    cp=folder/(f'H_{k}_{method}.pt' if phase=='reverse' else f'{k}_{k}_{method}.pt')
                    state=torch.load(cp,map_location='cpu',weights_only=True);mask=state['mask'].to(zero.device)
                    assert not state.get('gain_only',False) and state.get('lora') is None
                    assert torch.equal(state['lesion'],(zero if phase=='reverse' else lesion).cpu())
                    if phase=='reverse':
                        counterpart=torch.load(folder/f'{k}_{k}_{method}.pt',map_location='cpu',weights_only=True);assert torch.equal(state['mask'],counterpart['mask']);assert torch.equal(counterpart['lesion'],lesion.cpu())
                h=Sparse(blocks,lesion,mask);h.audit=True
                try:
                    if state is not None:h.load_state_dict(state['adapters'])
                    be.eos=be.tok.bos_token_id if phase=='bos' else eos;assert be.eos is not None
                    v=evaluate(be,primary,2)['primary'];assert [x['id'] for x in v['rows']]==[x['id'] for x in rec['arms']['H_none']['metrics']['primary']['rows']]
                    assert v['tokens']==rec['arms']['H_none']['metrics']['primary']['tokens']
                    old=rec['arms']['H_none' if k=='H' else f'{k}_none' if method=='none' else f'{k}_{k}_{method}']['metrics']['primary']['loss']
                    result={'status':'completed','model':model,'seed':seed,'lesion':k,'method':method,'phase':phase,'prefix_id':be.eos,'loss':v['loss'],'metrics':{'primary':v},'archived_comparison_loss':old,'healthy_baseline_eos':rec['arms']['H_none']['metrics']['primary']['loss'],'damaged_baseline_eos':rec['arms'][f'{k}_none']['metrics']['primary']['loss'] if k!='H' else None,'healthy_fit_eos':rec['arms'][f'H_{k}_{method}']['metrics']['primary']['loss'] if phase=='reverse' else None,'checkpoint_sha256':sha(cp) if cp else None,'source_record_sha256':sha(folder/'results.json'),'script_sha256':source_sha,'backbone_sha256':fp,'primary_hash':info['data_hashes']['primary'],'provenance':prov}
                    write_json(dest(task),result)
                finally:h.close();be.eos=eos
                bar.update(1);done=bar.n;elapsed=time.monotonic()-started
                write_json(out/'progress.json',{'completed':done,'total':len(tasks),'elapsed_this_session_seconds':elapsed,'last':list(task)})
            assert fingerprint(m)==fp
            del ctx,m,blocks,be,h,cache;gc.collect();torch.cuda.empty_cache()
    assert all(dest(t).exists() for t in tasks)
    write_json(out/'progress.json',{'completed':len(tasks),'total':len(tasks),'status':'completed'})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);a=p.parse_args();run(a.root,a.repo)
