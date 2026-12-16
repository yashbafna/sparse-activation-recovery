"""V1 follow-up runner. AI-assisted implementation; human and GPU validation pending.
New analyses are post hoc, not part of the original locked confirmation.
"""
import argparse
import hashlib
import json
import os
import random
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from confirm_lm import prepare
from confirm_recovery import (Sparse, allocate, atomic_torch_save, evaluate, fingerprint,
                              grad, parser, rnd, run, sample_lesions, select)
from gpt2_experiment import digest

MODELS = {'gpt2': 'openai-community/gpt2', 'gemma': 'google/gemma-3-1b-pt'}
SEEDS = list(range(101, 106))
FRACTIONS = [.001, .005, .01, .02, .05]
BUDGETS = [16, 32, 64, 128, 184, 368]

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original(root, model, seed):
    return root / 'original_records' / model / (('gpt2_primary_' if model=='gpt2' else 'gemma_replication_')+str(seed))


def import_archives(root, source):
    """Verify original source hashes and per-row aggregates before copying evidence."""
    from audit import audit
    report = {}
    for model, pattern in [('gpt2','*Confirm*gpt2*.zip'),('gemma','*Gemma*.zip')]:
        path, = sorted(source.glob(pattern))
        report[model] = {'archive_sha256':sha(path), 'audit':audit(path)}
        with zipfile.ZipFile(path) as z:
            dest = root/'original_records'/model
            for name in z.namelist():
                if name.endswith('/'): continue
                p=dest/name
                if not p.resolve().is_relative_to(dest.resolve()): raise ValueError(name)
                if not p.exists():
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(z.read(name))
                else:
                    assert p.read_bytes()==z.read(name), f'Original record changed: {p}'
    write_json(root/'archive_audit.json', report)


def args_for(root, repo, model, seed):
    return parser().parse_args(['--kind','pretrained','--stage','confirm','--model',MODELS[model],
        '--repo',str(repo),'--revision-lock',str(root/'revisions.json'),'--device','cuda',
        '--out',str(root/'replication'/model/str(seed)), '--seed',str(seed), '--fraction','.01',
        '--budget','92','--batch','2','--eval-batch','2','--steps','40','--lr','.005',
        '--random-controls','3','--cal-examples','48','--train-examples','192','--eval-examples','256',
        '--pairs-per-config','8','--retention-examples','128','--max-len','256'])


def setup(root, repo, model, seed):
    a = args_for(root,repo,model,seed)
    ctx=prepare(a)
    m,blocks,be,A,B,mag,cal,train,sets,prov,score=ctx
    data_hashes={k:digest(v) for k,v in {'cal':cal,'train':train,**sets}.items()}
    rng=random.Random(seed+11)
    batches=[rng.sample(train,a.batch) for _ in range(a.steps)]
    info={'data_hashes':data_hashes,'batch_hash':digest(batches),'lesion_hashes':{'A':digest(A.cpu().tolist()),'B':digest(B.cpu().tolist())},
          'provenance':prov,'backbone_sha256':fingerprint(m), 'model_config':m.config.to_dict(),
          'tokenizer':{'class':type(be.tok).__name__,'bos':be.tok.bos_token_id,'eos':be.eos,'pad':be.tok.pad_token_id},
          'source_sha256':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}}
    info=json.loads(json.dumps(info,allow_nan=False))
    prior=original(root,model,seed)/'results.json'
    if prior.exists():
        old=json.loads(prior.read_text())
        for k in ('data_hashes','batch_hash','lesion_hashes','backbone_sha256'):
            assert old[k]==info[k], f'Archive mismatch {model}/{seed}: {k}'
    return a,ctx,info,batches


def verify_scoring(be,sets):
    """Check legacy scoring against a float64 reference and separate forward passes.

    Validation-only hotfix; original training and benchmark scoring are unchanged.
    Absolute tolerances are in nats per token, not summed sequence loss.
    The original archive replay tolerances remain unchanged.
    """
    from gpt2_experiment import token_losses
    tol=5e-4
    diagnostics={"tolerance_nats_per_token":tol}
    def check(name,actual,expected,tokens):
        actual=torch.as_tensor(actual,dtype=torch.float64,device=be.dev)
        expected=torch.as_tensor(expected,dtype=torch.float64,device=be.dev)
        tokens=torch.as_tensor(tokens,dtype=torch.float64,device=be.dev)
        assert torch.all(tokens>0), (name,"empty target")
        err=(actual-expected).abs()/tokens
        diagnostics[name]=float(err.max())
        print(f"Scoring check {name}: {float(err.max()):.8g} nats/token (limit {tol})",flush=True)
        assert torch.isfinite(err).all() and torch.all(err<=tol), (name,err.tolist())
    def reference(logits,ids,att):
        # Independent float64 logsumexp - target logit, bounded temporary memory.
        sums=[]
        for i in range(len(ids)):
            length=int(att[i].sum()); total=0.0
            assert length>1 and bool(att[i,:length].all()) and not bool(att[i,length:].any())
            for start in range(0,length-1,8):
                end=min(start+8,length-1)
                z=logits[i,start:end].double()
                y=ids[i,start+1:end+1,None]
                total=total+(z.logsumexp(-1)-z.gather(-1,y).squeeze(-1)).sum()
            sums.append(total)
        return torch.stack(sums)
    probe=sets['primary'][:2]
    enc=be.encode([r['text'] for r in probe]);ids=enc['input_ids'];att=enc['attention_mask']
    with torch.no_grad():
        logits=be.m(**enc).logits
        n,t=token_losses(logits,ids,att)
        manual=reference(logits,ids,att)
        for i in range(len(probe)):
            assert int(t[i])==int(att[i].sum())-1==len(be.ids(probe[i]['text']))
        check('same_logits_legacy_vs_float64',n,manual,t)
        del logits
        rerun,rt=be.loss(probe)
        assert torch.equal(t,rt)
        check('repeated_forward',rerun,n,t)
        labels=ids.masked_fill(att==0,-100)
        hf=be.m(**enc,labels=labels).loss
        check('hf_model_loss',hf,manual.sum()/t.sum(),1)
        for i,r in enumerate(probe):
            single,st=be.loss([r]);assert int(st[0])==int(t[i])
            check(f'padding_invariance_{i}',single[0],n[i],t[i])
        # Keep the discrete benchmark checks exact.
        for row in sets['lambada'][:4]:
            e=be.encode([row['text']]);seq=e['input_ids'];k=row['target_tokens'];prefix=seq[:,:-k];targets=seq[0,-k:]
            generated=[]
            for _ in range(k):
                nxt=be.m(input_ids=prefix,attention_mask=torch.ones_like(prefix)).logits[0,-1].argmax()
                generated.append(nxt);prefix=torch.cat([prefix,nxt.view(1,1)],dim=1)
            assert int(torch.equal(torch.stack(generated),targets))==be.rows([row],'lambada')[0]['correct'], ('lambada',row['id'])
        for i,row in enumerate(sets['blimp'][:2]):
            vals=[];counts=[]
            for key in ('good','bad'):
                e=be.encode([row[key]]);ls=be.m(**e).logits
                vals.append(float(reference(ls,e['input_ids'],e['attention_mask'])[0]));counts.append(len(be.ids(row[key])))
                del ls
            actual=be.rows([row],'blimp')[0]
            assert [actual['tokens'],actual['bad_tokens']]==counts
            check(f'blimp_{i}',[actual['loss'],actual['bad_loss']],vals,counts)
            assert actual['correct']==int(vals[0]<vals[1]), ('blimp',row['id'])
    return {'manual_nll':float(manual.sum()/t.sum()),'hf_nll':float(hf),
            'padding_invariance':'pass','lambada_greedy_probe':'pass','blimp_logprob_probe':'pass',
            'scoring_diagnostics':diagnostics,'validator_version':'1.0.1'}


def load_state(blocks,zero,path,healthy=False):
    state=torch.load(path,map_location='cpu',weights_only=True)
    mask=state['mask'].to(zero.device); lesion=zero if healthy else state['lesion'].to(zero.device)
    assert not state.get('gain_only',False) and state.get('lora') is None
    h=Sparse(blocks,lesion,mask)
    h.load_state_dict(state['adapters']);h.audit=True
    return h


def replay(root,model,seed,ctx,info):
    m,blocks,be,A,B,mag,cal,train,sets,prov,score=ctx
    folder=original(root,model,seed);old=json.loads((folder/'results.json').read_text());zero=torch.zeros_like(A)
    result={'info':info,'scoring':verify_scoring(be,sets),'comparisons':{}}
    small={k:v[:8] for k,v in sets.items()}
    # Includes primary, BLiMP and LAMBADA under healthy, lesion, and fitted adapter states.
    for name in ['H_none','A_none','B_none','A_A_damaged','B_B_dgr']:
        if name.endswith('_none'):
            h=Sparse(blocks,{'H':zero,'A':A,'B':B}[name[0]],zero)
        else:h=load_state(blocks,zero,folder/f'{name}.pt')
        try:
            actual=evaluate(be,small,2);errors={}
            for k,v in actual.items():
                expected=old['arms'][name]['metrics'][k]['rows'][:len(v['rows'])]
                diffs=[]
                for x,y in zip(v['rows'],expected):
                    assert x['id']==y['id'] and x['tokens']==y['tokens']
                    diffs.append(abs(x['loss']-y['loss'])/x['tokens'])
                    if 'correct' in y:assert x['correct']==y['correct'], (name,k,x['id'])
                    if 'bad_loss' in y:diffs.append(abs(x['bad_loss']-y['bad_loss'])/x['bad_tokens'])
                errors[k]=max(diffs);assert errors[k]<=.002,(name,k,errors[k])
            result['comparisons'][name]=errors
        finally:h.close()
    # Prefix sensitivity is descriptive and never changes the legacy replication convention.
    original_eos=be.eos
    if be.tok.bos_token_id is not None:
        sensitivity={}
        for name in ['H_none','A_none','A_A_damaged']:
            h=Sparse(blocks,zero if name=='H_none' else A,zero) if name.endswith('_none') else load_state(blocks,zero,folder/f'{name}.pt')
            try:
                sub={'primary':sets['primary'][:32]}
                be.eos=original_eos;e=evaluate(be,sub,2)['primary']['loss']
                be.eos=be.tok.bos_token_id;b=evaluate(be,sub,2)['primary']['loss']
                sensitivity[name]={'EOS':e,'BOS':b}
            finally:be.eos=original_eos;h.close()
        result['prefix_sensitivity_32_rows']=sensitivity
    result['status']='passed'
    write_json(root/'validation'/model/f'{seed}.json',result)


class Followup:
    """Each arm commits independently; a training checkpoint survives every 10 steps."""
    def __init__(self,folder,a,ctx,info,batches):
        self.folder=folder;folder.mkdir(parents=True,exist_ok=True)
        self.a=a;self.m,self.blocks,self.be,self.A,self.B,self.mag,self.cal,self.train,self.sets,self.prov,self.score=ctx
        self.zero=torch.zeros_like(self.A);self.batches=batches;self.primary={'primary':self.sets['primary']}
        self.backbone_sha256=info.get('backbone_sha256')
        self.path=folder/'manifest.json'
        # Different GPU or library versions require a fresh run directory, not silent mixing.
        if self.path.exists():assert json.loads(self.path.read_text())==info,'Follow-up provenance changed'
        else:write_json(self.path,info)

    def arm(self,name,lesion,mask,fit=False,state_path=None):
        p=self.folder/f'{name}.json';ck=self.folder/f'{name}.pt';partial=self.folder/f'{name}.training.pt'
        specification={'lesion':digest(lesion.cpu().tolist()),'mask':digest(mask.cpu().tolist()),'fit':fit,
                       'transfer_sha256':sha(state_path) if state_path else None}
        if p.exists():
            assert json.loads(p.read_text())['specification']==specification
            if fit:assert ck.exists()
            return
        print('START',name,flush=True)
        h=Sparse(self.blocks,lesion,mask);h.audit=True;losses=[]
        try:
            if state_path:
                st=torch.load(state_path,map_location='cpu',weights_only=True)
                assert torch.equal(st['mask'],mask.cpu());h.load_state_dict(st['adapters'])
            if fit:
                opt=torch.optim.Adam(h.parameters(),lr=self.a.lr);start=0
                if partial.exists():
                    st=torch.load(partial,map_location=lesion.device,weights_only=True)
                    assert st['specification']==specification
                    h.load_state_dict(st['adapters']);opt.load_state_dict(st['optimizer']);start=st['step'];losses=st['losses']
                for i,ch in enumerate(tqdm(self.batches[start:],initial=start,total=len(self.batches),desc=name),start+1):
                    opt.zero_grad(set_to_none=True);n,t=self.be.loss(ch);loss=n.sum()/t.sum();assert torch.isfinite(loss)
                    loss.backward();opt.step();losses.append(float(loss.detach()))
                    if i%10==0 or i==len(self.batches):
                        atomic_torch_save({'step':i,'losses':losses,'adapters':h.state_dict(),'optimizer':opt.state_dict(),'specification':specification},partial)
                atomic_torch_save({'mask':mask.cpu(),'lesion':lesion.cpu(),'adapters':h.state_dict()},ck)
            metrics=evaluate(self.be,self.primary,2)
            assert not any(p.grad is not None for p in self.m.parameters())
            write_json(p,{'status':'completed','specification':specification,'metrics':metrics,'train_losses':losses,'scalars':2*int(mask.sum()),'lesioned':int(lesion.sum()),'evaluation_origin':{'kind':'new_evaluation','gpu':self.prov.get('gpu'),'torch':self.prov.get('torch')}})
            partial.unlink(missing_ok=True)
            print('DONE',name,metrics['primary']['loss'],flush=True)
        finally:h.close()

    def ranking(self,name,A,B):
        common=~(A|B);p=self.folder/f'{name}.ranking.pt'
        if p.exists():
            st=torch.load(p,map_location=A.device,weights_only=True)
            assert torch.equal(st['A'],A) and torch.equal(st['B'],B)
            return common,st['scores']
        scores={}
        for label,lesion in [('A',A),('B',B)]:
            print('RANK',name,label,flush=True)
            g,_=grad(self.blocks,lesion,common,self.be,self.cal,2);scores[label]=g.norm(dim=-1)
        atomic_torch_save({'A':A.cpu(),'B':B.cpu(),'scores':{k:v.cpu() for k,v in scores.items()}},p)
        return common,scores

    def reuse(self, name, lesion, mask, folder, arm_name, state_path=None):
        """Import the exact recorded primary evaluation; never fit or infer this arm again."""
        path=folder/'results.json'
        record=json.loads(path.read_text())
        assert record['status']=='completed'
        assert record['data_hashes']['primary']==digest(self.sets['primary'])
        assert record['backbone_sha256']==self.backbone_sha256
        row=record['arms'][arm_name]
        assert row['allocated_trainable']==2*int(mask.sum())
        if state_path is not None:
            state=torch.load(state_path,map_location='cpu',weights_only=True)
            assert torch.equal(state['mask'],mask.cpu()) and torch.equal(state['lesion'],lesion.cpu())
            assert not state.get('gain_only',False) and state.get('lora') is None
        specification={'lesion':digest(lesion.cpu().tolist()),'mask':digest(mask.cpu().tolist()),'fit':False,
                       'transfer_sha256':sha(state_path) if state_path else None}
        p=self.folder/f'{name}.json'
        if p.exists():
            assert json.loads(p.read_text())['specification']==specification
            return
        write_json(p,{'status':'completed','specification':specification,
            'metrics':{'primary':row['metrics']['primary']},'train_losses':[],
            'scalars':row['allocated_trainable'],'lesioned':int(lesion.sum()),
            'evaluation_origin':{'kind':'reused_completed_evaluation','source':str(path),
                'arm':arm_name,'source_sha256':sha(path),'gpu':record['provenance']['gpu'],
                'torch':record['provenance']['torch']}})
        print('REUSE',name,'from',arm_name,flush=True)

    def transfer(self,folder):
        for label,lesion in [('A',self.A),('B',self.B)]:
            for method in ['damaged','dgr']:
                name=f'{label}_{label}_{method}';p=folder/f'{name}.pt'
                st=torch.load(p,map_location='cpu',weights_only=True);mask=st['mask'].to(self.zero.device)
                assert torch.equal(st['lesion'],lesion.cpu())
                self.reuse(f'transfer_{name}_D',lesion,mask,folder,name,state_path=p)
                self.arm(f'transfer_{name}_H',self.zero,mask,state_path=p)
        self.reuse('H_none',self.zero,self.zero,folder,'H_none')
        self.reuse('target_100_A_none',self.A,self.zero,folder,'A_none')
        self.reuse('target_100_B_none',self.B,self.zero,folder,'B_none')

    def sweeps(self,archive):
        # The 184-scalar and dense reference arms come from the original saved fits.
        for frac in FRACTIONS:
            tag=f'target_{round(frac*10000):03d}'
            A,B=sample_lesions(self.score,frac,self.a.seed)
            if frac==.01:
                rank=torch.load(archive/'ranking.pt',map_location=A.device,weights_only=True)
                assert torch.equal(rank['A'],A) and torch.equal(rank['B'],B)
                common=~(A|B);scores={'A':rank['DA'].norm(dim=-1),'B':rank['DB'].norm(dim=-1)}
            else:common,scores=self.ranking(tag,A,B)
            for label,lesion in [('A',A),('B',B)]:
                if frac==.01:self.reuse(f'{tag}_{label}_none',lesion,self.zero,archive,f'{label}_none')
                else:self.arm(f'{tag}_{label}_none',lesion,self.zero)
                for budget in (BUDGETS if frac==.01 else [184]):
                    mask=select(scores[label],common,allocate(common,budget//2))
                    if frac==.01 and budget==184:
                        p=archive/f'{label}_{label}_damaged.pt'
                        self.reuse(f'{tag}_{label}_b{budget}',lesion,mask,archive,f'{label}_{label}_damaged',state_path=p)
                    else:self.arm(f'{tag}_{label}_b{budget}',lesion,mask,fit=True)
                if frac==.01:
                    p=archive/f'{label}_dense.pt'
                    self.reuse(f'{tag}_{label}_dense',lesion,common,archive,f'{label}_dense',state_path=p)
        # Uniform, disjoint random lesion pair with EXACT targeted layer counts.
        rng=torch.Generator().manual_seed(self.a.seed+40019)
        A=torch.zeros_like(self.A);B=torch.zeros_like(self.B)
        for i,k in enumerate(self.A.sum(1).tolist()):
            ix=torch.randperm(A.shape[1],generator=rng)[:2*k].to(A.device)
            A[i,ix[:k]]=True;B[i,ix[k:]]=True
        assert not (A&B).any() and torch.equal(A.sum(1),self.A.sum(1)) and torch.equal(B.sum(1),self.B.sum(1))
        common,scores=self.ranking('random_100',A,B)
        for label,lesion in [('A',A),('B',B)]:
            self.arm(f'random_100_{label}_none',lesion,self.zero)
            self.arm(f'random_100_{label}_b184',lesion,select(scores[label],common,allocate(common,92)),fit=True)
            for j in range(3):
                self.arm(f'random_100_{label}_random{j}',lesion,rnd(common,allocate(common,92),self.a.seed+100+j),fit=True)


def current_validation(path):
    if not path.exists():return False
    import transformers,datasets
    old=json.loads(path.read_text());v=old['info']['provenance']
    sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    return (old['status']=='passed' and old['info']['source_sha256']==sources and
        (v['torch'],v['transformers'],v['datasets'],v['gpu'])==(torch.__version__,transformers.__version__,datasets.__version__,torch.cuda.get_device_name(0)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--originals',type=Path,required=True)
    p.add_argument('--phase',choices=['audit','validate','gemma','transfer','sweeps','all'],required=True)
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS));p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    u=p.parse_args();root=u.root;root.mkdir(parents=True,exist_ok=True)
    if u.phase=='audit':import_archives(root,u.originals);return
    assert (root/'archive_audit.json').exists(),'Run archive audit first'
    assert torch.cuda.is_available()
    for model in u.models:
        if u.phase in ('gemma','sweeps') and model!=('gemma' if u.phase=='gemma' else 'gpt2'):continue
        for seed in u.seeds:
            folder=original(root,model,seed);archived=(folder/'results.json').exists()
            cached=root/'validation'/model/f'{seed}.json';gate_path=root/'validation'/model/'101.json'
            marker=root/'one_pass_v1_2'/model/f'{seed}.json'
            if u.phase=='validate' and (not archived or current_validation(cached)):continue
            if u.phase=='gemma' and seed==101:continue
            if u.phase=='all' and marker.exists() and current_validation(gate_path) and (not archived or current_validation(cached)):
                previous=json.loads(marker.read_text())
                assert previous['status']=='completed' and previous['runner_sha256']==sha(Path(__file__))
                print('Already complete',model,seed,flush=True);continue
            if u.phase not in ('validate','all') or (u.phase=='all' and seed!=101):
                assert current_validation(gate_path),f'Validate {model} seed 101 in this environment first'
            a,ctx,info,batches=setup(root,u.repo,model,seed)
            m,blocks,be,A,B,mag,cal,train,sets,prov,score=ctx
            if u.phase in ('validate','all') and archived and not current_validation(cached):replay(root,model,seed,ctx,info)
            if u.phase!='validate':
                assert current_validation(gate_path),f'Validation gate missing: {model}/101'
                gate=json.loads(gate_path.read_text())
                for key in ('model_revision','dataset_revisions','weight_dtype','source_hashes','torch','transformers','datasets','gpu'):
                    assert gate['info']['provenance'][key]==prov[key],f'Validation environment mismatch: {key}'
                for key in ('primary','blimp','lambada'):
                    assert info['data_hashes'][key]==gate['info']['data_hashes'][key]
                assert info['backbone_sha256']==gate['info']['backbone_sha256']
                if archived:assert current_validation(cached),f'Validate {model}/{seed} first'
                else:folder=Path(a.out)
                if u.phase in ('gemma','all') and model=='gemma' and not archived:
                    done=folder/'results.json'
                    if not done.exists() or json.loads(done.read_text())['status']!='completed':
                        verify_scoring(be,sets)
                        run(m,blocks,be,A,B,mag,cal,train,sets,a,prov)
                    else:print('Already complete replication',model,seed,flush=True)
                if u.phase in ('transfer','sweeps','all'):
                    record=json.loads((folder/'results.json').read_text())
                    assert record['status']=='completed' and len(record['arms'])==32 and len(record['mechanisms'])==2
                    for key in ('data_hashes','batch_hash','lesion_hashes','backbone_sha256'):
                        assert record[key]==info[key],f'Completed record mismatch: {key}'
                    f=Followup(root/'followup'/model/str(seed),a,ctx,info,batches)
                    if u.phase in ('transfer','all'):f.transfer(folder)
                    if model=='gpt2' and u.phase in ('sweeps','all'):f.sweeps(folder)
                    assert fingerprint(m)==info['backbone_sha256'],'Backbone changed'
                    del f
                if u.phase=='all':write_json(marker,{'status':'completed','runner_sha256':sha(Path(__file__))})
            # functools.lru_cache otherwise retains the tokenizer backend and its model.
            be.ids.cache_clear()
            del ctx,m,blocks,be,A,B,mag,cal,train,sets,prov,score
            torch.cuda.empty_cache()

if __name__=='__main__':main()
