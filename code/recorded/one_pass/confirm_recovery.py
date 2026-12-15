"""Locked confirmatory paired lesion recovery. Separate from exploratory runner."""
import argparse, hashlib, json, random, time, os
from pathlib import Path
import torch
from torch import nn
from tqdm.auto import tqdm
import torch.nn.functional as F
from gpt2_experiment import chunks, digest

class Sparse(nn.Module):
    def __init__(self, blocks, lesion, mask, gain_only=False):
        super().__init__(); self.gain_only=gain_only; self.lesion=lesion.bool(); self.mask=mask.bool(); assert not (self.lesion&self.mask).any()
        self.ix=[x.nonzero().flatten() for x in self.mask]; self.g=nn.ParameterList([nn.Parameter(torch.zeros(len(x),device=lesion.device)) for x in self.ix]); self.b=nn.ParameterList([nn.Parameter(torch.zeros_like(x),requires_grad=not gain_only) for x in self.g]); self.handles=[];self.on=True;self.extra=None;self.capture=False;self.saved={};self.patch={};self.audit=False
        for i,block in enumerate(blocks):
            def hook(mod,inp,out,i=i):
                x=out[0] if isinstance(out,tuple) else out; ix=self.ix[i]
                if self.on and len(ix):x=x.index_copy(-1,ix,x.index_select(-1,ix)*(1+self.g[i])+self.b[i])
                if i in self.patch:
                    pi,pv=self.patch[i];x=x.index_copy(-1,pi,pv)
                x=x.masked_fill(self.lesion[i] if self.extra is None else self.lesion[i]|self.extra[i],0)
                if self.audit:assert torch.count_nonzero(x[...,self.lesion[i]]).item()==0
                if self.capture:self.saved[i]=x.detach().clone()
                return (x,*out[1:]) if isinstance(out,tuple) else x
            self.handles.append(block.register_forward_hook(hook))
    def close(self):
        for h in self.handles:h.remove()
    def grad(self):
        o=torch.zeros((*self.mask.shape,2),device=self.mask.device)
        for i,ix in enumerate(self.ix):
            for j,p in enumerate((self.g[i],self.b[i])):
                if p.grad is not None:o[i,ix,j]=p.grad
        return o

def select(score,allowed,counts):
    out=torch.zeros_like(allowed)
    for i,k in enumerate(counts):
        assert k<=int(allowed[i].sum()) and torch.isfinite(score[i][allowed[i]]).all()
        out[i,score[i].masked_fill(~allowed[i],-torch.inf).argsort(descending=True,stable=True)[:k]]=True
    return out

def allocate(allowed,k):
    cap=allowed.sum(1).tolist(); counts=[0]*len(cap);assert 0<k<=sum(cap)
    for _ in range(k):counts[min((i for i in range(len(cap)) if counts[i]<cap[i]),key=lambda i:(counts[i],i))]+=1
    return counts

def rnd(allowed,counts,seed):return select(torch.rand(allowed.shape,generator=torch.Generator().manual_seed(seed)).to(allowed.device),allowed,counts)

def grad(blocks,lesion,mask,be,cal,batch):
    h=Sparse(blocks,lesion,mask);start=time.perf_counter()
    try:
        total=be.count(cal)
        for ch in chunks(cal,batch):(be.loss(ch)[0].sum()/total).backward()
        g=h.grad();assert torch.isfinite(g).all();return g,time.perf_counter()-start
    finally:h.close()

@torch.no_grad()
def evaluate(be,sets,batch):
    out={}
    for name,ds in sets.items():
        rows=[r for ch in tqdm(list(chunks(ds,batch)),desc=f'Eval {name}',leave=False) for r in be.rows(ch,name)]; n=sum(r['tokens'] for r in rows);v={'loss':sum(r['loss'] for r in rows)/n,'tokens':n,'rows':rows}
        for key in ('correct','normalized_correct'):
            if key in rows[0]:v[key]=sum(r[key] for r in rows)/len(rows)
        out[name]=v
    return out

def fingerprint(m):
    s=hashlib.sha256()
    for k,v in m.state_dict().items():s.update(k.encode());s.update(v.detach().cpu().contiguous().numpy().tobytes())
    return s.hexdigest()

def sample_lesions(score,fraction,seed):
    """Sample two disjoint targeted lesions from top-ranked per-layer pools.
    Layer allocations fixed by the original top-k ranking, sampling independent by shard.
    """
    k=max(1,int(score.numel()*fraction)); top=torch.zeros_like(score,dtype=torch.bool)
    top.view(-1)[score.flatten().argsort(descending=True,stable=True)[:k]]=True
    A=torch.zeros_like(top);B=torch.zeros_like(top);g=torch.Generator().manual_seed(seed+90173)
    for i,c in enumerate(top.sum(1).tolist()):
        if not c:continue
        if 2*c>score.shape[1]:raise ValueError('Too concentrated for disjoint lesions')
        pool=score[i].argsort(descending=True,stable=True)[:min(score.shape[1],4*c)]
        idx=torch.randperm(len(pool),generator=g)[:2*c].to(pool.device);pick=pool[idx]
        A[i,pick[:c]]=True;B[i,pick[c:]]=True
    return A,B

def output_projection(mlp):
    # GPT-2, GPT-NeoX, and Gemma decoder MLP output projections.
    for name in ('c_proj','dense_4h_to_h','down_proj'):
        proj=getattr(mlp,name,None)
        if proj is not None:return proj
    raise TypeError('Unsupported MLP output projection: '+type(mlp).__name__)

class LoRAProjection(nn.Module):
    """Rank-one additive low-rank update to one existing MLP output projection."""
    def __init__(self,proj,seed):
        super().__init__(); w=proj.weight
        # HF GPT-2 Conv1D uses [input, output], torch Linear uses [output, input].
        din,dout=(w.shape[1],w.shape[0]) if isinstance(proj,nn.Linear) else tuple(w.shape)
        self.u=nn.Parameter(torch.empty(din,device=w.device,dtype=w.dtype));self.v=nn.Parameter(torch.zeros(dout,device=w.device,dtype=w.dtype))
        rng=torch.Generator().manual_seed(seed); self.u.data.copy_((torch.rand(din,generator=rng)*2-1).to(w.device)/din**.5)
        self.handle=proj.register_forward_hook(lambda mod,inp,out:out+(inp[0]@self.u).unsqueeze(-1)*self.v)
    def close(self):self.handle.remove()

class BatchDone(Exception): pass

def atomic_torch_save(obj,path):
    tmp=path.with_suffix(path.suffix+".tmp");torch.save(obj,tmp);tmp.replace(path)

def run(m,blocks,be,A,B,mag,cal,train,sets,a,prov):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);m.eval()
    for p in m.parameters():p.requires_grad_(False);p.grad=None
    fp=fingerprint(m);zero=torch.zeros_like(A);common=~(A|B);assert not (A&B).any() and torch.equal(A.sum(1),B.sum(1));counts=allocate(common,a.budget)
    rng=random.Random(a.seed+11);batches=[rng.sample(train,min(a.batch,len(train))) for _ in range(a.steps)]
    r={'status':'running','config':vars(a),'provenance':{**prov,'core_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},'layer_counts':counts,'lesion_counts':A.sum(1).tolist(),'batch_hash':digest(batches),'data_hashes':{k:digest(v) for k,v in {'cal':cal,'train':train,**sets}.items()},'arms':{},'mechanisms':{},'lesion_hashes':{'A':digest(A.cpu().tolist()),'B':digest(B.cpu().tolist())}}
    r['completed_arms']=[];r['mechanism_progress']={};r['initial_backbone_sha256']=fp
    eval_batch=getattr(a,'eval_batch',None) or a.batch
    limit=int(os.environ.get('NR_MAX_NEW_ARMS','0'));assert limit>=0
    new_arms=0
    if (out/'results.json').exists():
        old=json.loads((out/'results.json').read_text())
        for k in ('config','layer_counts','lesion_counts','batch_hash','data_hashes','lesion_hashes','initial_backbone_sha256'):
            assert old[k]==r[k],f'Resume mismatch: {k}'
        for k in ('model_revision','dataset_revisions','source_hashes','torch','transformers','datasets','gpu','weight_dtype','stimuli_hash','localizer_commit'):
            assert old['provenance'].get(k)==r['provenance'].get(k),f'Resume provenance mismatch: {k}'
        r=old
        if r['status']=='completed':return r
        print('Resuming',len(r['completed_arms']),'completed arms',flush=True)
    r['status']='running';r.pop('error',None)
    def save():
        p=out/'results.tmp';p.write_text(json.dumps(r,allow_nan=False,indent=2));p.replace(out/'results.json')
    def arm(name,lesion,mask,fit=False,mech=False,gain_only=False,lora=False):
        nonlocal new_arms
        if name in r['completed_arms']:return
        if limit and new_arms>=limit:raise BatchDone()
        print('START',name,flush=True)
        h=Sparse(blocks,lesion,mask,gain_only=gain_only); extra=None
        if lora:
            i=int(lesion.sum(1).argmax());mlp=blocks[i].mlp;proj=output_projection(mlp)
            extra=LoRAProjection(proj,a.seed+173);r.setdefault("lora_layers",{})[name]=i
        params=[p for p in h.parameters() if p.requires_grad]+(list(extra.parameters()) if extra is not None else []);h.audit=True;start=time.perf_counter();losses=[]
        try:
            ck=out/f'{name}.pt'
            if name in r['arms']:
                row=r['arms'][name]
                if fit:
                    state=torch.load(ck,map_location='cpu',weights_only=True)
                    assert torch.equal(state['lesion'],lesion.cpu()) and torch.equal(state['mask'],mask.cpu())
                    h.load_state_dict(state['adapters'])
                    if extra is not None:extra.load_state_dict(state['lora'])
                print('RESUME saved evaluation',name,flush=True)
            else:
                if fit:
                    opt=torch.optim.Adam(params,lr=a.lr)
                    progress_path=out/f'{name}.training.pt'
                    first=0
                    if progress_path.exists():
                        st=torch.load(progress_path,map_location=A.device,weights_only=True)
                        h.load_state_dict(st['adapters']);opt.load_state_dict(st['optimizer'])
                        if extra is not None:extra.load_state_dict(st['lora'])
                        first=st['step'];losses=st['losses']
                    for step,ch in enumerate(tqdm(batches[first:],initial=first,total=len(batches),desc=f"Train {name}",leave=False),first+1):
                        opt.zero_grad(set_to_none=True);n,t=be.loss(ch);loss=n.sum()/t.sum();assert torch.isfinite(loss);loss.backward();opt.step();losses.append(float(loss.detach()))
                        if step%10==0 or step==len(batches):
                            atomic_torch_save({'step':step,'losses':losses,'adapters':h.state_dict(),'optimizer':opt.state_dict(),'lora':extra.state_dict() if extra is not None else None},progress_path)
                            print(f"TRAIN {name} {step}/{len(batches)}",flush=True)
                print("EVALUATING",name,flush=True)
                elapsed=time.perf_counter()-start; row={'metrics':evaluate(be,sets,eval_batch),'allocated_trainable':sum(p.numel() for p in params),'train_losses':losses,'train_seconds':elapsed};assert lora or row['allocated_trainable']==(1 if gain_only else 2)*int(mask.sum());assert not any(p.grad is not None for p in m.parameters())
                if fit:
                    atomic_torch_save({'lesion':lesion.cpu(),'mask':mask.cpu(),'adapters':h.state_dict(),'gain_only':gain_only,'lora':extra.state_dict() if extra is not None else None},ck)
                    with torch.no_grad():
                        probe=sets['primary'][:min(a.batch,4)];pred=be.loss(probe)[0].clone();state=torch.load(ck,map_location='cpu',weights_only=True);assert torch.equal(state['lesion'],lesion.cpu()) and torch.equal(state['mask'],mask.cpu())
                        for p in params:p.zero_()
                        if extra is not None:extra.load_state_dict(state['lora'])
                        h.load_state_dict(state['adapters']);torch.testing.assert_close(pred,be.loss(probe)[0],rtol=1e-5,atol=1e-6)
                r['arms'][name]=row;save();(out/f'{name}.training.pt').unlink(missing_ok=True);print('EVALUATED',name,round(row['metrics']['primary']['loss'],5),flush=True)
            if mech and name not in r['mechanisms']:
                sub={'primary':sets['primary']}
                progress=r['mechanism_progress'].get(name)
                if progress is None:
                    print('MECHANISM controls',name,flush=True)
                    h.on=False;off=evaluate(be,sub,eval_batch)['primary'];h.on=True
                    base=r['arms'][name[0]+'_none']['metrics']['primary']['loss'];assert abs(off['loss']-base)<1e-5
                    q={'adapter_off_loss':off['loss'],'adapter_off_error':abs(off['loss']-base)}
                    for label,ex in [('selected',mask),('control',rnd(common&~mask,counts,a.seed+700) if all(int((common&~mask)[i].sum())>=c for i,c in enumerate(counts)) else None)]:
                        if ex is None:continue
                        h.extra=ex;h.on=True;on=evaluate(be,sub,eval_batch)['primary']['loss'];h.on=False;off2=evaluate(be,sub,eval_batch)['primary']['loss'];h.extra=None;h.on=True
                        q[label]={'repaired_relesion':on,'unadapted_relesion':off2,'interaction':(on-row['metrics']['primary']['loss'])-(off2-off['loss'])}
                    progress={'controls':q,'next_chunk':0,'sums':{str(i):[0.]*5 for i,ix in enumerate(h.ix) if len(ix)},'tokens':0}
                    r['mechanism_progress'][name]=progress;save()
                ctrlmask=rnd(common&~mask,counts,a.seed+800)
                pieces=list(chunks(sets['primary'][:32],a.batch))
                # Same five interventions per layer; reuse identical unpatched repaired/damaged forwards across layers.
                with torch.no_grad():
                    for j,ch in enumerate(pieces):
                        if j<progress['next_chunk']:continue
                        h.on=True;h.capture=True;v,t=be.loss(ch);repaired=h.saved.copy();h.saved.clear();h.on=False
                        u,_=be.loss(ch);damaged=h.saved.copy();h.capture=False;h.saved.clear()
                        chunk_sums={}
                        for i,ix in enumerate(h.ix):
                            if not len(ix):continue
                            ctrl=ctrlmask[i].nonzero().flatten();surv=(~lesion[i]).nonzero().flatten()
                            full=repaired[i];donor=full.index_select(-1,ix);unselected=full.index_select(-1,ctrl);dam=damaged[i]
                            h.patch={i:(ix,donor)};w,_=be.loss(ch)
                            h.patch={i:(ctrl,unselected)};z,_=be.loss(ch)
                            patched=dam.index_copy(-1,ix,donor).index_select(-1,surv);d=dam.index_select(-1,surv)
                            dm=d.mean(-1,keepdim=True);pm=patched.mean(-1,keepdim=True)
                            ds=d.std(-1,unbiased=False,keepdim=True);ps=patched.std(-1,unbiased=False,keepdim=True)
                            moments=(d-dm)*(ps/ds.clamp_min(1e-8))+pm
                            h.patch={i:(surv,moments)};m0,_=be.loss(ch);h.patch={}
                            chunk_sums[str(i)]=[float(value.sum()) for value in (v,u,w,z,m0)]
                        h.on=True;del repaired,damaged
                        updated={**progress,'sums':{k:[x+y for x,y in zip(progress['sums'][k],vals)] for k,vals in chunk_sums.items()},'tokens':progress['tokens']+int(t.sum()),'next_chunk':j+1}
                        r['mechanism_progress'][name]=updated;progress=updated;save()
                        print(f'MECHANISM {name} patch batch {j+1}/{len(pieces)}',flush=True)
                q=progress['controls'];q['patch']=[];nt=progress['tokens']
                for i,ix in enumerate(h.ix):
                    if not len(ix):continue
                    sums=progress['sums'][str(i)];q['patch'].append(dict(layer=i,repaired=sums[0]/nt,damaged=sums[1]/nt,patched=sums[2]/nt,unselected_patch=sums[3]/nt,moment_matched=sums[4]/nt,tokens=nt))
                r['mechanisms'][name]=q;del r['mechanism_progress'][name];save()
            r['completed_arms'].append(name);new_arms+=1;save()
            print(name,round(row['metrics']['primary']['loss'],5),flush=True)
        finally:
            if extra is not None:extra.close()
            h.close()
    save()
    try:
        with torch.no_grad():
            probe=sets['primary'][:min(a.batch,4)];plain=be.loss(probe)[0];test_hook=Sparse(blocks,zero,zero)
            try:torch.testing.assert_close(plain,be.loss(probe)[0],rtol=1e-5,atol=1e-6)
            finally:test_hook.close()
        rankpath=out/'ranking.pt'
        if r.get('ranking_complete'):
            rank=torch.load(rankpath,map_location=A.device,weights_only=True)
            assert torch.equal(rank['A'],A) and torch.equal(rank['B'],B)
            H,DA,DB=rank['H'],rank['DA'],rank['DB'];mag=rank['mag'];masks=rank['masks']
            scores={'healthy':H.norm(dim=-1),'magnitude':mag,'A_damaged':DA.norm(dim=-1),'B_damaged':DB.norm(dim=-1),'A_dgr':(DA-H).norm(dim=-1),'B_dgr':(DB-H).norm(dim=-1)}
            print('Reused saved ranking',flush=True)
        else:
            H,ht=grad(blocks,zero,common,be,cal,a.batch);DA,at=grad(blocks,A,common,be,cal,a.batch);DB,bt=grad(blocks,B,common,be,cal,a.batch)
            scores={'healthy':H.norm(dim=-1),'magnitude':mag,'A_damaged':DA.norm(dim=-1),'B_damaged':DB.norm(dim=-1),'A_dgr':(DA-H).norm(dim=-1),'B_dgr':(DB-H).norm(dim=-1)}
            masks={n:select(s,common,counts) for n,s in scores.items()};masks.update({f'random{j}':rnd(common,counts,a.seed+100+j) for j in range(a.random_controls)})
            r['gradient_norms']={'healthy':float(H.norm()),'A':float(DA.norm()),'B':float(DB.norm())};r['ranking_seconds']={'healthy':ht,'A':at,'B':bt};r['overlap']={f'{x}:{y}':int((masks[x]&masks[y]).sum())/a.budget for x in scores for y in scores if x<y}
            atomic_torch_save({'A':A.cpu(),'B':B.cpu(),'masks':{n:x.cpu() for n,x in masks.items()},'H':H.cpu(),'DA':DA.cpu(),'DB':DB.cpu(),'mag':mag.cpu()},out/'ranking.pt')
            r['ranking_complete']=True;save()
        arm('H_none',zero,zero);arm('A_none',A,zero);arm('B_none',B,zero)
        for key,lesion in [('A',A),('B',B)]:
            other='B' if key=='A' else 'A'
            for n in ['healthy','magnitude',key+'_damaged',key+'_dgr',other+'_dgr',other+'_damaged']+[f'random{j}' for j in range(a.random_controls)]:arm(key+'_'+n,lesion,masks[n],True,not a.no_mechanism and n==key+'_dgr')
            arm(key+'_dense',lesion,common,True)
            gainmask=select(scores[key+'_damaged'],common,allocate(common,2*a.budget))
            arm(key+'_gain_only',lesion,gainmask,True,gain_only=True)
            if a.kind=='pretrained':arm(key+'_lora_rank1',lesion,zero,True,lora=True)
        for n in ['A_dgr','B_dgr','A_damaged','B_damaged','healthy']:arm('H_'+n,zero,masks[n],True)
        assert fingerprint(m)==fp;r['backbone_sha256']=fp;r['status']='completed';save()
    except BatchDone:r['status']='paused';save();print('BATCH COMPLETE:',len(r['completed_arms']),'arms',flush=True)
    except BaseException as e:r['status']='failed';r['error']=repr(e);save();raise
    return r

class Synthetic:
    def __init__(self,m):self.m=m
    def count(self,d):return len(d)
    def logits(self,d):return self.m(torch.tensor([r[0] for r in d])),torch.tensor([r[1] for r in d])
    def loss(self,d):
        l,y=self.logits(d);return F.cross_entropy(l,y,reduction='none'),torch.ones(len(d),dtype=torch.long)
    def rows(self,d,name):
        l,y=self.logits(d);return [dict(id=r[2],loss=float(v),tokens=1,correct=int(c)) for r,v,c in zip(d,F.cross_entropy(l,y,reduction='none'),l.argmax(-1)==y)]

def synthetic(a):
    import pilot
    torch.set_num_threads(1);torch.manual_seed(a.seed);m=pilot.Net();pilot.train(m,[pilot.data('train',i) for i in (0,1)],a.pretrain_steps,a.seed);m.eval()
    for p in m.parameters():p.requires_grad_(False)
    def data(s,t):
        x,y=pilot.data(s,t);return [(xx.tolist(),int(yy),f'{s}:{t}:{i}') for i,(xx,yy) in enumerate(zip(x,y))]
    be=Synthetic(m);loc=data('loc',0);zero=torch.zeros((pilot.L,pilot.D),dtype=torch.bool);g,_=grad(m.blocks,zero,~zero,be,loc,a.batch);score=-g[...,0];counts=allocate(~zero,max(1,int(zero.numel()*a.fraction)));A=select(score,~zero,counts);B=select(score,~A,counts)
    with torch.no_grad():mag=m(torch.tensor([r[0] for r in loc]),True)[1].abs().mean((0,2))
    return run(m,m.blocks,be,A,B,mag,data('cal',0),data('train',0),{'primary':data('test',0),'retention':data('test',1)},a,{'kind':'synthetic','lesion':'first-order gain gradient, uniform per layer'})

def parser():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['synthetic','pretrained'],default='synthetic');p.add_argument('--stage',choices=['dev','confirm'],default='dev');p.add_argument('--model',default='openai-community/gpt2');p.add_argument('--repo');p.add_argument('--revision-lock');p.add_argument('--device');p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--fraction',type=float,default=.01);p.add_argument('--budget',type=int,default=92);p.add_argument('--steps',type=int,default=40);p.add_argument('--batch',type=int,default=4);p.add_argument('--eval-batch',type=int,default=None);p.add_argument('--lr',type=float,default=.005);p.add_argument('--random-controls',type=int,default=3);p.add_argument('--no-mechanism',action='store_true');p.add_argument('--pretrain-steps',type=int,default=250);p.add_argument('--cal-examples',type=int,default=48);p.add_argument('--train-examples',type=int,default=192);p.add_argument('--eval-examples',type=int,default=128);p.add_argument('--pairs-per-config',type=int,default=4);p.add_argument('--retention-examples',type=int,default=64);p.add_argument('--max-len',type=int,default=256);return p
if __name__=='__main__':
    a=parser().parse_args()
    if a.kind=='synthetic':synthetic(a)
    else:
        from confirm_lm import pretrained
        pretrained(a)
