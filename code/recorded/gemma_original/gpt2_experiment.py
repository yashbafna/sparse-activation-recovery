"""Phase 2 exploratory GPT-2 recovery. No pretrained results implied by this file."""
import argparse, csv, hashlib, io, json, math, platform, random, subprocess, time, urllib.request, zipfile
from pathlib import PurePosixPath
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

class Interventions(nn.Module):
    """A persistent zero lesion and affine adapters on surviving block-output coordinates."""
    def __init__(self, layers, width, device):
        super().__init__(); shape=(layers,width)
        self.register_buffer('alive',torch.ones(shape,device=device))
        self.register_buffer('recruit',torch.zeros(shape,device=device))
        self.gain=nn.Parameter(torch.zeros(shape,device=device)); self.bias=nn.Parameter(torch.zeros(shape,device=device))
        self.handles=[]; self.record=False; self.saved={}; self.audit=False
    def attach(self, blocks):
        assert not self.handles
        for i,block in enumerate(blocks):
            def hook(_mod,_inp,out,i=i):
                x=out[0] if isinstance(out,tuple) else out
                x=(x*(1+self.gain[i]*self.recruit[i])+self.bias[i]*self.recruit[i])*self.alive[i]
                if self.audit:
                    assert torch.count_nonzero(x*(1-self.alive[i])).item()==0
                if self.record: self.saved[i]=x.detach()
                return (x,*out[1:]) if isinstance(out,tuple) else x
            self.handles.append(block.register_forward_hook(hook))
    def close(self):
        for h in self.handles:h.remove()
        self.handles=[]
    @torch.no_grad()
    def reset(self,alive,recruit=None):
        self.alive.copy_(alive);self.recruit.zero_()
        if recruit is not None:self.recruit.copy_(recruit*alive)
        self.gain.zero_();self.bias.zero_();self.zero_grad(set_to_none=True)


def topmask(score,n,allowed):
    assert int(allowed.sum())>=n and n>0
    s=score.detach().cpu(); allowed=allowed.cpu()
    if not torch.isfinite(s[allowed]).all(): raise ValueError('Nonfinite ranking scores')
    idx=s.masked_fill(~allowed,-torch.inf).flatten().topk(n).indices
    out=torch.zeros_like(s).flatten();out[idx]=1;return out.view_as(s).to(score.device)


def matched(mask,allowed,seed):
    g=torch.Generator().manual_seed(seed); out=torch.zeros_like(mask,device='cpu')
    for i in range(len(mask)):
        ix=allowed[i].cpu().nonzero().flatten(); n=int(mask[i].sum())
        if len(ix)<n:raise ValueError('Not enough units in a layer for matched control')
        out[i,ix[torch.randperm(len(ix),generator=g)[:n]]]=1
    return out.to(mask.device)


STIMULUS_URL = 'https://www.dropbox.com/sh/c9jhmsy4l9ly2xx/AACQ41zipSZFj9mFbDfJJ9c4a?dl=1'
STIMULUS_COLUMNS = {f'stim{i}' for i in range(2,15)}


def stimuli(repo):
    directory=Path(repo)/'stimuli/language'
    sets={'S':[],'N':[]}
    for path in sorted(directory.glob('*.csv')):
        with path.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            if not STIMULUS_COLUMNS.issubset(reader.fieldnames or []):
                continue
            for r in reader:
                if r['stim14'] in sets:
                    words=[r[f'stim{i}'] for i in range(2,14)]
                    if not all(w and w.strip() for w in words):raise ValueError(f'Malformed stimulus in {path}')
                    sets[r['stim14']].append(' '.join(w.lower() for w in words).strip())
    if min(map(len,sets.values()))<2:
        raise ValueError(f'No valid S/N stimuli in {directory}. Clone the authors repo and run its scripts/download_lang_stimuli.sh from the repo root, or rerun with --download-stimuli.')
    return sets


def extract_stimulus_archive(raw, directory):
    # Select only valid CSVs at the shallowest archive directory; exclude the old versions
    # and data directory removed by the authors' setup script. Never extract arbitrary paths.
    candidates={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            path=PurePosixPath(info.filename)
            if info.is_dir() or path.suffix.lower()!='.csv' or any(x in ('archive_previous_langloc_versions','data','__MACOSX','..') for x in path.parts):continue
            content=z.read(info)
            reader=csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
            if STIMULUS_COLUMNS.issubset(reader.fieldnames or []):
                candidates.setdefault(path.parent,[]).append((path.name,content))
    if not candidates:raise ValueError('Official archive contains no CSVs with the expected stimulus schema')
    depth=min(len(x.parts) for x in candidates)
    parents=[x for x in candidates if len(x.parts)==depth]
    if len(parents)!=1:raise ValueError(f'Ambiguous stimulus directories: {parents}')
    files=candidates[parents[0]]
    if len({name for name,_ in files})!=len(files):raise ValueError('Duplicate CSV filenames in archive')
    directory.mkdir(parents=True,exist_ok=True)
    for name,content in files:(directory/name).write_bytes(content)


def prepare_stimuli(repo, download=False):
    directory=Path(repo)/'stimuli/language'
    try:sets=stimuli(repo)
    except ValueError:
        if not download:raise
        if not (Path(repo)/'scripts/download_lang_stimuli.sh').is_file():raise ValueError('Clone the official repository first')
        print('Downloading official language-localizer archive from Dropbox...',flush=True)
        try:
            with urllib.request.urlopen(STIMULUS_URL,timeout=90) as response:raw=response.read()
            extract_stimulus_archive(raw,directory)
        except Exception as exc:raise RuntimeError('Official stimulus download/extraction failed. Check Dropbox access or run the upstream download script manually; do not substitute synthetic data.') from exc
        print('Stimulus archive SHA256:',hashlib.sha256(raw).hexdigest(),flush=True)
        sets=stimuli(repo)
    print('Validated stimuli:',{k:len(v) for k,v in sets.items()},flush=True)
    return sets


def device_auto():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def chunks(xs,n):
    for i in range(0,len(xs),n):yield xs[i:i+n]


def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def recovery(healthy, damaged, repaired):
    gap=healthy-damaged
    return (repaired-damaged)/gap if gap>0 else None


def token_losses(logits, ids, attention):
    valid=attention[:,1:].bool()
    losses=F.cross_entropy(logits[:,:-1].transpose(1,2),ids[:,1:],reduction='none')*valid
    return losses.sum(1),valid.sum(1)


def run(a,model,tok,sets,pairs,cal,train,retention,provenance,dev):
    """Core experiment; data/model injectable for offline integration testing."""
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    for p in model.parameters():p.requires_grad_(False)
    model.eval();model.config.use_cache=False
    blocks=model.transformer.h;iv=Interventions(len(blocks),model.config.n_embd,dev);iv.attach(blocks)
    ones=torch.ones_like(iv.alive);iv.reset(ones)
    result={'status':'running','config':vars(a),'provenance':provenance,'methods':{},'data_hashes':{k:digest(v) for k,v in dict(stimuli=sets,pairs=pairs,cal=cal,train=train,retention=retention).items()},'counts':{k:len(v) for k,v in dict(pairs=pairs,cal=cal,train=train,retention=retention).items()}}
    def save():
        tmp=out/'results.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out/'results.json')
    save()
    def encode(texts,max_len=128, prefix=True):
        # Prefix BOS/EOS to score first word; explicit right padding so EOS padding does not count.
        ids=[tok.encode(t,add_special_tokens=False) for t in texts]
        if prefix:ids=[[tok.eos_token_id]+x for x in ids]
        if any(len(x)<(2 if prefix else 1) for x in ids):raise ValueError('Empty token sequence')
        if prefix and any(len(x)>max_len for x in ids):raise ValueError('Unexpected long evaluation/training sequence; filter or increase --max-len')
        ids=[x[:max_len] for x in ids];width=max(map(len,ids));mask=[[1]*len(x)+[0]*(width-len(x)) for x in ids]
        ids=[x+[tok.eos_token_id]*(width-len(x)) for x in ids]
        return {'input_ids':torch.tensor(ids,device=dev),'attention_mask':torch.tensor(mask,device=dev)}
    @torch.no_grad()
    def localize(texts):
        acts=[];iv.record=True
        try:
            for ch in chunks(texts,a.batch):
                e=encode(ch,12,False);model.transformer(**e);last=e['attention_mask'].sum(1).cpu()-1;row=torch.arange(len(last))
                acts.append(torch.stack([iv.saved[i].cpu()[row,last].abs() for i in range(len(blocks))],1));iv.saved.clear()
        finally:iv.record=False;iv.saved.clear()
        return torch.cat(acts)
    def nlls(texts):
        e=encode(texts,a.max_len);logits=model(**e).logits
        return token_losses(logits,e['input_ids'],e['attention_mask'])
    def objective(texts):
        n,t=nlls(texts);return n.sum()/t.sum().clamp_min(1)
    @torch.no_grad()
    def evaluate(name):
        per=[];nll=ntok=0
        for ch in chunks(pairs,max(1,a.batch//2)):
            scores,counts=nlls([x for pair in ch for x in (pair['good'],pair['bad'])]);s=scores.cpu().reshape(-1,2).tolist();c=counts.cpu().reshape(-1,2).tolist()
            for pair,(g,b),(ng,nb) in zip(ch,s,c):per.append(dict(id=pair['id'],category=pair['category'],good_nll=g,bad_nll=b,good_tokens=ng,bad_tokens=nb,correct=int(g<b)))
        for ch in chunks(retention,a.batch):
            x,y=nlls(ch);nll+=float(x.sum());ntok+=int(y.sum())
        (out/f'{name}_items.json').write_text(json.dumps(per,indent=2,allow_nan=False))
        cats={c:sum(p['correct'] for p in per if p['category']==c)/sum(p['category']==c for p in per) for c in sorted({p['category'] for p in per})}
        return {'blimp_accuracy':sum(p['correct'] for p in per)/len(per),'blimp_by_category':cats,'heldout_text_nll':nll/ntok,'heldout_text_tokens':ntok}
    def report(name,row):print(name,json.dumps(row),flush=True);save()
    try:
        # Check no-op hooks match original output and save healthy evaluation.
        e=encode([pairs[0]['good']],a.max_len)
        with torch.no_grad():
            hooked=model(**e).logits.cpu();iv.close();plain=model(**e).logits.cpu();iv.attach(blocks)
        torch.testing.assert_close(hooked,plain,rtol=1e-5,atol=1e-5)
        pos=localize(sets['S']);neg=localize(sets['N'])
        score=((pos.mean(0)-neg.mean(0))/(pos.var(0)/len(pos)+neg.var(0)/len(neg)+1e-8).sqrt()).to(dev)
        k=max(1,math.floor(score.numel()*a.fraction));lesion=topmask(score,k,ones.bool());alive=1-lesion
        random_lesion=matched(lesion,alive.bool(),a.seed)
        torch.save({'score':score.cpu(),'lesion':lesion.cpu(),'random_lesion':random_lesion.cpu()},out/'lesion.pt')
        result['lesion_count']=k;result['lesion_by_layer']=lesion.sum(1).int().tolist();result['healthy']=evaluate('healthy');report('healthy',result['healthy'])
        iv.audit=True;iv.reset(1-random_lesion);result['random_lesion']=evaluate('random_lesion');report('random_lesion',result['random_lesion'])
        iv.reset(alive);result['target_lesion']=evaluate('target_lesion');report('target_lesion',result['target_lesion'])
        iv.reset(alive,alive);iv.audit=False
        # Token-weighted gradient across all calibration tokens; calibration separate from repair and evaluation.
        total_tokens=sum(len(tok.encode(t,add_special_tokens=False)) for t in cal)
        for ch in chunks(cal,a.batch): (nlls(ch)[0].sum()/total_tokens).backward()
        rank=(iv.gain.grad.square()+iv.bias.grad.square()).sqrt();recruit=topmask(rank,k,alive.bool())
        torch.save({'rank':rank.detach().cpu(),'recruit':recruit.cpu()},out/'recruitment.pt')
        masks=[('targeted',recruit)]+[(f'random_{j}',matched(recruit,alive.bool(),a.seed+100+j)) for j in range(a.random_controls)]+[('dense',alive)]
        g=random.Random(a.seed+2);batches=[g.sample(train,min(a.batch,len(train))) for _ in range(a.steps)]
        result['training_batch_hash']=digest(batches);save()
        for name,mask in masks:
            iv.reset(alive,mask);opt=torch.optim.Adam([iv.gain,iv.bias],lr=a.lr);losses=[];start=time.perf_counter()
            for i,ch in enumerate(batches):
                opt.zero_grad(set_to_none=True);loss=objective(ch)
                if not torch.isfinite(loss):raise ValueError(f'Nonfinite loss {name} step {i}')
                loss.backward();opt.step();losses.append(float(loss.detach()))
                if (i+1)%10==0:print(f'{name} step {i+1}/{len(batches)} loss={losses[-1]:.4f}',flush=True)
            if dev.type=='cuda':torch.cuda.synchronize()
            if dev.type=='mps':torch.mps.synchronize()
            elapsed=time.perf_counter()-start
            assert torch.equal(iv.alive,alive);assert torch.count_nonzero(iv.gain.detach()*(1-mask))==0;assert torch.count_nonzero(iv.bias.detach()*(1-mask))==0
            assert not any(p.grad is not None for p in model.parameters())
            iv.audit=True;row=evaluate(name);iv.audit=False
            row.update(effective_trainable=2*int(mask.sum()),allocated_adapter_parameters=2*mask.numel(),train_seconds=elapsed,losses=losses,recovered_fraction=recovery(result['healthy']['blimp_accuracy'],result['target_lesion']['blimp_accuracy'],row['blimp_accuracy']))
            state={k:v.detach().cpu() for k,v in iv.state_dict().items()};checkpoint=out/f'{name}_intervention.pt';torch.save(state,checkpoint)
            # Check reload recreates predictions exactly within tolerance.
            with torch.no_grad():
                before=model(**e).logits.cpu();iv.reset(alive);iv.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));after=model(**e).logits.cpu()
                torch.testing.assert_close(before,after,rtol=1e-5,atol=1e-5)
            result['methods'][name]=row;report(name,row)
        result['status']='completed';save()
    except BaseException as exc:
        result['status']='failed';result['error']=repr(exc);save();raise
    finally:iv.close()
    return result


def main(a):
    sets=prepare_stimuli(a.repo,a.download_stimuli)
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datasets import load_dataset
    from huggingface_hub import HfApi
    import transformers,datasets
    torch.manual_seed(a.seed);random.seed(a.seed)
    dev=torch.device(a.device or device_auto());print('device',dev,flush=True)
    api=HfApi();mr=api.model_info(a.model,revision=a.model_revision).sha;br=api.dataset_info('nyu-mll/blimp',revision=a.blimp_revision).sha;wr=api.dataset_info('Salesforce/wikitext',revision=a.wiki_revision).sha
    provenance={'model_revision':mr,'blimp_revision':br,'wikitext_revision':wr,'localizer_commit':subprocess.check_output(['git','-C',a.repo,'rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'transformers':transformers.__version__,'datasets':datasets.__version__,'python':platform.python_version(),'platform':platform.platform(),'device':str(dev),'gpu':torch.cuda.get_device_name(0) if dev.type=='cuda' else None,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    tok=AutoTokenizer.from_pretrained(a.model,revision=mr);model=AutoModelForCausalLM.from_pretrained(a.model,revision=mr).to(dev).eval()
    pairs=[]
    for config in a.blimp:
        ds=load_dataset('nyu-mll/blimp',config,split='train',revision=br)
        for idx,r in enumerate(ds):
            if idx>=a.eval_pairs:break
            pairs.append(dict(id=f'{config}:{idx}',category=config,good=r['sentence_good'],bad=r['sentence_bad']))
    def text(split,n,exclude):
        ds=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split=split,revision=wr)
        out=list(dict.fromkeys(r['text'].strip() for r in ds if len(r['text'].strip())>=80 and not r['text'].strip().startswith('=') and r['text'].strip() not in exclude and 2<=len(tok.encode(r['text'].strip(),add_special_tokens=False))<a.max_len))
        random.Random(a.seed).shuffle(out)
        if len(out)<n:raise ValueError(f'Insufficient text in {split}: {len(out)} < {n}')
        return out[:n]
    all_train=text('train',a.repair_examples+a.cal_examples,set());cal=all_train[:a.cal_examples];train=all_train[a.cal_examples:]
    retention=text('validation',a.eval_pairs,set(all_train)) # test split intentionally untouched
    assert not set(cal)&set(train) and not set(retention)&set(all_train)
    run(a,model,tok,sets,pairs,cal,train,retention,provenance,dev)


def parser():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--download-stimuli',action='store_true');p.add_argument('--model',default='openai-community/gpt2');p.add_argument('--model-revision',default='main');p.add_argument('--blimp-revision',default='main');p.add_argument('--wiki-revision',default='main');p.add_argument('--device');p.add_argument('--seed',type=int,default=42);p.add_argument('--fraction',type=float,default=.01);p.add_argument('--batch',type=int,default=2);p.add_argument('--steps',type=int,default=40);p.add_argument('--lr',type=float,default=.005);p.add_argument('--eval-pairs',type=int,default=64);p.add_argument('--cal-examples',type=int,default=32);p.add_argument('--repair-examples',type=int,default=128);p.add_argument('--max-len',type=int,default=128);p.add_argument('--random-controls',type=int,default=3);p.add_argument('--blimp',nargs='+',default=['anaphor_number_agreement','determiner_noun_agreement_1']);p.add_argument('--out',default='gpt2_run');return p

if __name__=='__main__':main(parser().parse_args())
