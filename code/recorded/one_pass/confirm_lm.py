"""Modern replication: GPT-2/GPT-NeoX/Gemma text-only. Gemma GPU execution pending."""
import hashlib,json,platform,random,subprocess
from pathlib import Path
import torch
from functools import lru_cache
import torch.nn.functional as F
from confirm_recovery import Sparse,select,chunks,run,sample_lesions
from gpt2_experiment import prepare_stimuli,token_losses,device_auto,digest

def decoder_blocks(m):
    if hasattr(m,'transformer') and hasattr(m.transformer,'h'):return m.transformer.h
    if hasattr(m,'gpt_neox'):return m.gpt_neox.layers
    if getattr(m.config,'model_type',None) in ('gemma3_text','gemma3') and hasattr(m,'model') and hasattr(m.model,'layers'):return m.model.layers
    raise TypeError('Unsupported decoder block structure: '+type(m).__name__)

class LM:
    def __init__(self,m,tok,dev):self.m=m;self.tok=tok;self.dev=dev;self.eos=tok.eos_token_id;assert self.eos is not None
    @lru_cache(maxsize=65536)
    def ids(self,t):return self.tok.encode(t,add_special_tokens=False)
    def encode(self,texts,prefix=True):
        ids=[([self.eos] if prefix else [])+self.ids(t) for t in texts];assert min(map(len,ids))>0
        w=max(map(len,ids));mask=[[1]*len(x)+[0]*(w-len(x)) for x in ids];ids=[x+[self.eos]*(w-len(x)) for x in ids]
        return dict(input_ids=torch.tensor(ids,device=self.dev),attention_mask=torch.tensor(mask,device=self.dev))
    def loss(self,d):
        e=self.encode([r['text'] for r in d]);return token_losses(self.m(**e).logits,e['input_ids'],e['attention_mask'])
    def count(self,d):return sum(len(self.ids(r['text'])) for r in d)
    def rows(self,d,name):
        if name=='blimp':
            e=self.encode([r[k] for r in d for k in ('good','bad')]);n,t=token_losses(self.m(**e).logits,e['input_ids'],e['attention_mask']);rows=[]
            for r,(g,b),(ng,nb) in zip(d,n.reshape(-1,2).tolist(),t.reshape(-1,2).tolist()):rows.append(dict(id=r['id'],loss=g,tokens=ng,bad_loss=b,bad_tokens=nb,correct=int(g<b),normalized_correct=int(g/ng<b/nb),margin=b-g))
            return rows
        if name=='lambada':
            e=self.encode([r['text'] for r in d]);logits=self.m(**e).logits;rows=[]
            for i,r in enumerate(d):
                n=int(e['attention_mask'][i].sum());k=r['target_tokens'];ls=logits[i,n-k-1:n-1];target=e['input_ids'][i,n-k:n];loss=F.cross_entropy(ls,target,reduction='sum')
                rows.append(dict(id=r['id'],loss=float(loss),tokens=k,correct=int(torch.equal(ls.argmax(-1),target))))
            return rows
        n,t=self.loss(d);return [dict(id=r['id'],loss=float(l),tokens=int(k)) for r,l,k in zip(d,n,t)]

def prepare(a):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datasets import load_dataset,get_dataset_config_names
    from huggingface_hub import HfApi
    import transformers,datasets
    torch.manual_seed(a.seed);dev=torch.device(a.device or device_auto());api=HfApi()
    repos={'wiki':'Salesforce/wikitext','blimp':'nyu-mll/blimp','lambada':'EleutherAI/lambada_openai'}
    lock=Path(a.revision_lock) if a.revision_lock else None;old=json.loads(lock.read_text()) if lock and lock.exists() else {}
    rev={k:old[k] if k in old else api.dataset_info(v).sha for k,v in repos.items()};mr=old.get(a.model) or api.model_info(a.model).sha
    if lock:lock.write_text(json.dumps({**old,**rev,a.model:mr},indent=2))
    stimuli=prepare_stimuli(a.repo,True)
    tok=AutoTokenizer.from_pretrained(a.model,revision=mr)
    # T4 supports FP32, not native BF16. Retain FP32 as in GPT-2 confirmation.
    m=AutoModelForCausalLM.from_pretrained(a.model,revision=mr,torch_dtype=torch.float32).to(dev).eval();m.config.use_cache=False
    blocks=decoder_blocks(m);shape=(len(blocks),m.config.hidden_size);be=LM(m,tok,dev)
    assert len(blocks)==m.config.num_hidden_layers
    assert all(p.dtype==torch.float32 for p in m.parameters())
    print('Decoder blocks / width / dtype:',shape,next(m.parameters()).dtype,flush=True)
    for p in m.parameters():p.requires_grad_(False)
    zero=torch.zeros(shape,dtype=torch.bool,device=dev);h=Sparse(blocks,zero,zero);h.capture=True
    def acts(xs):
        rows=[]
        with torch.no_grad():
            for ch in chunks(xs,a.batch):
                e=be.encode(ch,False);m(**e);last=e['attention_mask'].sum(1)-1;ix=torch.arange(len(ch),device=dev);rows.append(torch.stack([h.saved[i][ix,last].abs().cpu() for i in range(len(blocks))],1));h.saved.clear()
        return torch.cat(rows)
    try:S=acts(stimuli['S']);N=acts(stimuli['N'])
    finally:h.close()
    score=((S.mean(0)-N.mean(0))/(S.var(0)/len(S)+N.var(0)/len(N)+1e-8).sqrt()).to(dev);mag=torch.cat([S,N]).mean(0).to(dev)
    assert digest(stimuli)=='6370e1d1ab785b1256cb8a883e9eee31f7da6b47282a940172d7ad7b4bd2e3f0','Upstream stimuli differ from development run'
    A,B=sample_lesions(score,a.fraction,a.seed)
    def wiki(split):
        ds=load_dataset(repos['wiki'],'wikitext-2-raw-v1',split=split,revision=rev['wiki']);seen=set();rows=[]
        for i,r in enumerate(ds):
            t=r['text'].strip()
            if len(t)<80 or t.startswith('=') or t in seen:continue
            n=len(be.ids(t))
            if 2<=n<a.max_len:rows.append(dict(id=f'{split}:{i}',text=t));seen.add(t)
        return rows
    tr=wiki('train');random.Random(a.seed).shuffle(tr);cal=tr[:a.cal_examples];train=tr[a.cal_examples:a.cal_examples+a.train_examples];assert len(train)==a.train_examples
    split='validation' if a.stage=='dev' else 'test';used={r['text'] for r in tr};primary=[r for r in wiki(split) if r['text'] not in used];random.Random(1729).shuffle(primary);primary=primary[:a.eval_examples];assert len(primary)==a.eval_examples
    configs=sorted(get_dataset_config_names(repos['blimp'],revision=rev['blimp']));pairs=[]
    for cfg in configs:
        ds=load_dataset(repos['blimp'],cfg,split='train',revision=rev['blimp']);idx=list(range(len(ds)));random.Random(1729).shuffle(idx)
        # Exclude Phase 2's first 64 examples for all configs; distinct dev/test blocks.
        idx=[i for i in idx if i>=64];idx=idx[:a.pairs_per_config] if a.stage=='dev' else idx[100:100+a.pairs_per_config]
        for i in idx:
            r=ds[i];pairs.append(dict(id=f'{cfg}:{i}',good=r['sentence_good'],bad=r['sentence_bad']))
    ds=load_dataset(repos['lambada'],'en',split='test',revision=rev['lambada']);ret=[];idx=list(range(len(ds)));random.Random(1729).shuffle(idx)
    for i in (idx[:500] if a.stage=='dev' else idx[500:]):
        t=ds[i]['text'].strip();parts=t.rsplit(maxsplit=1)
        if len(parts)!=2:continue
        full=be.ids(t);pre=be.ids(parts[0]);n=len(full)-len(pre)
        if full[:len(pre)]!=pre or n<=0 or len(full)>=a.max_len:continue
        ret.append(dict(id=f'lambada:{i}',text=t,target_tokens=n))
        if len(ret)==a.retention_examples:break
    assert len(ret)==a.retention_examples
    prov={'kind':'pretrained','stage':a.stage,'model':a.model,'model_revision':mr,'dataset_revisions':rev,'stimuli_hash':digest(stimuli),'localizer_commit':subprocess.check_output(['git','-C',a.repo,'rev-parse','HEAD'],text=True).strip(),'source_hashes':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('confirm_recovery.py','confirm_lm.py','gpt2_experiment.py')},'torch':torch.__version__,'transformers':transformers.__version__,'datasets':datasets.__version__,'device':str(dev),'gpu':torch.cuda.get_device_name(0) if dev.type=='cuda' else None,'python':platform.python_version(),'fraction':a.fraction,'lesion_method':'sampled disjoint A/B from top 4x layer-wise Welch pool; seed+90173','blimp_configs':configs,'architecture':m.config.model_type,'layers':shape[0],'hidden_width':shape[1],'weight_dtype':str(next(m.parameters()).dtype),'prefix_token_id':be.eos,'prefix_policy':'EOS prefix, same as GPT-2 protocol'}
    sets={'primary':primary,'blimp':pairs,'lambada':ret}
    assert len({r['text'] for r in cal+train})==len(cal)+len(train)
    assert not ({r['text'] for r in cal+train}&{r['text'] for r in primary})
    return m,blocks,be,A,B,mag,cal,train,sets,prov,score

def pretrained(a):
    m,blocks,be,A,B,mag,cal,train,sets,prov,_=prepare(a)
    return run(m,blocks,be,A,B,mag,cal,train,sets,a,prov)
