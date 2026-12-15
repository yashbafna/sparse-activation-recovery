from transformers import AutoModelForCausalLM,AutoTokenizer
import torch,sys
from confirm_lm import LM,decoder_blocks
from confirm_recovery import Sparse,output_projection,grad
model,revision=sys.argv[1:3];dev=torch.device('cuda')
tok=AutoTokenizer.from_pretrained(model,revision=revision)
m=AutoModelForCausalLM.from_pretrained(model,revision=revision,torch_dtype=torch.float32).to(dev).eval();m.config.use_cache=False
for p in m.parameters():p.requires_grad_(False)
blocks=decoder_blocks(m);assert len(blocks)==m.config.num_hidden_layers
for b in blocks:output_projection(b.mlp)
be=LM(m,tok,dev);shape=(len(blocks),m.config.hidden_size);zero=torch.zeros(shape,dtype=torch.bool,device=dev);lesion=zero.clone();lesion[0,0]=True;mask=zero.clone();mask[:,1:3]=True
data=[{'text':'A small synthetic sentence checks the gradient path.'},{'text':'The second sentence tests the same intervention.'}]
with torch.no_grad():base=be.loss(data)[0]
h=Sparse(blocks,zero,zero)
try:
 with torch.no_grad():torch.testing.assert_close(base,be.loss(data)[0],rtol=1e-5,atol=1e-6)
finally:h.close()
h=Sparse(blocks,lesion,mask);h.audit=True
try:
 n,t=be.loss(data);(n.sum()/t.sum()).backward();g=h.grad();assert torch.isfinite(g).all() and g.abs().sum()>0
finally:h.close()
print('GPU preflight passed: decoder path, zero-hook identity, persistent lesion, gradients and projection discovery',shape,torch.cuda.max_memory_allocated())
