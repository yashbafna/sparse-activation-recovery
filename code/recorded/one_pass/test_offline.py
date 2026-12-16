"""CPU integration checks with a tiny deterministic model, NOT research results."""
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from confirm_recovery import Sparse,run,allocate,sample_lesions
from final_v1 import Followup

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList([nn.Linear(8,8),nn.Linear(8,8)])
        self.out=nn.Linear(8,1)
        for p in self.parameters():p.requires_grad_(False)
    def forward(self,x):
        for b in self.blocks:x=torch.tanh(b(x))
        return self.out(x).squeeze(-1)

class Backend:
    def __init__(self,m):self.m=m;self.calls=0;self.fail_at=None
    def count(self,d):return len(d)
    def loss(self,d):
        self.calls+=1
        if self.calls==self.fail_at:raise RuntimeError('simulated disconnect')
        x=torch.tensor([r['x'] for r in d]);y=torch.tensor([r['y'] for r in d]);return (self.m(x)-y).square(),torch.ones(len(d),dtype=torch.long)
    def rows(self,d,name):
        l,t=self.loss(d);return [dict(id=r['id'],loss=float(v),tokens=int(n)) for r,v,n in zip(d,l,t)]

def main():
    torch.set_num_threads(1);torch.manual_seed(7);m=Tiny();be=Backend(m)
    A=torch.zeros((2,8),dtype=torch.bool);A[:,0]=True;B=torch.zeros_like(A);B[:,1]=True;mask=torch.zeros_like(A);mask[:,2]=True
    data=[dict(id=i,x=[float(i+j)/10 for j in range(8)],y=float(i)/5) for i in range(4)]
    a=SimpleNamespace(seed=101,lr=.005,steps=12,batch=2,budget=2,random_controls=3,no_mechanism=True,kind='synthetic',eval_batch=2)
    ctx=(m,m.blocks,be,A,B,torch.ones_like(A,dtype=torch.float32),data,data,{'primary':data},{},torch.ones_like(A,dtype=torch.float32))
    batches=[data[:2],data[2:]]*6
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        f=Followup(root/'uninterrupted',a,ctx,{},batches);f.arm('fit',A,mask,fit=True)
        be.calls=0;be.fail_at=11;f=Followup(root/'resumed',a,ctx,{},batches)
        try:f.arm('fit',A,mask,fit=True);raise AssertionError('disconnect not triggered')
        except RuntimeError as e:assert str(e)=='simulated disconnect'
        assert (root/'resumed'/'fit.training.pt').exists()
        be.fail_at=None;f.arm('fit',A,mask,fit=True);f.arm('fit',A,mask,fit=True)
        x=torch.load(root/'uninterrupted'/'fit.pt',weights_only=True);y=torch.load(root/'resumed'/'fit.pt',weights_only=True)
        for k,v in x['adapters'].items():torch.testing.assert_close(v,y['adapters'][k],rtol=0,atol=0)
        f.arm('transfer',torch.zeros_like(A),mask,state_path=root/'resumed'/'fit.pt')
        assert not (root/'resumed'/'fit.training.pt').exists()
        # Exercise the inherited full-run arm boundary pause and resume with small data.
        a.out=str(root/'legacy');a.steps=2
        os.environ['NR_MAX_NEW_ARMS']='2';r=run(m,m.blocks,be,A,B,ctx[5],data,data,{'primary':data},a,{})
        assert r['status']=='paused' and len(r['completed_arms'])==2
        os.environ['NR_MAX_NEW_ARMS']='0';r=run(m,m.blocks,be,A,B,ctx[5],data,data,{'primary':data},a,{})
        assert r['status']=='completed' and len(r['arms'])==30
        assert len(r['completed_arms'])==30
    print('PASS: training checkpoint resume is bitwise identical on toy CPU; transfer, arm skip and legacy pause/resume pass.')

if __name__=='__main__':main()
