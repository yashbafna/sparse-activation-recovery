"""Create vector figures from audited results; no model evaluation is performed."""
import json, statistics as st, argparse, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
ROOT=Path(__file__).resolve().parent
F=ROOT/'figures'; F.mkdir(exist_ok=True)
data=json.loads((ROOT/'audit_results.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'figure.dpi':160})
blue='#32658c'; gold='#b97832'; gray='#8b959d'; dark='#263746'; red='#a64c50'; green='#387f70'
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.06);plt.close(fig)
# 1: experiment diagram, explicitly schematic
fig,ax=plt.subplots(figsize=(7.1,3.3));ax.set_xlim(0,10);ax.set_ylim(0,5.1);ax.axis('off')
def box(x,y,w,h,title,sub,fc='#f0f4f7',ec=blue):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.07,rounding_size=.08',facecolor=fc,edgecolor=ec,linewidth=1.0))
    ax.text(x+w/2,y+h*.67,title,ha='center',va='center',fontweight='bold',fontsize=9,color=dark)
    ax.text(x+w/2,y+h*.30,sub,ha='center',va='center',fontsize=8,color=dark)
def arrow(x,y,X,Y):ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=10,color=gray,linewidth=1.15))
box(.12,3.65,2.6,1.0,'Localize','Sentences vs. nonwords')
box(3.7,3.65,2.6,1.0,'Construct lesions','Disjoint masks A and B',fc='#faf0ec',ec=red)
box(7.25,3.65,2.6,1.0,'Score survivors','Healthy / damaged / DGR')
arrow(2.82,4.15,3.60,4.15);arrow(6.4,4.15,7.15,4.15)
box(.12,1.65,2.6,1.0,'Matched support','Rank with lesion A')
box(.12,.25,2.6,1.0,'Mismatched support','Rank with lesion B')
box(3.7,.95,2.6,1.0,'Adapt under A','40 updates; lesion fixed',fc='#eef6f3',ec=green)
box(7.25,.95,2.6,1.0,'Held-out evaluation','NLL, BLiMP, LAMBADA')
ax.plot([8.55,8.55,1.42],[3.55,3.1,3.1],color=gray,lw=1.1);arrow(1.42,3.1,1.42,2.75)
ax.plot([1.42,.0,.0],[3.1,3.1,.75],color=gray,lw=1.1);arrow(.0,.75,.09,.75)
arrow(2.82,2.15,3.6,1.53);arrow(2.82,.75,3.6,1.37);arrow(6.4,1.45,7.15,1.45)
ax.text(5,2.83,'Compare supports with equal layer allocation and scalar budget',ha='center',fontsize=8,color=dark)
ax.text(5,.03,'Repeat with active lesion B and exchange A/B roles.',ha='center',fontsize=8,color=dark)
save(fig,'protocol')
# 2: data-backed recovery plot
methods=['random','magnitude','healthy gradient','ordinary gradient','DGR','gain only','LoRA','dense']
labels=['Random','Magnitude','Healthy gradient','Damaged gradient','Differential gradient','Gain only','Rank-one LoRA*','Dense affine*']
fig,axs=plt.subplots(1,2,figsize=(7.1,3.45),sharey=True,layout='constrained')
for ax,key,title in zip(axs,['gpt','gemma'],['(a) GPT-2: 10 lesions, 5 blocks','(b) Gemma: 2 lesions, 1 block']):
    s=data[key]['summary'];h=s['healthy'][0];d=s['damaged'][0];v=[100*(d-s[m][0])/(d-h) for m in methods]; y=np.arange(len(v))
    ax.barh(y,v,color=[gray,gray,gray,blue,gold,green,'#c2c9ce','#c2c9ce'],height=.64)
    for yi,vi in zip(y,v):ax.text(vi+1.5,yi,f'{vi:.1f}',va='center',fontsize=8)
    ax.set_title(title,loc='left');ax.set_xlim(0,108);ax.set_xlabel('Pooled excess NLL recovered (%)');ax.set_yticks(y,labels);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
axs[0].invert_yaxis();save(fig,'recovery')
# 3: lesion specificity, individual points (separate axes because scales differ)
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0),gridspec_kw={'width_ratios':[2.0,1]},layout='constrained')
for ax,key,title in zip(axs,['gpt','gemma'],['(a) GPT-2: block means','(b) Gemma: individual lesions']):
    d=data[key]
    if key=='gpt': x=np.arange(5);names=[str(i) for i in range(101,106)];a=d['seed_dgr'];b=d['seed_ordinary'];ax.axhline(.01,ls=':',lw=1,color=gray,label='Practical threshold')
    else:x=np.arange(2);names=['A','B'];a=[p['dgr_match_adv'] for p in d['pairs']];b=[p['ordinary_match_adv'] for p in d['pairs']]
    ax.axhline(0,color=dark,lw=.8)
    ax.scatter(x-.09,a,color=gold,marker='o',s=34,label='Differential gradient');ax.scatter(x+.09,b,color=blue,marker='s',s=30,label='Ordinary gradient')
    for i in x: ax.plot([i-.09,i+.09],[a[i],b[i]],color=gray,lw=.7,zorder=0)
    ax.set_xticks(x,names);ax.set_xlabel('Seed block' if key=='gpt' else 'Lesion');ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axs[0].set_ylabel('Mismatched − matched NLL\n(nats/token; positive favors matching)');axs[0].legend(loc='upper left',frameon=False,fontsize=7);save(fig,'matching')
# 4: auxiliary task improvements in absolute percentage points, relative to damaged
fig,axs=plt.subplots(2,2,figsize=(7.1,4.3),layout='constrained',sharex=True)
ms=['random','ordinary gradient','DGR','gain only','dense']; labs=['Random','Damaged\ngradient','Differential\ngradient','Gain only','Dense*']
for row,k in enumerate(['gpt','gemma']):
    s=data[k]['summary']
    for col,metric in enumerate([1,2]):
        ax=axs[row,col]; v=[100*(s[m][metric]-s['damaged'][metric]) for m in ms]; gap=100*(s['healthy'][metric]-s['damaged'][metric]);x=np.arange(5)
        ax.bar(x,v,color=[gray,blue,gold,green,'#c2c9ce'],width=.67);ax.axhline(gap,ls='--',lw=1,color=dark,label='Healthy − damaged');ax.axhline(0,color=dark,lw=.6);ax.set_title(f'{"GPT-2" if k=="gpt" else "Gemma"} / {"BLiMP" if metric==1 else "LAMBADA"}',loc='left');ax.set_xticks(x,labs,fontsize=7);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        if col==0:ax.set_ylabel('Accuracy gain (pp)')
        if row==0 and col==0:ax.legend(loc='upper left',fontsize=7,frameon=False)
save(fig,'auxiliary')
