import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666'})
R=json.load(open('results/results.json'))
fam=lambda m:'Hybrid (RRF)' if m.startswith('RRF') else 'Cross-encoder' if m.startswith('CE') else 'Lexical' if m in('BM25','TF-IDF') else 'Baseline' if m=='Random' else 'Bi-encoder'
COL={'Lexical':'#666666','Bi-encoder':'#257de0','Cross-encoder':'#f47230','Hybrid (RRF)':'#00b894'}
r=R['rjf_en']; ms=[m for m in r if m!='Random']; ms.sort(key=lambda m:r[m]['nDCG@10'][0])
fig,ax=plt.subplots(figsize=(3.4,3.4),dpi=300)
for i,m in enumerate(ms):
    a,lo,hi=r[m]['nDCG@10']; c=COL[fam(m)]
    ax.plot([lo,hi],[i,i],color=c,lw=1.5,solid_capstyle='round'); ax.plot(a,i,'o',color=c,ms=4.5,mec='white',mew=0.8)
ax.axvline(r['Random']['nDCG@10'][0],color='#999999',ls='--',lw=0.8); ax.text(r['Random']['nDCG@10'][0]+0.003,len(ms)-0.4,'random',color='#666666',fontsize=7)
ax.axvline(r['BM25']['nDCG@10'][0],color='#666666',ls=':',lw=0.8)
ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms,fontsize=7); ax.set_xlabel('nDCG@10 (mean, 95% bootstrap CI)')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(axis='x',color='#e5e5e5',lw=0.5); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([],[],marker='o',color=c,label=k,ms=4,lw=1.2) for k,c in COL.items()],fontsize=6.5,frameon=False,loc='upper center',bbox_to_anchor=(0.35,-0.16),ncol=2)
fig.tight_layout(); fig.savefig('results/fig1.png'); 
# fig2 dumbbell
e,ru=R['rjf_en350'],R['rjf_ru']; ms=[m for m in e if m in ru and m!='Random' and not m.startswith('RRF')]; ms.sort(key=lambda m:ru[m]['nDCG@10'][0])
fig,ax=plt.subplots(figsize=(3.4,3.2),dpi=300)
for i,m in enumerate(ms):
    a,b=e[m]['nDCG@10'][0],ru[m]['nDCG@10'][0]
    ax.plot([a,b],[i,i],color='#cccccc',lw=1.5,zorder=1)
    ax.plot(a,i,'o',color='#257de0',ms=4.5,mec='white',mew=0.8,zorder=2)
    ax.plot(b,i,'o',color='#f47230',ms=4.5,mec='white',mew=0.8,zorder=3)
    ax.text(max(a,b)+0.006,i,f"{100*(b/a-1):+.0f}%",va='center',fontsize=6.5,color='#191919')
ax.axvline(e['Random']['nDCG@10'][0],color='#999999',ls='--',lw=0.8); ax.text(e['Random']['nDCG@10'][0]+0.003,len(ms)-0.75,'random',fontsize=6.5,color='#666666')
ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms,fontsize=7); ax.set_xlabel('nDCG@10'); ax.set_xlim(0.5,0.76); ax.set_ylim(-0.6,len(ms)-0.4)
for s_ in ['top','right']: ax.spines[s_].set_visible(False)
ax.grid(axis='x',color='#e5e5e5',lw=0.5); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([],[],marker='o',ls='',color='#257de0',label='EN job description',ms=4),Line2D([],[],marker='o',ls='',color='#f47230',label='RU (machine-translated)',ms=4)],fontsize=6.5,frameon=False,loc='upper center',bbox_to_anchor=(0.35,-0.16),ncol=2)
fig.tight_layout(); fig.savefig('results/fig2.png'); print('ok')
