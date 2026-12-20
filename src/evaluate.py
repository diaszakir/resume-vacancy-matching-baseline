import json, glob, os, numpy as np, scipy.stats as st
R=json.load(open('rjf.json')); A1,A2=np.load('A1.npy'),np.load('A2.npy')
rng=np.random.default_rng(42)
def dcg(rel): return sum((2**r-1)/np.log2(i+2) for i,r in enumerate(rel))
def ndcg(s,rel,k):
    o=np.argsort(-np.asarray(s),kind='stable'); rel=np.asarray(rel)
    ideal=dcg(sorted(rel,reverse=True)[:k]); return dcg(rel[o][:k])/ideal if ideal>0 else np.nan
def mrr(s,rel,thr):
    o=np.argsort(-np.asarray(s),kind='stable'); r=np.asarray(rel)[o]
    hit=np.where(r>=thr)[0]; return 1/(hit[0]+1) if len(hit) else np.nan
def pk(s,rel,k,thr):
    o=np.argsort(-np.asarray(s),kind='stable'); return np.mean(np.asarray(rel)[o][:k]>=thr)
def rk(s,rel,k,thr):
    o=np.argsort(-np.asarray(s),kind='stable'); r=np.asarray(rel); n=(r>=thr).sum()
    return (r[o][:k]>=thr).sum()/n if n else np.nan
def ap(s,rel,thr):
    o=np.argsort(-np.asarray(s),kind='stable'); r=(np.asarray(rel)[o]>=thr).astype(float)
    if r.sum()==0: return np.nan
    return float((np.cumsum(r)/np.arange(1,len(r)+1))[r==1].mean())
def per_query_rjf(S):
    rels=[q['rel'] for q in R['queries']]
    return {'nDCG@10':[ndcg(s,r,10) for s,r in zip(S,rels)],
            'AP':[ap(s,r,1) for s,r in zip(S,rels)],
            'MRR':[mrr(s,r,2) for s,r in zip(S,rels)],
            'P@5':[pk(s,r,5,1) for s,r in zip(S,rels)],
            'R@10':[rk(s,r,10,2) for s,r in zip(S,rels)]}
gold=(A1+A2)/2.0   # mean rank per vacancy (element k = rank of vacancy k)
grade=5-gold
def per_query_van(S, G=gold):
    return {'Spearman':[st.spearmanr(-np.asarray(s),g).statistic for s,g in zip(S,G)],
            'nDCG@3':[ndcg(s,5-g,3) for s,g in zip(S,G)],
            'Top1':[float(np.argmax(s) in np.where(g==g.min())[0]) for s,g in zip(S,G)]}
def ci(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    b=[rng.choice(x,len(x)).mean() for _ in range(2000)]
    return x.mean(), np.percentile(b,2.5), np.percentile(b,97.5)
def paired(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float); m=~(np.isnan(a)|np.isnan(b)); d=a[m]-b[m]
    # paired randomization (sign-flip) test
    obs=d.mean(); flips=rng.choice([-1,1],(10000,len(d))); p=(np.abs((flips*d).mean(1))>=abs(obs)-1e-12).mean()
    return obs,p
res={}
for f in sorted(glob.glob('results/scores/*.json')):
    t,m=os.path.basename(f)[:-5].split('__'); J=json.load(open(f))
    pq=per_query_rjf(J['scores']) if t.startswith('rjf') else per_query_van(J['scores'])
    res.setdefault(t,{})[m]={'pq':pq,'sec':J['sec']}
# random baseline
for t in list(res):
    any_m=next(iter(res[t].values()))
    k='nDCG@10' if t.startswith('rjf') else 'Spearman'
    rr=[]
    for _ in range(1000):
        if t.startswith('rjf'): S=[rng.random(len(q['rel'])).tolist() for q in R['queries']]; rr.append(per_query_rjf(S))
        else: S=[rng.random(5).tolist() for _ in range(30)]; rr.append(per_query_van(S))
    res[t]['Random']={'pq':{key:np.nanmean([r[key] for r in rr],0).tolist() for key in rr[0]},'sec':0}
# hybrids (RRF, k=60) built from saved scores
def rrf(*Ss,k=60):
    out=[]
    for qs in zip(*Ss):
        tot=np.zeros(len(qs[0]))
        for s in qs: tot+=1/(k+st.rankdata(-np.asarray(s),method='ordinal'))
        out.append(tot.tolist())
    return out
HY=[('BM25','mE5-base')]
for t in [x for x in res if x!='rjf_ru']:
    for a,b in HY:
        fa,fb=f'results/scores/{t}__{a}.json',f'results/scores/{t}__{b}.json'
        if os.path.exists(fa) and os.path.exists(fb):
            S=rrf(json.load(open(fa))['scores'],json.load(open(fb))['scores'])
            res[t][f'RRF({a}+{b})']={'pq':per_query_rjf(S) if t.startswith('rjf') else per_query_van(S),'sec':0}
out={}
for t,ms in res.items():
    base='BM25'
    print('\n=== ',t)
    for m,v in sorted(ms.items(), key=lambda kv:-np.nanmean(kv[1]['pq'][list(kv[1]['pq'])[0]])):
        row={k:ci(x) for k,x in v['pq'].items()}
        k0=list(v['pq'])[0]; d,p=paired(v['pq'][k0],ms[base]['pq'][k0]) if m!=base else (0,1)
        row['vsBM25']=(d,p); row['sec']=v['sec']; out.setdefault(t,{})[m]=row
        print(f"{m:32s}"+"  ".join(f"{k}={a:.3f}[{lo:.3f},{hi:.3f}]" for k,(a,lo,hi) in [(k,v) for k,v in row.items() if k not in('vsBM25','sec')])+f"  d={d:+.3f} p={p:.3f}  t={v['sec']:.0f}s")
json.dump(out,open('results/results.json','w'),indent=1,default=float)
# Vanetik: per-annotator and IAA
print('\nIAA Spearman', np.mean([st.spearmanr(a,b).statistic for a,b in zip(A1,A2)]))
for m in ['BM25','TF-IDF','mE5-large','BGE-M3','CE-BGE-reranker-m3']:
    f=f'results/scores/van__{m}.json'
    if os.path.exists(f):
        S=json.load(open(f))['scores']
        print(m,'vs A1',np.nanmean(per_query_van(S,A1)['Spearman']),'vs A2',np.nanmean(per_query_van(S,A2)['Spearman']))
