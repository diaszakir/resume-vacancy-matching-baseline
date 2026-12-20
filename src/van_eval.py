import json,glob,os,numpy as np,scipy.stats as st
A1,A2=np.load('A1.npy'),np.load('A2.npy')
rng=np.random.default_rng(42)
def order_to_rank(a):
    r=np.zeros(5)
    for pos,v in enumerate(a): r[v-1]=pos+1
    return r
def gold(reading):
    keep=[i for i in range(30) if len(set(A1[i]))==5 and len(set(A2[i]))==5]
    if reading=='order': B1=np.array([order_to_rank(A1[i]) for i in keep]); B2=np.array([order_to_rank(A2[i]) for i in keep])
    else: B1,B2=A1[keep].astype(float),A2[keep].astype(float)
    return keep,B1,B2
def dcg(rel): return sum((2**x-1)/np.log2(i+2) for i,x in enumerate(rel))
def metrics(s,g):
    s=np.asarray(s); o=np.argsort(-s,kind='stable'); rel=5-g
    return dict(rho=st.spearmanr(-s,g).statistic, ndcg3=dcg(rel[o][:3])/dcg(sorted(rel,reverse=True)[:3]), top1=float(o[0] in np.where(g==g.min())[0]))
def ci(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]; b=[rng.choice(x,len(x)).mean() for _ in range(2000)]
    return [x.mean(),np.percentile(b,2.5),np.percentile(b,97.5)]
OUT={}
for reading in ['order','rank']:
    keep,B1,B2=gold(reading); G=(B1+B2)/2; n=len(keep)
    o={'n':n,'iaa_rho':float(np.nanmean([st.spearmanr(a,b).statistic for a,b in zip(B1,B2)])),
       'iaa_top1':float(np.mean([np.argmin(a)==np.argmin(b) for a,b in zip(B1,B2)])),
       'friedman':[float(v) for v in st.friedmanchisquare(*G.T)],
       'mean_rank_per_vac':G.mean(0).round(2).tolist(),'A1_mean':B1.mean(0).round(2).tolist(),'A2_mean':B2.mean(0).round(2).tolist(),'methods':{}}
    # prior LOO
    pr=[metrics(-np.delete(G,i,0).mean(0),G[i]) for i in range(n)]
    o['methods']['Vacancy prior (no content)']={k:ci([p[k] for p in pr]) for k in pr[0]}|{'top':'—'}
    rr=[metrics(rng.random(5),G[i]) for _ in range(200) for i in range(n)]
    o['methods']['Random']={k:[float(np.nanmean([p[k] for p in rr]))]*3 for k in rr[0]}|{'top':'—'}
    for f in sorted(glob.glob('results/scores/van__*.json')):
        m=os.path.basename(f)[5:-5]; S=np.array(json.load(open(f))['scores'])[keep]
        pm=[metrics(S[i],G[i]) for i in range(n)]
        cnt=np.bincount(S.argmax(1),minlength=5); 
        o['methods'][m]={k:ci([p[k] for p in pm]) for k in pm[0]}|{'top':f"V{cnt.argmax()+1} ({cnt.max()})"}
    # RRF hybrid
    a=np.array(json.load(open('results/scores/van__BM25.json'))['scores'])[keep]; b=np.array(json.load(open('results/scores/van__mE5-base.json'))['scores'])[keep]
    S=np.array([1/(60+st.rankdata(-x,method='ordinal'))+1/(60+st.rankdata(-y,method='ordinal')) for x,y in zip(a,b)])
    pm=[metrics(S[i],G[i]) for i in range(n)]; cnt=np.bincount(S.argmax(1),minlength=5)
    o['methods']['RRF(BM25+mE5-base)']={k:ci([p[k] for p in pm]) for k in pm[0]}|{'top':f"V{cnt.argmax()+1} ({cnt.max()})"}
    OUT[reading]=o
    print('\n==',reading,'n',n,'IAA',round(o['iaa_rho'],3),'top1agree',round(o['iaa_top1'],3),'Friedman',[round(x,4) for x in o['friedman']],'meanrank',o['mean_rank_per_vac'],'A1',o['A1_mean'],'A2',o['A2_mean'])
    for m,v in sorted(o['methods'].items(),key=lambda kv:-kv[1]['rho'][0]):
        print(f"{m:28s} rho={v['rho'][0]:+.3f}[{v['rho'][1]:+.2f},{v['rho'][2]:+.2f}] ndcg3={v['ndcg3'][0]:.3f} top1={v['top1'][0]:.3f} top={v['top']}")
json.dump(OUT,open('results/van_results.json','w'),indent=1,default=float)
