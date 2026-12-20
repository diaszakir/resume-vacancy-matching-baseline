import json, sys, os, time, hashlib, numpy as np, torch
torch.set_num_threads(4)
import sys; sys.path.insert(0,'src')
from run import BI, CE, toks, R
from rank_bm25 import BM25Okapi
tname='rjf_en'
Q=[(R['jds'][q['jd']],[R['res'][c] for c in q['cands']]) for q in R['queries']]
def chunks(tok,text,n):
    ids=tok(text,add_special_tokens=False)['input_ids']
    return [tok.decode(ids[i:i+n]) for i in range(0,max(len(ids),1),n)] or [text]
method=sys.argv[1]; t0=time.time(); info={}
if method=='BM25-trunc512':
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('intfloat/multilingual-e5-base')
    tr=lambda s: tok.decode(tok(s,add_special_tokens=False,truncation=True,max_length=510)['input_ids'])
    corpus=[tr(x) for x in R['res']]; idx={x:i for i,x in enumerate(R['res'])}
    bm=BM25Okapi([toks(x) for x in corpus])
    S=[]
    for qt,cs in Q:
        s=bm.get_scores(toks(tr(qt))); S.append([float(s[idx[c]]) for c in cs])
    out={method:S}
elif method.startswith('CE:'):
    key=method[3:]; from sentence_transformers import CrossEncoder
    m=CrossEncoder(CE[key],device='cpu',max_length=512); tok=m.tokenizer
    S=[]
    for qt,cs in Q:
        qh=tok.decode(tok(qt,add_special_tokens=False,truncation=True,max_length=190)['input_ids'])
        pairs=[];own=[]
        for j,c in enumerate(cs):
            for ch in chunks(tok,c,300): pairs.append((qh,ch)); own.append(j)
        sc=m.predict(pairs,batch_size=16,show_progress_bar=False); own=np.array(own)
        S.append([float(sc[own==j].max()) for j in range(len(cs))])
    out={f'{key}-chunk-max':S}
else:
    key=method; from sentence_transformers import SentenceTransformer
    name,qp,pp=BI[key]; m=SentenceTransformer(name,device='cpu'); m.max_seq_length=min(512,m.max_seq_length)
    L=m.max_seq_length; info['maxlen']=L; tok=m.tokenizer
    n=L-2-len(tok(pp,add_special_tokens=False)['input_ids'])
    os.makedirs('cache',exist_ok=True); cf=f'cache/chunk_{key}.npz'
    C=dict(np.load(cf)) if os.path.exists(cf) else {}
    h=lambda s: hashlib.md5(s.encode()).hexdigest()
    def emb(texts,prefix):
        todo=[t for t in texts if h(prefix+t) not in C]
        if todo:
            E=m.encode([prefix+t for t in todo],batch_size=8,normalize_embeddings=True,show_progress_bar=False)
            for t,e in zip(todo,E): C[h(prefix+t)]=e
        return np.stack([C[h(prefix+t)] for t in texts])
    rc={r:chunks(tok,r,n) for r in sorted({c for _,cs in Q for c in cs})}
    qc={q:chunks(tok,q,n) for q,_ in Q}
    allr=[ch for v in rc.values() for ch in v]; emb(allr,pp); emb([ch for v in qc.values() for ch in v],qp); np.savez(cf,**C)
    SM,SA=[],[]
    for qt,cs in Q:
        qe=emb(qc[qt],qp); qm=qe.mean(0); qm/=np.linalg.norm(qm)
        sm,sa=[],[]
        for c in cs:
            de=emb(rc[c],pp); dm=de.mean(0); dm/=np.linalg.norm(dm)
            sm.append(float((qe@de.T).max())); sa.append(float(qm@dm))
        SM.append(sm); SA.append(sa)
    info['avg_resume_chunks']=float(np.mean([len(v) for v in rc.values()]))
    out={f'{key}-chunk-max':SM,f'{key}-chunk-mean':SA}
for k,S in out.items():
    json.dump({'scores':S,'sec':time.time()-t0,**info},open(f'results/scores/{tname}__{k}.json','w'))
print(method,'done',round(time.time()-t0),info,flush=True)
