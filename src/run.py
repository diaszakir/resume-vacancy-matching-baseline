import json, re, sys, os, time, numpy as np, scipy.stats as st
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
import torch; torch.set_num_threads(4)
R=json.load(open('rjf.json')); V=json.load(open('data.json'))
A1,A2=np.load('A1.npy'),np.load('A2.npy')
os.makedirs('results/scores',exist_ok=True)
tokre=re.compile(r"[a-z0-9\+\#\.]+")
STOP=set("a an the and or of to in for on with by at as is are be this that from will we you our your it its have has can not all any other".split())
def toks(s): return [w.strip('.') for w in tokre.findall(s.lower()) if w.strip('.') and w.strip('.') not in STOP]
# ---- task definitions: list of (query_text, [cand_texts])
def rjf_tasks(lang='en'):
    ru=json.load(open('results/jd_ru.json')) if lang=='ru' else None
    out=[]
    for q in R['queries']:
        qt=R['jds'][q['jd']] if lang=='en' else (' '.join(R['jds'][q['jd']].split()[:350]) if lang=='en350' else ru[str(q['jd'])])
        out.append((qt,[R['res'][c] for c in q['cands']]))
    return out
vac=[v['job_title']+'. '+v['job_description'] for v in V['vac']]
def van_tasks(): return [(V['cv'][str(i)],vac) for i in range(1,31)]
TASKS={'rjf_en':rjf_tasks,'van':van_tasks}
if os.path.exists('results/jd_ru.json'): TASKS['rjf_ru']=lambda: rjf_tasks('ru')
TASKS['rjf_en350']=lambda: rjf_tasks('en350')
# ---- lexical
def bm25(task, corpus):
    bm=BM25Okapi([toks(x) for x in corpus]); idx={x:i for i,x in enumerate(corpus)}
    out=[]
    for qt,cs in task:
        s=bm.get_scores(toks(qt)); out.append([float(s[idx[c]]) for c in cs])
    return out
def tfidf(task, corpus):
    v=TfidfVectorizer(tokenizer=toks,lowercase=False,ngram_range=(1,2),sublinear_tf=True,min_df=1,token_pattern=None).fit(corpus+[q for q,_ in task])
    out=[]
    for qt,cs in task:
        qv=v.transform([qt]); cv=v.transform(cs); out.append((cv@qv.T).toarray().ravel().tolist())
    return out
def corpus_of(name,task):
    if name.startswith('rjf'): return R['res']
    return vac
# ---- neural
BI={'MiniLM-L6':('sentence-transformers/all-MiniLM-L6-v2','',''),
    'MPNet-base':('sentence-transformers/all-mpnet-base-v2','',''),
    'mMiniLM-L12':('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','',''),
    'LaBSE':('sentence-transformers/LaBSE','',''),
    'mE5-base':('intfloat/multilingual-e5-base','query: ','passage: '),
    'mE5-large':('intfloat/multilingual-e5-large','query: ','passage: '),
    'BGE-M3':('BAAI/bge-m3','',''),}
CE={'CE-MiniLM-msmarco':'cross-encoder/ms-marco-MiniLM-L6-v2','CE-mMiniLM-mmarco':'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'}
def bi(task,key):
    from sentence_transformers import SentenceTransformer
    name,qp,pp=BI[key]; m=SentenceTransformer(name,device='cpu')
    m.max_seq_length=min(512, m.max_seq_length)
    qs=[qp+q for q,_ in task]; cs=sorted({c for _,c_ in task for c in c_})
    import hashlib, numpy as np
    cache=f'cache/{key}.npz'; os.makedirs('cache',exist_ok=True)
    C=dict(np.load(cache)) if os.path.exists(cache) else {}
    h=lambda c: hashlib.md5(c.encode()).hexdigest()
    todo=[c for c in cs if h(c) not in C]
    if todo:
        Et=m.encode([pp+c for c in todo],batch_size=8,normalize_embeddings=True,show_progress_bar=False)
        for c,e in zip(todo,Et): C[h(c)]=e
        np.savez(cache,**C)
    E=np.stack([C[h(c)] for c in cs]); ix={c:i for i,c in enumerate(cs)}
    Q=m.encode(qs,batch_size=8,normalize_embeddings=True)
    return [[float(E[ix[c]]@Q[k]) for c in c_] for k,(_,c_) in enumerate(task)], m.max_seq_length
def ce(task,key):
    from sentence_transformers import CrossEncoder
    m=CrossEncoder(CE[key],device='cpu',max_length=512)
    return [m.predict([(q,c) for c in c_],batch_size=8,show_progress_bar=False).tolist() for q,c_ in task]
if __name__=='__main__':
    tname, method = sys.argv[1], sys.argv[2]
    task=TASKS[tname](); t0=time.time(); info={}
    if method=='BM25': S=bm25(task,corpus_of(tname,task))
    elif method=='TF-IDF': S=tfidf(task,corpus_of(tname,task))
    elif method in BI: S,info['maxlen']=bi(task,method)
    elif method in CE: S=ce(task,method)
    json.dump({'scores':S,'sec':time.time()-t0,**info},open(f'results/scores/{tname}__{method}.json','w'))
    print(tname,method,'done',round(time.time()-t0,1),flush=True)
