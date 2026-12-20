import json, re, torch
from transformers import MarianMTModel, MarianTokenizer
torch.set_num_threads(4)
name='Helsinki-NLP/opus-mt-en-ru'
tok=MarianTokenizer.from_pretrained(name); m=MarianMTModel.from_pretrained(name,revision='refs/pr/1',use_safetensors=True).eval()
D=json.load(open('rjf.json'))
need=sorted({q['jd'] for q in D['queries']})
out={}
for k,i in enumerate(need):
    txt=' '.join(D['jds'][i].split()[:350])
    txt=re.sub(r'([a-z\.])([A-Z])',r'\1 \2',txt)  # split glued sentences
    sents=[s for s in re.split(r'(?<=[\.\!\?;:])\s+',txt) if s.strip()]
    res=[]
    for b in range(0,len(sents),16):
        enc=tok(sents[b:b+16],return_tensors='pt',padding=True,truncation=True,max_length=160)
        with torch.no_grad(): o=m.generate(**enc,num_beams=1,max_new_tokens=200)
        res+=tok.batch_decode(o,skip_special_tokens=True)
    out[i]=' '.join(res); print(k,len(need),flush=True)
json.dump(out,open('results/jd_ru.json','w'),ensure_ascii=False)
