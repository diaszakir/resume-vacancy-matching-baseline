import sys,os,json,csv,docx
d=sys.argv[1]; out={}
for i in range(1,66):
    p=os.path.join(d,'CV',f'{i}.docx')
    doc=docx.Document(p)
    t=[x.text for x in doc.paragraphs]
    for tb in doc.tables:
        for r in tb.rows:
            for c in r.cells: t.append(c.text)
    out[i]="\n".join(x for x in t if x.strip())
vac=list(csv.DictReader(open(os.path.join(d,'5_vacancies.csv'))))
json.dump({'cv':out,'vac':vac},open('data.json','w'))
print([ (v['id'],v['job_title'],len(v['job_description'].split())) for v in vac])
import statistics; print(statistics.mean(len(out[i].split()) for i in range(1,31)), min(len(out[i].split()) for i in range(1,31)))
print(out[1][:800])
