"""Python port of experiments/h262/fetch_cell.sh (no beaker CLI here): fetch finished s2-u200 dev cells into read/<cell>/ and write cells.tsv."""
import json, os, re, sys, glob, pathlib, urllib.request, urllib.parse
API='https://beaker.org/api/v3/'
def get(u): return json.loads(urllib.request.urlopen(API+u,timeout=180).read())
H=glob.glob('/home/user/olmo-post-training-ledger/hypotheses/H287*.md')[0]; s=open(H).read()
a5=s[s.index('Amendment 5'):]
cells=dict(re.findall(r'^\s+- `([a-z0-9-]+)`: (01[0-9A-Z]{24})',a5,re.M))
dev=set(json.load(open('dev_jobs.json')).values())
cells={c:e for c,e in cells.items() if e in dev}
print(len(cells),'cells'); rows=[]
for cell,e in cells.items():
    ex=get('experiments/'+e); j=sorted(ex['jobs'],key=lambda j:j['status'].get('created',''))[-1]
    if j['status'].get('exitCode')!=0 or not j['status'].get('finalized'): print('skip',cell,j['status'].get('exitCode')); continue
    ds=j['execution']['result']['beaker']; out=pathlib.Path('read')/cell; out.mkdir(parents=True,exist_ok=True)
    node=(j.get('node') or j.get('execution',{}).get('node') or '')
    (out/'dataset.txt').write_text(ds+'\n')
    files,cur=[],''
    while True:
        p=get('datasets/%s/files?limit=1000%s'%(ds,'&cursor='+urllib.parse.quote(cur) if cur else '')); page=p.get('page',p); files+=page.get('data',[]); cur=page.get('nextCursor') or p.get('nextCursor') or ''
        if not cur: break
    rp=cell.startswith('rp')
    for f in files:
        pth=f['path']
        if not (pth.startswith('predictions/') or pth in('metrics.json','manifest.json') or (pth.startswith('requests/') and not rp)): continue
        o=out/pth; o.parent.mkdir(parents=True,exist_ok=True)
        if not (o.exists() and o.stat().st_size==f['size']): urllib.request.urlretrieve(API+'datasets/%s/files/%s'%(ds,urllib.parse.quote(pth,safe='')),o)
    if rp:
        for p in sorted(out.glob('predictions/**/*-predictions.jsonl')):
            stem=p.name.split('-predictions')[0].rsplit('_',1)[0]; label=re.sub(r'(__\d+)_hillclimb$',r'\1:hillclimb',stem)
            req=out/'requests'/p.parent.name/p.name.replace('-predictions','-requests'); req.parent.mkdir(parents=True,exist_ok=True)
            with open(req,'w') as fo:
                for line in open(p):
                    r=json.loads(line); fo.write(json.dumps({'doc_id':r['doc_id'],'native_id':f"{label}:{r['native_id']}"})+'\n')
    rows.append((cell,e,ds)); print('ok',cell,ds,flush=True)
json.dump(rows,open('fetched.json','w'))
