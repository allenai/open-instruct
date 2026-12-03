"""fetch.py <experiment id> <dest dir>: download predictions/, requests/ and metrics of the job's result dataset."""
import json, sys, os, urllib.request, urllib.parse
API = 'https://beaker.org/api/v3/'
def get(u): return json.loads(urllib.request.urlopen(API + u, timeout=180).read())
ex, dest = sys.argv[1], sys.argv[2]
e = get('experiments/' + ex); j = sorted(e['jobs'], key=lambda j: j['status'].get('created', ''))[-1]
d = j['execution']['result']['beaker']
files, cur = [], ''
while True:
    p = get('datasets/%s/files?limit=1000%s' % (d, '&cursor=' + urllib.parse.quote(cur) if cur else ''))
    page = p.get('page', p); files += page.get('data', []); cur = page.get('nextCursor') or p.get('nextCursor') or ''
    if not cur: break
tot = 0
for f in files:
    pth = f['path']
    if not (pth.startswith(('predictions/', 'requests/')) or pth.endswith('metrics.json')): continue
    out = os.path.join(dest, pth); os.makedirs(os.path.dirname(out), exist_ok=True)
    if not (os.path.exists(out) and os.path.getsize(out) == f['size']):
        urllib.request.urlretrieve(API + 'datasets/%s/files/%s' % (d, urllib.parse.quote(pth, safe='')), out)
    tot += f['size']
print(e['name'], d, len(files), 'files', round(tot / 1e6), 'MB')
