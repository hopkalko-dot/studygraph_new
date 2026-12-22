import json,time,sys
from pathlib import Path
from statistics import mean
from src.ingestion import documents,chunks,Index
from src.agents import LocalLLM,Profile
from src.graph import StudyGraph

def metrics(rows):
 pos=[r for r in rows if r['facts']];neg=[r for r in rows if not r['facts']]
 gold=lambda r:{i for f in r['facts'] for i in f['gold']}
 def recall(r,k):return sum(bool(set(f['gold'])&set(r[k])) for f in r['facts'])/len(r['facts'])
 def correct(r):return all(any(c['source'] in f['gold'] and f['anchor'].casefold() in c['text'].casefold() for c in r['claims']) for f in r['facts']) and all(c['source'] in gold(r) for c in r['claims'])
 citations=[(c,r) for r in rows for c in r['claims']]
 return dict(n=len(rows),recall5=mean(recall(r,'ids') for r in pos) if pos else None,recall_pool=mean(recall(r,'pool') for r in pos) if pos else None,citation_accuracy=sum(c['source'] in gold(r) for c,r in citations)/len(citations) if citations else None,correctness=mean(correct(r) for r in pos) if pos else None,unsupported=mean(not c['exact'] for c,r in citations) if citations else None,refusal=mean(not r['claims'] for r in neg) if neg else None,false_refusal=mean(not r['claims'] for r in pos) if pos else None,ms=mean(r['ms'] for r in rows),calls=mean(r['calls'] for r in rows),searches=mean(len(r['trace']) for r in rows))
def score(path):
 rows=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]
 out={}
 for m in ['Baseline','Multi-Agent']:
  data=[r for r in rows if r['mode']==m]
  assert len(data)==len({r['id'] for r in data})==100
  out[m]={k:metrics([r for r in data if k=='all' or r['kind']==k]) for k in ('all','single','multi','absent')}
 path.with_suffix('.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
 print(out['Baseline']['all'],out['Multi-Agent']['all'],flush=True)
def main():
 from src.semantic import encoder
 docs=chunks(documents());start=time.perf_counter();idx=Index(docs,encoder());print('Index seconds',time.perf_counter()-start,flush=True)
 pipe=StudyGraph(idx,LocalLLM())
 questions=json.loads(Path('eval/questions.json').read_text(encoding='utf8'))
 path=Path('eval/results.jsonl')
 with path.open('w',encoding='utf8') as f:
  for q in questions:
   pipe.profile=Profile() 
   for mode in (('Baseline','Multi-Agent') if q['id']%2 else ('Multi-Agent','Baseline')):
    r=pipe.run(q['question'],mode=='Multi-Agent')
    for c in r['claims']:c['exact']=c['text']==docs[c['source']]
    f.write(json.dumps({**q,**r,'mode':mode},ensure_ascii=False)+'\n');f.flush()
    print(q['id'],mode,r['ms'],r['iteration'],len(r['claims']),flush=True)
 score(path)
if __name__=='__main__':
 if '--score' in sys.argv:score(Path('eval/results.jsonl'))
 else:main()
