"""Fresh retrieval, plus a separate audit of previously retrieved contexts."""
import json,sys
from pathlib import Path
from src.ingestion import documents,chunks,Index
from src.graph import StudyGraph,StateGraph
from src.agents import Profile,LocalLLM,critic_agent,split
from src.ranking import Evidence
from .run import score,metrics
def main():
 docs=chunks(documents())
 full='--full' in sys.argv
 if full:
  from src.semantic import encoder
  idx=Index(docs,encoder());selector=Evidence(idx,LocalLLM())
 else:
  idx=Index(docs);selector=Evidence(idx)
 pipe=StudyGraph(idx,selector)
 qs=json.loads(Path('eval/questions.json').read_text(encoding='utf8'))
 path=Path('eval/full_results.jsonl' if full else 'eval/offline_results.jsonl')
 print('Engine:', 'LangGraph' if StateGraph else 'Python loop')
 with path.open('w',encoding='utf8') as f:
  for row in qs:
   for mode in (['Baseline','Multi-Agent'] if row['id']%2 else ['Multi-Agent','Baseline']):
    pipe.profile=Profile()
    r=pipe.run(row['question'],mode=='Multi-Agent')
    for c in r['claims']:c['exact']=c['text']==docs[c['source']]
    f.write(json.dumps({**row,**r,'mode':mode},ensure_ascii=False)+'\n')
 score(path)
 if full:return
 
 rows=[]
 for line in Path('eval/results.jsonl').read_text(encoding='utf8').splitlines():
  old=json.loads(line)
  s=dict(plan=split(old['question']),ids=old['ids'],calls=0,iteration=old['iteration'])
  s.update(selector.synth(s))
  if old['mode']=='Multi-Agent' and not critic_agent(s,idx)['ok']:s['claims']=[]
  for c in s['claims']:c['exact']=c['text']==docs[c['source']]
  rows.append({**{k:old[k] for k in ('id','mode','question','facts','kind','ids','pool')},'claims':s['claims']})
 Path('eval/replay_results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
 result={}
 for mode in ['Baseline','Multi-Agent']:
  data=[dict(r,ms=0,calls=0,trace=[]) for r in rows if r['mode']==mode]
  result[mode]={k:v for k,v in metrics(data).items() if k not in ('ms','calls','searches')}
 Path('eval/replay_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 print(result)
if __name__=='__main__':main()
