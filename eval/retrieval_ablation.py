"""Source-page recall comparison, independent of chunk sizes."""
import json
from pathlib import Path
from statistics import mean
from src.ingestion import documents,chunks,Index
from src.semantic import encoder

def main():
 rows=[r for r in json.loads(Path('eval/questions.json').read_text(encoding='utf8')) if r['facts']]
 em=encoder();out=[]
 for size,label,emb in [(700,'TF-IDF',None),(700,'hybrid MiniLM',em),(500,'hybrid MiniLM',em)]:
  idx=Index(chunks(documents(),size,100),emb)
  scores={1:[],3:[],5:[]}
  for r in rows:
   ids=[i.rsplit(':',1)[0] for i,v in idx.search(r['question'],5)]
   for k in scores:scores[k].append(mean(bool(set(ids[:k])&{i.rsplit(':',1)[0] for i in f['gold']}) for f in r['facts']))
  out.append(dict(size=size,embedding=label,n_chunks=len(idx.docs),recall={k:mean(v) for k,v in scores.items()}))
  print(out[-1],flush=True)
 Path('eval/retrieval_ablation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
