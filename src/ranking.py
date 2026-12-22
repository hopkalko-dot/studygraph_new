"""Rank evidence per clause. No access to question IDs or reference answers."""
from .agents import tokens, REFUSAL
import re
from collections import Counter
from math import log
from itertools import product

class Evidence:
 def __init__(self,index,model=None):
  self.index=index
  self.model=model
  self.words={i:tokens(t) for i,t in index.docs.items()}
  self.df=Counter(w for words in self.words.values() for w in words)
  self.n=len(self.words)
 def rank(self,q,ids):
  terms=tokens(q)
  weight={w:1+log((self.n+1)/(1+self.df[w])) for w in terms}
  total=sum(weight.values()) or 1
  sims=(self.index.sparse@self.index.tf.transform([q]).T).toarray().ravel()
  scores=dict(zip(self.index.ids,sims))
  out=[]
  for i in ids:
   text=self.index.docs[i]
   common=terms & self.words[i]
   coverage=sum(weight[w] for w in common)/total
   words=re.findall(r'\w+',text.lower())
   proximity=max((sum(weight[w] for w in terms & {x[:5] for x in words[j:j+24]})/total for j in range(0,len(words),12)),default=0)
   score=float(scores[i])+.22*coverage+.18*proximity
   if common and coverage>=.18 and score>=.19:out.append((score,i))
  return sorted(out,reverse=True)
 def synth(self,s):
  ranks=[self.rank(q,s['ids']) for q in s['plan']]
  calls=0
  for q,rank in zip(s['plan'],ranks):
   if self.model and len(rank)>1 and rank[0][0]-rank[1][0]<.025:
    close=[i for v,i in rank if v>=rank[0][0]-.025]
    pick=self.model.choose(q,[(i,self.index.docs[i]) for i in close],1)
    calls+=1
    if pick and 0<=pick[0]<len(close):
     v,i=rank[pick[0]];rank[pick[0]]=(v+.026,i)
  pairs=(pair for pair in product(*ranks) if len({i for _,i in pair})==len(pair))
  best=max(pairs,key=lambda p:sum(v for v,i in p),default=[])
  claims=[dict(source=i,text=self.index.docs[i]) for _,i in best]
  return dict(claims=claims,calls=s['calls']+calls,answer='\n'.join(c['text'] for c in claims) or REFUSAL)
