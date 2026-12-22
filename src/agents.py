import re,json,time
from collections import Counter
from pathlib import Path
from typing import TypedDict

REFUSAL='В найденных материалах недостаточно подтверждений для ответа.'
STOP=set('что такое как какой какая какие какого каких чем чему где когда для при это если или либо между имеет нужно можно найти определить формула вычислить расскажи объясни назови сформулируй укажи чему равен равна равны называется называют'.split())
def tokens(q):return {w[:5] for w in re.findall('[а-яёa-z0-9]+',q.lower()) if len(w)>2 and w not in STOP}
def split(q):
 p=[x.strip(' ?.') for x in re.split(r';|\?\s*(?=\S)|\s+и\s+(?=(?:как|что|какое|какая|какие|когда|чем|при|сформулируй|назови)\b)',q,flags=re.I) if x.strip(' ?.')]
 return p[:2]
def page(i):return i.rsplit(':',1)[0]
def snippet(q,t,limit=250):
 words=tokens(q)
 if len(t)<=limit:return t
 positions=[m.start() for m in re.finditer(r'\w+',t.lower()) if m.group()[:5] in words]
 start=max(0,(positions[0] if positions else 0)-35)
 return t[start:start+limit]

class LocalLLM:
 def __init__(self,path='model.gguf'):
  from llama_cpp import Llama,LlamaGrammar
  self.model=Llama(model_path=path,n_ctx=4096,n_threads=5,temperature=0,verbose=False,seed=42)
  self.single=LlamaGrammar.from_string('root ::= [1-5]',verbose=False)
  self.pair=LlamaGrammar.from_string('root ::= [1-5] "," [1-5]',verbose=False)
 def choose(self,q,items,num):
  
  if not items:return []
  docs='\n'.join(f'{j}. {i.split(" - ",1)[-1].split(".pdf")[0]}: {snippet(q,t,190)}' for j,(i,t) in enumerate(items,1))
  prompt='<|im_start|>system\nВыбери '+('номер лучшей цитаты' if num==1 else 'два номера цитат для двух частей вопроса через запятую')+'. Только номера.<|im_end|>\n<|im_start|>user\nВопрос: '+q+'\nЦитаты:\n'+docs+'<|im_end|>\n<|im_start|>assistant\n'
  self.model.reset()
  r=self.model(prompt,grammar=self.single if num==1 else self.pair,max_tokens=1 if num==1 else 3,temperature=0)['choices'][0]['text']
  return [int(x)-1 for x in dict.fromkeys(re.findall('[1-5]',r)) if int(x)<=len(items)]

class Profile:
 def __init__(self,path=None):
  self.path=Path(path) if path else None
  self.data={'history':[],'review':{}}
  if self.path and self.path.exists():
   self.data=json.loads(self.path.read_text(encoding='utf8'))
 def update(self,q,claims,refusal):
  topics=list(dict.fromkeys(i['source'].split(' - ',1)[-1].split('.pdf')[0] for i in claims))
  self.data['history'].append({'question':q,'topics':topics,'refusal':refusal})
  self.data['history']=self.data['history'][-100:]
  if self.path:self.save()
 def feedback(self,topic):
  self.data['review'][topic]=self.data['review'].get(topic,0)+1
  if self.path:self.save()
 def save(self):
  self.path.parent.mkdir(parents=True,exist_ok=True)
  tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(self.path)
 def tip(self):
  review=self.data['review']
  return 'Рекомендуем повторить: '+', '.join(sorted(review,key=review.get,reverse=True)[:3]) if review else 'Отмечайте сложные темы после ответа, чтобы получить рекомендации.'

class AgentState(TypedDict,total=False):
 question:str;plan:list;query:str;trace:list;ids:list;pool:list;claims:list;calls:int;iteration:int;critique:str;ok:bool;answer:str;memory_context:str;memory_updated:bool

def planner_agent(s):
 parts=split(s['question'])
 return {'plan':parts,'query':parts[0]}

def retriever_agent(s,index):
 hits=index.search(s['query']);trace=s['trace']+[dict(query=s['query'],hits=[i for i,_ in hits],scores=[v for _,v in hits])]
 pool=list(dict.fromkeys(i for t in trace for i in t['hits']))
 scores=Counter()
 
 for t in trace:
  for rank,i in enumerate(t['hits'],1):scores[i]+=1/(10+rank)
 ids=list(dict.fromkeys([t['hits'][0] for t in trace if t['hits']]+[i for i,v in scores.most_common()]))[:5]
 return dict(trace=trace,ids=ids,pool=pool,iteration=len(trace))

def synthesizer_agent(s,index,llm):
 ids=s['ids'];qwords=tokens(s['question']);eligible=bool(ids) and (not qwords or max(len(qwords & tokens(index.docs[i]))/len(qwords) for i in ids)>=.23)
 picks=llm.choose(s['question'],[(i,index.docs[i]) for i in ids],len(s['plan'])) if eligible else []
 claims=[dict(source=ids[j],text=index.docs[ids[j]]) for j in picks if 0<=j<len(ids)]
 return dict(claims=claims,calls=s['calls']+int(eligible),answer='\n'.join(c['text'] for c in claims) or REFUSAL)

def critic_agent(s,index):
 
 qs=s['plan'];claims=s['claims'];texts=[c['text'] for c in claims]
 cover=[]
 for q in qs:
  terms=tokens(q)
  cover.append(max([len(terms&tokens(t))/max(len(terms),1) for t in texts] or [0]))
 
 provenance=all(c['text']==index.docs.get(c['source']) for c in claims)
 enough=bool(claims) and provenance and all(v>=.35 for v in cover) and (len(qs)==1 or len({page(c['source']) for c in claims})>=2)
 
 enough=enough and (len(qs)==1 or s['iteration']>=2)
 reason='Подтверждения и покрытие достаточны (эвристика)' if enough else 'Недостаточно подтверждений для всех частей; покрытие '+str([round(v,2) for v in cover])
 return dict(ok=enough,critique=reason)

def memory_agent(s,profile):
 claims=s['claims'] if s['ok'] else []
 profile.update(s['question'],claims,not claims)
 return dict(claims=claims,answer='\n'.join(c['text'] for c in claims) or REFUSAL,memory_context=profile.tip(),memory_updated=True)
