from pathlib import Path
import re,unicodedata,fitz,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
def documents():
 return {p.name:p.read_bytes() for p in sorted(Path('data').glob('*')) if p.suffix.lower() in ('.pdf','.txt','.md')}
def normalize(s):return ' '.join(unicodedata.normalize('NFKC',s).split())
def chunks(files,size=700,overlap=100):
 if not 0<=overlap<size:raise ValueError('Некорректное перекрытие')
 out={}
 for name,data in files.items():
  if name.lower().endswith('.pdf'):
   with fitz.open(stream=data,filetype='pdf') as d:pages=[p.get_text() for p in d]
  else:pages=[data.decode('utf-8-sig')]
  for i,t in enumerate(pages,1):
   t=normalize(t)
   for n,start in enumerate(range(0,len(t),size-overlap),1):
    out[f'{name}:{i}:{n}']=t[start:start+size]
    if start+size>=len(t):break
 if not out:raise ValueError('В документах нет текста. Для сканов требуется OCR.')
 return out

class Index:
 def __init__(self,docs,encoder=None):
  self.docs=docs;self.ids=list(docs);self.encoder=encoder
  texts=[i.rsplit(':',2)[0].split(' - ',1)[-1].removesuffix('.pdf')+' '+docs[i] for i in self.ids]
  self.tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=18000)
  self.sparse=self.tf.fit_transform(texts)
  self.db=None
  if encoder:
   import faiss
   for i in range(0,len(texts),32):
    v=np.ascontiguousarray(encoder(texts[i:i+32]),dtype=np.float32);faiss.normalize_L2(v)
    if self.db is None:self.db=faiss.IndexFlatIP(v.shape[1])
    self.db.add(v)
 def search(self,q,k=5):
  lex=(self.sparse@self.tf.transform([q]).T).toarray().ravel()
  if self.db is None:scores=lex
  else:
   import faiss
   v=np.ascontiguousarray(self.encoder([q]),dtype=np.float32);faiss.normalize_L2(v)
   dense,inds=self.db.search(v,len(self.ids));scores=np.zeros(len(self.ids));scores[inds[0]]=dense[0]
   scores=.62*scores+.38*lex
  order=np.argsort(-scores,kind='stable')[:k]
  return [(self.ids[i],float(scores[i])) for i in order]
