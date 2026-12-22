import unittest,json,tempfile
from pathlib import Path
from src.ingestion import chunks,Index,documents
from src.graph import StudyGraph
from src.agents import Profile,REFUSAL
from eval.run import metrics
class Fixed:
 def choose(self,q,items,num):return list(range(min(num,len(items))))
class Reject:
 def choose(self,q,items,num):return []
class Tests(unittest.TestCase):
 def test_course(self):
  docs=chunks(documents());rows=json.loads(Path('eval/questions.json').read_text(encoding='utf8'))
  self.assertEqual(len(documents()),31);self.assertEqual(len(rows),100)
  for r in rows:
   for fact in r['facts']:
    self.assertTrue(fact['gold'])
    for i in fact['gold']:self.assertIn(fact['anchor'].lower(),docs[i].lower())
 def test_chunks(self):
  self.assertEqual(list(chunks({'a.md':b'abcdefg'},4,1).values()),['abcd','defg'])
  with self.assertRaises(ValueError):chunks({'x.txt':b''})
 def test_baseline(self):
  pipe=StudyGraph(Index({'a:1:1':'производная функции','b:1:1':'матрица'}),Fixed())
  r=pipe.run('производная',False)
  self.assertEqual(len(r['trace']),1);self.assertFalse(r['memory_updated'])
 def test_loop(self):
  pipe=StudyGraph(Index({'a:1:1':'производная функции','b:1:1':'матрица'}),Reject())
  r=pipe.run('производная',True)
  self.assertEqual(len(r['trace']),3);self.assertEqual(r['answer'],REFUSAL);self.assertTrue(r['memory_updated'])
 def test_budget(self):
  idx=Index({f'a:{i}:1':f'вектор {i}' for i in range(10)})
  r=StudyGraph(idx,Fixed()).run('вектор; вектор',True)
  self.assertLessEqual(len(r['ids']),5);self.assertLessEqual(len(r['trace']),3)
 def test_profile(self):
  with tempfile.TemporaryDirectory(dir='.') as tmp:
   p=Path(tmp)/'profile.json';a=Profile(p);a.feedback('матрицы');a.update('вопрос',[],True)
   b=Profile(p);self.assertIn('матрицы',b.tip());self.assertEqual(len(b.data['history']),1)
 def test_metrics(self):
  row=dict(facts=[{'gold':['x'],'anchor':'a'}],claims=[{'source':'x','text':'a','exact':True}],ids=['x'],pool=['x'],ms=1,calls=1,trace=[{}])
  a=metrics([row]);self.assertEqual(a['correctness'],1);self.assertEqual(a['unsupported'],0);self.assertIsNone(a['refusal'])
 def test_pdf(self):
  import fitz
  d=fitz.open();p=d.new_page();p.insert_text((50,50),'Example PDF')
  out=chunks({'demo.pdf':d.tobytes()})
  self.assertEqual(out['demo.pdf:1:1'],'Example PDF')
if __name__=='__main__':unittest.main()
