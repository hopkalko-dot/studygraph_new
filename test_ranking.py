import unittest
from src.ingestion import Index
from src.graph import StudyGraph
from src.ranking import Evidence

class EvidenceTests(unittest.TestCase):
 def setUp(self):
  self.docs={'a:1:1':'Теорема о пределах функции','b:2:1':'Правило сложения векторов'}
  idx=Index(self.docs)
  self.pipe=StudyGraph(idx,Evidence(idx))
 def test_two_sources(self):
  r=self.pipe.run('сложение векторов; пределы функции',True)
  self.assertEqual([c['source'] for c in r['claims']],['b:2:1','a:1:1'])
  self.assertEqual(r['calls'],0)
  for c in r['claims']:self.assertEqual(self.docs[c['source']],c['text'])
 def test_missing(self):
  for mode in [True,False]:self.assertFalse(self.pipe.run('кабинет ректора',mode)['claims'])
 def test_partial(self):
  self.assertFalse(self.pipe.run('пределы функции; кабинет ректора',True)['claims'])
 def test_budget(self):
  r=self.pipe.run('кабинет ректора',True)
  self.assertEqual(len(r['trace']),3)
