"""Semantic entailment probability for a source (premise) and claim (hypothesis)."""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort

class Verifier:
    def __init__(self,path='verifier'):
        p=Path(path)
        self.tokenizer=Tokenizer.from_file(str(p/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=384)
        self.tokenizer.enable_padding(pad_id=1,pad_token='<pad>')
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=2
        opt.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(p/'full.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    def __call__(self,pairs):
        if not pairs:return []
        es=self.tokenizer.encode_batch(pairs)
        candidates={n:np.asarray([getattr(e,a) for e in es],dtype=np.int64) for n,a in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
        logits=self.session.run(None,{x.name:candidates[x.name] for x in self.session.get_inputs()})[0]
        probabilities=np.exp(logits-logits.max(axis=-1,keepdims=True))
        probabilities/=probabilities.sum(axis=-1,keepdims=True)
        return probabilities[:,0].tolist()
