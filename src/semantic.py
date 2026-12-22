"""Local MiniLM embeddings using ONNX Runtime. No Torch or server required."""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort

class Encoder:
    def __init__(self, path='encoder'):
        path=Path(path)
        self.tokenizer=Tokenizer.from_file(str(path/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id('<pad>'),pad_token='<pad>')
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=2
        opt.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path/'model_quint8_avx2.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    def __call__(self,texts):
        e=self.tokenizer.encode_batch(list(texts))
        ids=np.asarray([x.ids for x in e],dtype=np.int64)
        mask=np.asarray([x.attention_mask for x in e],dtype=np.int64)
        types=np.asarray([x.type_ids for x in e],dtype=np.int64)
        values=self.session.run(None,{'input_ids':ids,'attention_mask':mask,'token_type_ids':types})[0]
        return (values*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True).clip(min=1)

def encoder():
    return Encoder()

if __name__=='__main__':
    from download import download
    download()
    print(Encoder()(['hello','привет']).shape)
