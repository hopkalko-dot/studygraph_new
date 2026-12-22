"""One-time weights download; check SHA-256. No remote calls during inference."""
from pathlib import Path
import hashlib, urllib.request, subprocess, shutil

BASE='https://huggingface.co/'
FILES={
 'model.gguf':('Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf','74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'),
 'model15.gguf':('Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf','6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'),
 'encoder/tokenizer.json':('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/tokenizer.json','2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8'),
 'encoder/model_quint8_avx2.onnx':('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/onnx/model_quint8_avx2.onnx','98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f'),
 'verifier/full.onnx':('MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/resolve/main/onnx/model.onnx','79f8cda2b1230585a95ea0514a6f1bd21c5c986ba0529bb3261213a3e195fa6e'),
 'verifier/tokenizer.json':('onnx-community/multilingual-MiniLMv2-L6-mnli-xnli-ONNX/resolve/main/tokenizer.json','d0091a328b3441d754e481db5a390d7f3b8dabc6016869fd13ba350d23ddc4cd'),
}
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(generative=False):
    for name,(url,hash_) in FILES.items():
        if not generative and (name.startswith("verifier/") or name=="model15.gguf"):continue
        dest=Path(name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and digest(dest)==hash_: 
            print('OK',name);continue
        tmp=dest.with_suffix(dest.suffix+'.part')
        print('Загрузка',name,flush=True)
        if shutil.which('curl'):
            subprocess.run(['curl','-fL','--retry','2',BASE+url,'-o',str(tmp)],check=True)
        else:
            urllib.request.urlretrieve(BASE+url,tmp)
        if digest(tmp)!=hash_:raise ValueError(f'Некорректная контрольная сумма {name}')
        tmp.replace(dest)
if __name__=='__main__':
    import sys
    download('--generative' in sys.argv)
