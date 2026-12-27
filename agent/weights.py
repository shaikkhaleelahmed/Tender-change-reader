"""Download only the specified Apache-2.0 ONNX weights and tokenizer. Never execute remote code."""
from pathlib import Path
import hashlib
import urllib.request

REV = '311454e83bc784267fd7eef5940ee854144abbec'
ROOT = Path(__file__).resolve().parent / 'model'
FILES = {
    'tokenizer.json': (2422164,'188313c03c392a12933ea908d0a8b73b043236aa'),
    'onnx/encoder_model_quantized.onnx': (35759127,'968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90'),
    'onnx/decoder_model_quantized.onnx': (58943318,'7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216')
}
def valid(data,name):
    size, digest = FILES[name]
    actual = hashlib.sha256(data).hexdigest() if len(digest)==64 else hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    return len(data)==size and actual==digest

def verify(fetch=False):
    for name,(size,_) in FILES.items():
        target=ROOT/Path(name).name
        if target.is_file() and valid(target.read_bytes(),name):continue
        if not fetch: raise RuntimeError('Run python weights.py to prepare verified model files')
        url=f'https://huggingface.co/Xenova/flan-t5-small/resolve/{REV}/{name}'
        with urllib.request.urlopen(url,timeout=180) as response:
            data=response.read(size+1)
        if not valid(data,name):raise ValueError('Unexpected size or digest for '+name)
        ROOT.mkdir(exist_ok=True)
        target.write_bytes(data)
        print('Verified',name,len(data),flush=True)
if __name__=='__main__':verify(fetch=True)
