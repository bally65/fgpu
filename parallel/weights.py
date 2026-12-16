"""Pinned DFlash tensor file. No external modeling code is loaded."""
from pathlib import Path
import hashlib,os,sys,subprocess
import numpy as np
import json

REV='9b41424b7109f9c5413454f481b09a82b85333f4'
SHA='c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080'
URL=f'https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/resolve/{REV}/model.safetensors'
def check(path):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('unexpected checkpoint hash')
class Weights:
    def __init__(self,path):
        self.path=Path(path)
        with self.path.open('rb') as f:
            n=int.from_bytes(f.read(8),'little')
            if n!=6232:raise ValueError('wrong model')
            self.offset=n+8
            self.meta=json.loads(f.read(n))
        if self.path.stat().st_size!=2097259104:raise ValueError('incomplete checkpoint')

    def array(self,key):
        m=self.meta[key]
        if m['dtype']!='BF16':raise ValueError(key)
        return np.memmap(self.path,mode='r',dtype='<u2',offset=self.offset+m['data_offsets'][0],shape=tuple(m['shape']))

if __name__=='__main__':
    path=Path(sys.argv[1])
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=str(path)+'.part'
        subprocess.run(['curl','-fL','--retry','3','-C','-',URL,'-o',tmp],check=True)
        check(tmp)
        os.replace(tmp,path)
    else:check(path)
    print('Verified',SHA)
