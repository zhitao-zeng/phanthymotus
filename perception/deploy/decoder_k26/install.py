"""Install the self-contained Darvin bundle or reconstruct its graph from the public DepthART checkpoint."""
import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile
import numpy as np
from camera_fourier import fourier

HERE = Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def verify(path,item):
    if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
        raise ValueError('asset integrity failure: '+str(path))
    return path

def retrieve(item,folder,provided=None):
    if provided is not None:return verify(Path(provided),item)
    out=folder/item['file']
    for url in item['urls']:
        try:
            with urlopen(url,timeout=90) as reader,out.open('wb') as writer:
                shutil.copyfileobj(reader,writer)
            return verify(out,item)
        except (OSError,ValueError) as exc:
            last=exc
    raise RuntimeError('could not retrieve '+item['file']) from last

def rebuild(ckpt,out,recipe):
    literal=memoryview(lzma.decompress((HERE/'graph_literals.xz').read_bytes()))
    diff=memoryview(lzma.decompress((HERE/'camera_roundoff.xz').read_bytes()))
    cams={};cursor=0
    with np.load(HERE/'camera_grid.npz',allow_pickle=False) as grid:
        for i in range(1,5):
            v=fourier(grid['angles'+str(i)],grid['freq'+str(i)]).transpose(0,3,1,2)
            v=np.ascontiguousarray(v).view('<u4')
            correction=np.frombuffer(diff[cursor:cursor+v.nbytes],dtype='<u4').reshape(v.shape)
            cams[i]=(v^correction).tobytes()
            cursor+=v.nbytes
    assert cursor==len(diff)
    pos=0
    with zipfile.ZipFile(ckpt) as z, out.open('wb') as f:
        for n,kind,*desc in recipe['segments']:
            f.write(literal[pos:pos+n]);pos+=n
            if kind=='camera':
                f.write(cams[desc[0]])
            else:
                member,shape,index,parts,transpose=desc
                a=np.frombuffer(z.read(member),dtype='<f4').reshape(shape)
                if parts>1:a=np.split(a,parts)[index]
                f.write((a.T if transpose else a).tobytes())
        f.write(literal[pos:])
    verify(out,recipe['model'])

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--assets',type=Path,help='models/ from the extracted release')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--plugin',type=Path)
    p.add_argument('--dest',type=Path,default=Path('/opt/vision-depth'))
    args=p.parse_args()
    spec=json.loads((HERE/'recipe.json').read_text())
    args.dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dest) as td:
        tmp=Path(td); model=spec['model'];plugin=spec['plugin']
        if args.assets is None:
            cp=retrieve(spec['checkpoint'],tmp,args.checkpoint)
            graph=tmp/model['file'];rebuild(cp,graph,spec)
            lib=retrieve(plugin,tmp,args.plugin)
        else:
            graph=verify(args.assets/model['file'],model)
            lib=verify(args.assets/plugin['file'],plugin)
        for src,item in [(graph,model),(lib,plugin)]:
            staged=tmp/('staged-'+item['file'])
            shutil.copyfile(src,staged)
            verify(staged,item)
            os.replace(staged,args.dest/item['file'])
        # The runtime reads its engine key from this graph/ABI pair.
        meta={k:spec[k] for k in ('model','plugin')}
        stamp=tmp/'installed.json';stamp.write_text(json.dumps(meta,indent=2))
        os.replace(stamp,args.dest/'decoder-assets.json')
    print('installed',model['sha256'],plugin['sha256'])
if __name__=='__main__':main()
