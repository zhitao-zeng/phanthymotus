"""Build a private TensorRT plan once from the installed graph, with content-checked provenance."""
import argparse
import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

ROOT=Path('/opt/vision-depth')
CONFIG={'fp16':True,'tf32':False,'workspace_mib':256,'builder_optimization_level':2}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    return h.hexdigest()

def hardware():
    cuda=ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so')
    device=ctypes.c_int()
    if cuda.cudaGetDevice(ctypes.byref(device)):raise RuntimeError('CUDA device unavailable')
    attrs=[]
    for arg in (75,76):
        res=ctypes.c_int()
        if cuda.cudaDeviceGetAttribute(ctypes.byref(res),arg,device):raise RuntimeError('CUDA architecture unavailable')
        attrs.append(res.value)
    return {'platform':platform.machine(),'compute_capability':attrs}

def load_plugin(path):
    lib=ctypes.CDLL(str(path),mode=ctypes.RTLD_GLOBAL)
    lib.depthart_selective_scan_trt_version.restype=ctypes.c_char_p
    if lib.depthart_selective_scan_trt_version()!=b'SelectiveScan-1':raise RuntimeError('unexpected scan ABI')
    return lib

def build(graph,libpath,trt,plan):
    lib=load_plugin(libpath)
    logger=trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger,'')
    builder=trt.Builder(logger)
    network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser=trt.OnnxParser(network,logger)
    if not parser.parse_from_file(str(graph.resolve())):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if network.num_inputs!=1 or network.num_outputs!=1 or network.get_input(0).name!='image' or network.get_output(0).name!='depth':
        raise ValueError('unexpected model inputs/outputs')
    cfg=builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,CONFIG['workspace_mib']<<20)
    cfg.builder_optimization_level=CONFIG['builder_optimization_level']
    cfg.set_flag(trt.BuilderFlag.FP16);cfg.clear_flag(trt.BuilderFlag.TF32)
    serialized=builder.build_serialized_network(network,cfg)
    if serialized is None:raise RuntimeError('TensorRT plan build failed')
    with plan.open('wb') as f:f.write(serialized)
    return lib

def ensure(root=ROOT,cache=None):
    import tensorrt as trt
    meta=json.loads((root/'decoder-assets.json').read_text())
    for item in meta.values():
        p=root/item['file']
        if p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:
            raise ValueError('installed model hash/bytes mismatch: '+str(p))
    binding={'graph_sha256':meta['model']['sha256'],'plugin_sha256':meta['plugin']['sha256'],
             'tensorrt':str(trt.__version__),'hardware':hardware(),'config':CONFIG}
    key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:24]
    cache=root/'plans' if cache is None else cache
    plan=cache/(key+'.engine');stamp=cache/(key+'.json')
    def valid():
        if not (plan.is_file() and stamp.is_file()):return False
        try:r=json.loads(stamp.read_text())
        except (OSError,ValueError):return False
        return r['binding']==binding and r['bytes']==plan.stat().st_size and r['sha256']==sha(plan)
    if valid():return plan
    cache.mkdir(exist_ok=True,parents=True)
    with (cache/(key+'.lock')).open('ab') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if valid():return plan
        with tempfile.TemporaryDirectory(dir=cache) as td:
            candidate=Path(td)/'new.engine'
            build(root/meta['model']['file'],root/meta['plugin']['file'],trt,candidate)
            rec={'binding':binding,'bytes':candidate.stat().st_size,'sha256':sha(candidate)}
            receipt=Path(td)/'receipt.json';receipt.write_text(json.dumps(rec,indent=2))
            os.replace(candidate,plan);os.replace(receipt,stamp)
    return plan

if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--cache',type=Path)
    args=parser.parse_args()
    print(ensure(args.root,args.cache),flush=True)
