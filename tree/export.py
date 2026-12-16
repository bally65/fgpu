"""ANE draft head. Two common vocabulary bands, with output scores for 16 rows."""
from pathlib import Path
import sys,json
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
path=Path(sys.argv[1])/'model.safetensors'
with path.open('rb') as f:
    n=int.from_bytes(f.read(8),'little')
    header=json.loads(f.read(n))
idx=np.r_[0:8192,99000:107192]
def load(name):
    t=header['model.embed_tokens.'+name]
    a=np.memmap(path,mode='r',offset=8+n+t['data_offsets'][0],shape=tuple(t['shape']),dtype={'BF16':'<u2','U32':'<u4'}[t['dtype']])[idx]
    return a if t['dtype']=='U32' else (a.astype(np.uint32)<<16).view(np.float32)
q=((load('weight')[...,None]>>np.arange(0,32,4,dtype=np.uint32))&15).reshape(len(idx),16,64)
w=(q.astype(np.float32)*load('scales')[...,None]+load('biases')[...,None]).reshape(len(idx),1024).astype(np.float16)
@mb.program(input_specs=[mb.TensorSpec(shape=(1,1024,1,16),dtype=types.fp16)],opset_version=ct.target.macOS15)
def prog(x):
    return mb.conv(x=x,weight=w[:,:,None,None],name='scores')
m=ct.convert(prog,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,compute_units=ct.ComputeUnit.CPU_AND_NE)
plan=MLComputePlan.load_from_path(m.get_compiled_model_path(),compute_units=ct.ComputeUnit.CPU_AND_NE)
for op in plan.model_structure.program.functions['main'].block.operations:
    if op.operator_name!='const':
        u=plan.get_compute_device_usage_for_mlprogram_operation(op)
        print(op.operator_name,type(u.preferred_compute_device).__name__ if u else '?')
x=np.random.default_rng(19).normal(size=(1,1024,1,16)).astype('float16')
y=m.predict({'x':x})['scores'][0,:,0].astype('float32')
ref=w.astype('float32')@x[0,:,0].astype('float32')
err=np.linalg.norm(ref-y)/np.linalg.norm(ref)
print('relative L2',err,'top2 identical rows',sum(set(a)==set(b) for a,b in zip(y.argsort(0)[-2:].T,ref.argsort(0)[-2:].T)))
if not err<.01:raise ValueError('inaccurate head')
m.save(sys.argv[2])
