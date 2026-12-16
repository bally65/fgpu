"""Export the first 4096 rows of the local Qwen3-0.6B tied vocabulary."""
import json,struct,sys
import numpy as np
from pathlib import Path
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
p=Path(sys.argv[1])/'model.safetensors'
with p.open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0]
    h=json.loads(f.read(n))

def get(name):
    m=h['model.embed_tokens.'+name]
    a=np.memmap(p,mode='r',offset=8+n+m['data_offsets'][0],shape=tuple(m['shape']),dtype={'U32':'<u4','BF16':'<u2'}[m['dtype']])[:4096]
    return (a.astype('uint32')<<16).view('float32') if m['dtype']=='BF16' else a

q=((get('weight')[...,None]>>np.arange(0,32,4,dtype=np.uint32))&15).reshape(4096,16,64)
w=(q.astype('float32')*get('scales')[...,None]+get('biases')[...,None]).reshape(4096,1024).astype('float16')
@mb.program(input_specs=[mb.TensorSpec(shape=(1,1024,1,16),dtype=types.fp16)],opset_version=ct.target.macOS15)
def prog(x):
    return mb.conv(x=x,weight=w[:,:,None,None],name='result')
m=ct.convert(prog,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,compute_units=ct.ComputeUnit.CPU_AND_NE)
plan=MLComputePlan.load_from_path(m.get_compiled_model_path(),compute_units=ct.ComputeUnit.CPU_AND_NE)
for op in plan.model_structure.program.functions['main'].block.operations:
    if op.operator_name!='const':
        u=plan.get_compute_device_usage_for_mlprogram_operation(op)
        print(op.operator_name,type(u.preferred_compute_device).__name__ if u else '?')
x=np.random.default_rng(1).normal(size=(1,1024,1,16)).astype('float16')
y=m.predict({'x':x})['result'][0,:,0].astype('float32')
ref=w.astype('float32')@x[0,:,0].astype('float32')
err=np.linalg.norm(ref-y)/np.linalg.norm(ref)
print('head rel L2',err)
if not err<.05:raise ValueError('head failed')
m.save(sys.argv[2])
