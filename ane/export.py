"""Export the Qwen3-0.6B 4-bit first MLP to a fixed 64-position Core ML block."""
import json,struct,sys
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan

path=Path(sys.argv[1])/'model.safetensors'
with path.open('rb') as f:
    size=struct.unpack('<Q',f.read(8))[0]
    header=json.loads(f.read(size))

def tensor(key):
    meta=header['model.layers.0.mlp.'+key]
    dtype={'U32':'<u4','BF16':'<u2'}[meta['dtype']]
    data=np.memmap(path,mode='r',dtype=dtype,offset=8+size+meta['data_offsets'][0],shape=tuple(meta['shape']))
    if meta['dtype']=='BF16':
        return (data.astype('uint32')<<16).view('float32')
    return data

def weight(name):
    prefix=name+'_proj.'
    w=tensor(prefix+'weight')
    q=((w[...,None]>>np.arange(0,32,4,dtype=np.uint32))&15).reshape(len(w),-1,64)
    f=q.astype('float32')*tensor(prefix+'scales')[...,None]+tensor(prefix+'biases')[...,None]
    return f.reshape(len(w),-1,1,1).astype('float16')

g,u,d=map(weight,['gate','up','down'])
assert g.shape==u.shape==(3072,1024,1,1) and d.shape==(1024,3072,1,1)
@mb.program(input_specs=[mb.TensorSpec(shape=(1,1024,1,64),dtype=types.fp16)],opset_version=ct.target.macOS15)
def prog(x):
    gate=mb.conv(x=x,weight=g)
    up=mb.conv(x=x,weight=u)
    half=mb.mul(x=gate,y=np.float16(0.5))
    silu=mb.mul(x=half,y=mb.add(x=mb.tanh(x=half),y=np.float16(1)))
    return mb.conv(x=mb.mul(x=silu,y=up),weight=d,name='result')

m=ct.convert(prog,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
             compute_units=ct.ComputeUnit.CPU_AND_NE)
print(m.get_spec().description)
m.save(sys.argv[2])
plan=MLComputePlan.load_from_path(m.get_compiled_model_path(),compute_units=ct.ComputeUnit.CPU_AND_NE)
for op in plan.model_structure.program.functions['main'].block.operations:
    if op.operator_name=='const': continue
    usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
    print(op.operator_name,type(usage.preferred_compute_device).__name__ if usage else 'unknown')
x=np.random.default_rng(0).normal(0,0.3,size=(1,1024,1,64)).astype('float16')
def proj(w,z):
    return w[:,:,0,0].astype('float32')@z
z=x[0,:,0,:].astype('float32')
gate=proj(g,z)
ref=proj(d,(gate/(1+np.exp(-gate)))*proj(u,z))
out=m.predict({'x':x})['result'][0,:,0,:].astype('float32')
err=np.linalg.norm(ref-out)/np.linalg.norm(ref)
print('relative L2',err,'max abs',np.max(np.abs(ref-out)))
if not err<0.03: raise RuntimeError('numerical check failed')
