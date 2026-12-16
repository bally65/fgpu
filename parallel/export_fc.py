"""Core ML partial FC projection of two early Qwen3 features for DFlash."""
import sys
import numpy as np
from weights import Weights
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan

w=Weights(sys.argv[1]).array('fc.weight')
w=(w[:,:8192].astype('uint32')<<16).view('float32').astype('float16')
@mb.program(input_specs=[mb.TensorSpec(shape=(1,8192,1,16),dtype=types.fp16)],opset_version=ct.target.macOS15)
def prog(x):
    return mb.conv(x=x,weight=w[:,:,None,None],name='result')
m=ct.convert(prog,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,compute_units=ct.ComputeUnit.CPU_AND_NE)
plan=MLComputePlan.load_from_path(m.get_compiled_model_path(),compute_units=ct.ComputeUnit.CPU_AND_NE)
for op in plan.model_structure.program.functions['main'].block.operations:
    if op.operator_name!='const':
        u=plan.get_compute_device_usage_for_mlprogram_operation(op)
        print(op.operator_name,type(u.preferred_compute_device).__name__ if u else '?')
x=np.random.default_rng(1).normal(0,.2,(1,8192,1,16)).astype('float16')
pred=m.predict({'x':x})['result'][0,:,0].astype('float32')
ref=w.astype('float32')@x[0,:,0].astype('float32')
err=np.linalg.norm(pred-ref)/np.linalg.norm(ref)
print('projection rel L2',err)
if not err<.05:raise ValueError('inaccurate projection')
m.save(sys.argv[2])
