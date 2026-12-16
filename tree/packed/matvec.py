import mlx.core as mx
psrc="""
    uint idx=thread_position_in_grid.x;
    uint k=idx*16;
    uint out=idx*17;
    float sum=0;
    for(int i=0;i<16;i+=4){
        auto v=x+k+i;
        sum+=v[0]+v[1]+v[2]+v[3];
        p[out+i]=float(v[0]);
        p[out+i+1]=float(v[1])/16;
        p[out+i+2]=float(v[2])/256;
        p[out+i+3]=float(v[3])/4096;
    }
    p[out+16]=sum;
"""
prep=mx.fast.metal_kernel(name='prep4',input_names=['x'],output_names=['p'],source=psrc)
src="""
    uint row=(thread_position_in_grid.x/32)*R;
    uint lane=thread_index_in_simdgroup;
    float acc[R][M]={};
    for(uint kk=lane;kk<K/16;kk+=32){
        float s[R],b[R];
        ushort4 words[R];
        for(int r=0;r<R;r++){
            uint offset=(row+r)*(K/16)+kk;
            words[r]=as_type<ushort4>(*((const device uint2 *)w+offset));
            s[r]=sc[offset/4]; b[r]=bi[offset/4];
        }
        for(int m=0;m<M;m++){
            const device float *x=p+(m*(K/16)+kk)*17;
            for(int r=0;r<R;r++){
                float z=0;
                for(int i=0;i<4;i++){
                    uint d=words[r][i];
                    z+=x[4*i]*(d&15)+x[4*i+1]*(d&240)+x[4*i+2]*(d&3840)+x[4*i+3]*(d&61440);
                }
                acc[r][m]+=s[r]*z+x[16]*b[r];
            }
        }
    }
    for(int r=0;r<R;r++)for(int m=0;m<M;m++){
        float val=simd_sum(acc[r][m]);
        if(lane==0)y[m*N+row+r]=T(val);
    }
"""
kernel=mx.fast.metal_kernel(name='preQ4',input_names=['p','w','sc','bi'],output_names=['y'],source=src)
def packed(x,l,r=2,group=64):
 k=x.shape[-1]; n=l.weight.shape[0]; m=x.size//k
 p=prep(inputs=[x],grid=(m*k//16,1,1),threadgroup=(128,1,1),output_shapes=[(m*k//16*17,)],output_dtypes=[mx.float32])[0]
 return kernel(inputs=[p,l.weight,l.scales,l.biases],template=[("T",x.dtype),("M",m),("K",k),("N",n),("R",r)],grid=(n//r*32,1,1),threadgroup=(group,1,1),output_shapes=[(*x.shape[:-1],n)],output_dtypes=[x.dtype])[0]
