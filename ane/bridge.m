// Optional framework adapter. No private APIs. Input is token-major FP16.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <math.h>
static MLModel *model;
static MLMultiArray *x;
static MLDictionaryFeatureProvider *provider;
int fg_load(const char *path, int cpu) {
  @autoreleasepool {
    NSError *e=nil;
    MLModelConfiguration *cfg=[MLModelConfiguration new];
    cfg.computeUnits=cpu ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
    NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    model=[MLModel modelWithContentsOfURL:url configuration:cfg error:&e];
    if(!model){ NSLog(@"load: %@",e);return 1; }
    x=[[MLMultiArray alloc] initWithShape:@[@1,@1024,@1,@64] dataType:MLMultiArrayDataTypeFloat16 error:&e];
    if(!x || x.strides[1].intValue!=64 || x.strides[3].intValue!=1) return 2;
    provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&e];
    return provider ? 0 : 3;
  }
}
int fg_predict(const __fp16 *src, float *dst, int n) {
  @autoreleasepool {
    if(!model || n<1 || n>64) return 1;
    __fp16 *a=x.dataPointer;
    memset(a,0,64*1024*2);
    for(int t=0;t<n;t++)for(int i=0;i<1024;i++)a[i*64+t]=src[t*1024+i];
    NSError *e=nil;
    id<MLFeatureProvider> res=[model predictionFromFeatures:provider error:&e];
    MLMultiArray *y=[res featureValueForName:@"result"].multiArrayValue;
    if(!y || y.dataType!=MLMultiArrayDataTypeFloat16 ||
        ![y.shape isEqualToArray:x.shape]){NSLog(@"predict: %@",e);return 2;}
    const __fp16 *v=y.dataPointer;
    long si=y.strides[1].longValue,st=y.strides[3].longValue;
    for(int t=0;t<n;t++)for(int i=0;i<1024;i++){
       float f=v[si*i+st*t];
       if(!isfinite(f)) return 3;
       dst[t*1024+i]=f;
    }
    return 0;
  }
}
