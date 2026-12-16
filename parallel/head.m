#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <fenv.h>
static MLModel *model;
static MLMultiArray *x;
static MLDictionaryFeatureProvider *input;
int head_load(const char *path) {
 @autoreleasepool {
    MLModelConfiguration *cfg=[MLModelConfiguration new];
    cfg.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    NSError *err=nil;
    // A successful Core ML load can leave a host divide-by-zero flag set.
    int prior=fetestexcept(FE_DIVBYZERO);
    model=[MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]]
                         configuration:cfg error:&err];
    if (!model) { NSLog(@"%@",err);return 1; }
    x=[[MLMultiArray alloc] initWithShape:@[@1,@1024,@1,@16] dataType:MLMultiArrayDataTypeFloat16 error:&err];
    if (!x || x.strides[1].intValue!=16 || x.strides[3].intValue!=1) return 2;
    memset(x.dataPointer,0,1024*16*2);
    input=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&err];
    if(input && !prior) feclearexcept(FE_DIVBYZERO);
    return input ? 0 : 3;
 }
}
int head_predict(const float *src,float *score) {
 @autoreleasepool {
    __fp16 *v=x.dataPointer;
    // Narrowing tiny finite activations to FP16 may underflow. Keep the
    // original rounding and reject nonfinite or out-of-range input.
    int prior=fetestexcept(FE_UNDERFLOW);
    for(int i=0;i<1024;i++){
       if(!isfinite(src[i]) || fabsf(src[i])>65504.f) return -1;
       v[i*16]=src[i];
    }
    if(!prior) feclearexcept(FE_UNDERFLOW);
    NSError *err=nil;
    id<MLFeatureProvider> pred=[model predictionFromFeatures:input error:&err];
    MLMultiArray *y=[pred featureValueForName:@"result"].multiArrayValue;
    if (!y || y.dataType!=MLMultiArrayDataTypeFloat16 || ![y.shape isEqualToArray:@[@1,@4096,@1,@16]])return -1;
    const __fp16 *a=y.dataPointer;
    long si=y.strides[1].longValue;
    int best=-1;
    for(int i=0;i<4096;i++){
       float f=a[si*i];
       if (!isfinite(f))return -1;
       if (best==-1 || f>*score){best=i;*score=f;}
    }
    return best;
 }
}
