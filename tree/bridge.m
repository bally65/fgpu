#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <fenv.h>
static MLModel *model;
static MLMultiArray *x;
static MLDictionaryFeatureProvider *input;
int branches_open(const char *path) {
 @autoreleasepool {
    MLModelConfiguration *cfg=[MLModelConfiguration new];
    cfg.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    NSError *err=nil;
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
int branches_scores(const float *src, float *scores, int rows) {
 @autoreleasepool {
    __fp16 *v=x.dataPointer;
    int prior=fetestexcept(FE_UNDERFLOW);
    if(rows<1 || rows>2)return -1;
    for(int i=0;i<1024*rows;i++){
       if(!isfinite(src[i]) || fabsf(src[i])>65504.f) return -1;
       v[(i%1024)*16+i/1024]=src[i];
    }
    if(!prior) feclearexcept(FE_UNDERFLOW);
    NSError *err=nil;
    id<MLFeatureProvider> pred=[model predictionFromFeatures:input error:&err];
    MLMultiArray *y=[pred featureValueForName:@"scores"].multiArrayValue;
    if (!y || y.dataType!=MLMultiArrayDataTypeFloat16 || ![y.shape isEqualToArray:@[@1,@16384,@1,@16]])return -1;
    const __fp16 *a=y.dataPointer;
    long si=y.strides[1].longValue;
    long st=y.strides[3].longValue;
    for(int i=0;i<16384*rows;i++){
       float f=a[si*(i%16384)+st*(i/16384)];
       if (!isfinite(f))return -1;
       scores[i]=f;
    }
    return 0;
 }
}
