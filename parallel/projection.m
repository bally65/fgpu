#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
static MLModel *model;
static MLMultiArray *x;
static MLDictionaryFeatureProvider *input;
int load_projector(const char *path, int cpu) {
 @autoreleasepool {
    MLModelConfiguration *cfg=[MLModelConfiguration new];
    cfg.computeUnits=cpu ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
    NSError *err=nil;
    model=[MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]]
                         configuration:cfg error:&err];
    if (!model) { NSLog(@"%@",err); return 1; }
    x=[[MLMultiArray alloc] initWithShape:@[@1,@8192,@1,@16] dataType:MLMultiArrayDataTypeFloat16 error:&err];
    if (!x || x.strides[1].intValue!=16 || x.strides[3].intValue!=1) return 2;
    input=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&err];
    return input ? 0 : 3;
 }
}
int project_block(const void *src, void *dst) {
 @autoreleasepool {
    memcpy(x.dataPointer,src,8192*16*2);
    NSError *err=nil;
    id<MLFeatureProvider> pred=[model predictionFromFeatures:input error:&err];
    MLMultiArray *y=[pred featureValueForName:@"result"].multiArrayValue;
    if (!y || y.dataType!=MLMultiArrayDataTypeFloat16 || ![y.shape isEqualToArray:@[@1,@4096,@1,@16]]) {NSLog(@"%@",err);return 4;}
    const __fp16 *v=y.dataPointer;
    long si=y.strides[1].longValue, st=y.strides[3].longValue;
    for (int i=0;i<4096;i++) for(int t=0;t<16;t++)
      ((__fp16 *)dst)[16*i+t]=v[i*si+t*st];
    return 0;
 }
}
