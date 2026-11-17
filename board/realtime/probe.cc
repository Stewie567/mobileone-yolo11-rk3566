#include <initializer_list>
#include <cstdio>
#include "rknn_api.h"
int main(int argc,char**argv){
 if(argc!=2)return 2;rknn_context c=0;int r=rknn_init(&c,argv[1],0,0,nullptr);if(r)return 3;
 rknn_sdk_version v{};rknn_query(c,RKNN_QUERY_SDK_VERSION,&v,sizeof(v));printf("SDK=%s DRIVER=%s\n",v.api_version,v.drv_version);
 for(auto q:{RKNN_QUERY_INPUT_ATTR,RKNN_QUERY_NATIVE_INPUT_ATTR,RKNN_QUERY_NATIVE_NHWC_INPUT_ATTR}){
 rknn_tensor_attr a{};r=rknn_query(c,q,&a,sizeof(a));printf("query=%d ret=%d name=%s dims=%d,%d,%d,%d,%d n=%d type=%s fmt=%s qnt=%d zp=%d scale=%.10g size=%d stride=%d,%d withstride=%d\n",q,r,a.name,a.dims[0],a.dims[1],a.dims[2],a.dims[3],a.dims[4],a.n_elems,get_type_string(a.type),get_format_string(a.fmt),a.qnt_type,a.zp,a.scale,a.size,a.w_stride,a.h_stride,a.size_with_stride);
 }rknn_destroy(c);
}
