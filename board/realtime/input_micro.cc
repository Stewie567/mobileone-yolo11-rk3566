#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <time.h>
#include "yolo11.h"
#include "image_utils.h"
static double cpu(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1000.+t.tv_nsec/1e6;}
int main(int argc,char**argv){if(argc!=4)return 2;rknn_app_context_t ctx{};if(init_yolo11_model(argv[1],&ctx))return 3;image_buffer_t src{},dst{};letterbox_t lb{};if(read_image(argv[2],&src))return 4;dst.width=640;dst.height=640;dst.format=IMAGE_FORMAT_RGB888;dst.size=get_image_size(&dst);dst.virt_addr=(unsigned char*)malloc(dst.size);if(convert_image_with_letterbox(&src,&dst,&lb,114))return 5;rknn_input in{};in.index=0;in.buf=dst.virt_addr;in.size=dst.size;in.type=RKNN_TENSOR_UINT8;in.fmt=RKNN_TENSOR_NHWC;
FILE*f=fopen(argv[3],"wx");if(!f)return 6;fprintf(f,"call,wall_ms,thread_cpu_ms\n");for(int i=0;i<101;i++){auto t=std::chrono::steady_clock::now();double c=cpu();int ret=rknn_inputs_set(ctx.rknn_ctx,1,&in);double d=cpu()-c;double w=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();if(ret)return 7;fprintf(f,"%d,%.9f,%.9f\n",i,w,d);}fclose(f);free(src.virt_addr);free(dst.virt_addr);release_yolo11_model(&ctx);printf("COMPLETE 101 input sets, NO rknn_run invoked\n");}
