// Timed derivative of the audited RKNN Model Zoo batch path.
// Decoded RGB inputs are all preloaded; timing excludes input decoding and file I/O.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>
#include "yolo11.h"
#include "image_utils.h"

int profiled_inference(rknn_app_context_t*, image_buffer_t*, object_detect_result_list*, double*);
using Clock=std::chrono::steady_clock;
static std::string stem(std::string n){return n.substr(0,n.find_last_of('.'));}
static bool is_image(const std::string& n){auto p=n.find_last_of('.'); if(p==std::string::npos)return false;auto e=n.substr(p);return e==".jpg"||e==".jpeg"||e==".png"||e==".bmp";}
static int save(const std::string& path,const image_buffer_t& img,const object_detect_result_list& r){
    FILE* f=fopen(path.c_str(),"wx");if(!f)return -1;
    float W=img.width,H=img.height;
    for(int i=0;i<r.count;i++){
        const auto& d=r.results[i];
        float x1=std::max(0.f,std::min((float)d.box.left,W)),y1=std::max(0.f,std::min((float)d.box.top,H));
        float x2=std::max(0.f,std::min((float)d.box.right,W)),y2=std::max(0.f,std::min((float)d.box.bottom,H));
        float bw=x2-x1,bh=y2-y1;if(bw<=0||bh<=0)continue;
        fprintf(f,"%d %.8f %.8f %.8f %.8f %.8f\n",d.cls_id,d.prop,(x1+x2)*.5f/W,(y1+y2)*.5f/H,bw/W,bh/H);
    }
    return fclose(f);
}
int main(int argc,char**argv){
    if(argc!=5){fprintf(stderr,"Usage: model image_dir fresh_output_dir warmup\n");return 2;}
    int warmup=atoi(argv[4]);if(warmup<0)return 2;
    std::string out=argv[3];if(mkdir(out.c_str(),0755)!=0){perror("fresh output directory");return 3;}
    if(mkdir((out+"/predictions").c_str(),0755)!=0)return 3;
    std::vector<std::string> names;DIR* d=opendir(argv[2]);if(!d)return 4;
    while(auto e=readdir(d)){if(is_image(e->d_name))names.emplace_back(e->d_name);}closedir(d);
    std::sort(names.begin(),names.end());if(names.size()!=234){fprintf(stderr,"Expected 234 inputs\n");return 5;}
    std::vector<image_buffer_t> images(names.size());size_t bytes=0;
    for(size_t i=0;i<names.size();i++){
        memset(&images[i],0,sizeof(image_buffer_t));
        if(read_image((std::string(argv[2])+"/"+names[i]).c_str(),&images[i])!=0)return 6;
        bytes+=images[i].size;
    }
    printf("PRELOADED images=%zu bytes=%zu classes=%d conf=%g nms=%g max_det=%d warmup=%d\n",names.size(),bytes,OBJ_CLASS_NUM,double(BOX_THRESH),double(NMS_THRESH),OBJ_NUMB_MAX_SIZE,warmup);
    rknn_app_context_t ctx{};if(init_post_process()!=0)return 7;
    if(init_yolo11_model(argv[1],&ctx)!=0)return 8;
    rknn_sdk_version version{};
    if(rknn_query(ctx.rknn_ctx,RKNN_QUERY_SDK_VERSION,&version,sizeof(version))!=0)return 9;
    printf("SDK=%s DRIVER=%s CLOCK_STEADY=%d\n",version.api_version,version.drv_version,int(Clock::is_steady));
    object_detect_result_list tmp{};double ms[6];
    for(int i=0;i<warmup;i++)if(profiled_inference(&ctx,&images[i%images.size()],&tmp,ms)!=0)return 10;
    struct Row{double phases[6];double total;object_detect_result_list results;};
    std::vector<Row> rows(images.size());
    auto loop0=Clock::now();
    for(size_t i=0;i<images.size();i++){
        auto t0=Clock::now();
        int ret=profiled_inference(&ctx,&images[i],&rows[i].results,rows[i].phases);
        auto t1=Clock::now();rows[i].total=std::chrono::duration<double,std::milli>(t1-t0).count();
        if(ret!=0){fprintf(stderr,"Inference failed image=%s ret=%d\n",names[i].c_str(),ret);return 11;}
    }
    double wall=std::chrono::duration<double,std::milli>(Clock::now()-loop0).count();
    FILE*f=fopen((out+"/timings.csv").c_str(),"wx");if(!f)return 12;
    fprintf(f,"index,image,preprocess_ms,inputs_set_ms,rknn_run_ms,outputs_get_ms,postprocess_ms,cleanup_ms,total_ms,detections\n");
    double sum=0;long long dets=0;
    for(size_t i=0;i<images.size();i++){
        auto&r=rows[i];sum+=r.total;dets+=r.results.count;
        fprintf(f,"%zu,%s",i,names[i].c_str());for(double v:r.phases)fprintf(f,",%.9f",v);
        fprintf(f,",%.9f,%d\n",r.total,r.results.count);
        if(save(out+"/predictions/"+stem(names[i])+".txt",images[i],r.results)!=0)return 13;
    }
    if(fclose(f)!=0)return 14;
    FILE*s=fopen((out+"/summary.json").c_str(),"wx");if(!s)return 15;
    fprintf(s,"{\"images\":%zu,\"warmup\":%d,\"total_processing_ms\":%.9f,\"processing_loop_wall_ms\":%.9f,\"processing_fps\":%.9f,\"loop_fps\":%.9f,\"detections\":%lld,\"preloaded_bytes\":%zu}\n",images.size(),warmup,sum,wall,images.size()*1000./sum,images.size()*1000./wall,dets,bytes);fclose(s);
    for(auto&im:images)free(im.virt_addr);
    release_yolo11_model(&ctx);deinit_post_process();
    printf("COMPLETE images=%zu total_processing_ms=%.3f loop_wall_ms=%.3f fps=%.3f detections=%lld\n",names.size(),sum,wall,images.size()*1000./sum,dets);
    return 0;
}
