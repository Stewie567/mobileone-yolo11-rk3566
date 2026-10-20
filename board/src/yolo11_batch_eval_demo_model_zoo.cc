// Batch eval for rknn_model_zoo YOLO11
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <algorithm>
#include <string>
#include <vector>
#include <set>
#include <cctype>
#include "yolo11.h"
#include "image_utils.h"

static bool is_img(const std::string& n){
    auto p=n.find_last_of('.');
    if(p==std::string::npos) return false;
    std::string e=n.substr(p);
    std::transform(e.begin(),e.end(),e.begin(),::tolower);
    return e==".jpg"||e==".jpeg"||e==".png"||e==".bmp";
}
static std::string stem(const std::string& n){
    auto p=n.find_last_of('.');
    return p==std::string::npos?n:n.substr(0,p);
}
static int ensure_dir(const char* p){
    struct stat st;
    if(stat(p,&st)==0) return -1; // Each run must use a fresh prediction directory.
    return mkdir(p,0755);
}
static int list_imgs(const char* dir,std::vector<std::string>& v){
    DIR* d=opendir(dir); if(!d) return -1;
    dirent* e;
    while((e=readdir(d))){
        std::string n=e->d_name;
        if(n=="."||n=="..") continue;
        if(is_img(n)) v.push_back(n);
    }
    closedir(d);
    std::sort(v.begin(),v.end());
    return 0;
}
static int save_txt(const char* out,const std::string& name,
                    const image_buffer_t* img,
                    const object_detect_result_list* r){
    std::string p=std::string(out)+"/"+stem(name)+".txt";
    FILE* f=fopen(p.c_str(),"w"); if(!f) return -1;
    float W=(float)img->width,H=(float)img->height;
    for(int i=0;i<r->count;i++){
        const auto& d=r->results[i];
        float x1=std::max(0.f,std::min((float)d.box.left,W));
        float y1=std::max(0.f,std::min((float)d.box.top,H));
        float x2=std::max(0.f,std::min((float)d.box.right,W));
        float y2=std::max(0.f,std::min((float)d.box.bottom,H));
        float bw=x2-x1,bh=y2-y1;
        if(bw<=0||bh<=0) continue;
        float xc=(x1+x2)*0.5f/W, yc=(y1+y2)*0.5f/H;
        float nw=bw/W, nh=bh/H;
        fprintf(f,"%d %.8f %.8f %.8f %.8f %.8f\n",
                d.cls_id,d.prop,xc,yc,nw,nh);
    }
    fclose(f); return 0;
}
int main(int argc,char** argv){
    if(argc!=4){
        printf("Usage: %s <model.rknn> <image_dir> <pred_dir>\n",argv[0]);
        return -1;
    }
    const char* model=argv[1];
    const char* imgdir=argv[2];
    const char* preddir=argv[3];
    if(ensure_dir(preddir)!=0){
        printf("Cannot create/access pred dir: %s\n",preddir); return -1;
    }
    std::vector<std::string> imgs;
    if(list_imgs(imgdir,imgs)!=0||imgs.empty()){
        printf("No images found: %s\n",imgdir); return -1;
    }
    printf("Found %zu images\n",imgs.size());
    std::set<std::string> unique_stems;
    for (const auto& name : imgs) {
        if (!unique_stems.insert(stem(name)).second) {
            fprintf(stderr, "Duplicate image stem: %s\n", name.c_str()); return 2;
        }
    }
    printf("Protocol: classes=%d box_threshold=%g nms_threshold=%g max_det=%d\n",
           OBJ_CLASS_NUM, double(BOX_THRESH), double(NMS_THRESH), OBJ_NUMB_MAX_SIZE);

    rknn_app_context_t ctx; memset(&ctx,0,sizeof(ctx));
    int ret=init_post_process();
    if(ret!=0){ printf("init_post_process failed: %d\n",ret); return ret; }
    ret=init_yolo11_model(model,&ctx);
    if(ret!=0){ printf("init_yolo11_model failed: %d\n",ret); deinit_post_process(); return ret; }

    int ok=0,fail=0; long long dets=0;
    for(size_t i=0;i<imgs.size();i++){
        std::string path=std::string(imgdir)+"/"+imgs[i];
        image_buffer_t img; memset(&img,0,sizeof(img));
        object_detect_result_list res; memset(&res,0,sizeof(res));

        ret=read_image(path.c_str(),&img);
        if(ret!=0){ if(img.virt_addr) free(img.virt_addr); fail++; continue; }

        ret=inference_yolo11_model(&ctx,&img,&res);
        if(ret==0 && save_txt(preddir,imgs[i],&img,&res)==0){
            ok++; dets+=res.count;
        }else{
            fail++;
        }

        if(img.virt_addr){ free(img.virt_addr); img.virt_addr=nullptr; }

        if((i+1)%25==0 || i+1==imgs.size())
            printf("Progress: %zu/%zu success=%d failed=%d detections=%lld\n",
                   i+1,imgs.size(),ok,fail,dets);
    }

    release_yolo11_model(&ctx);
    deinit_post_process();

    printf("\nDone: total=%zu success=%d failed=%d detections=%lld\n",
           imgs.size(),ok,fail,dets);
    printf("Pred dir: %s\n",preddir);
    return fail==0?0:1;
}
