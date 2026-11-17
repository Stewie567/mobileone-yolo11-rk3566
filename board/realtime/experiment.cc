// Derivative of the existing Apache-2.0 RKNN Model Zoo image-processing path.
// All timing uses steady_clock. Source images are predecoded; no camera claim.
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <vector>
#include "yolo11.h"
#include "image_utils.h"
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
static double cpu_ms(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1000.+t.tv_nsec/1e6;}
static void check(int r,const char*s){if(r<0)throw std::runtime_error(std::string(s)+":"+std::to_string(r));}
static void fresh(const std::string&p){if(mkdir(p.c_str(),0755))throw std::runtime_error("output exists or mkdir failed:"+p);}
static uint64_t hash_bytes(const void*p,size_t n,uint64_t h=14695981039346656037ULL){auto b=(const uint8_t*)p;for(size_t i=0;i<n;i++){h^=b[i];h*=1099511628211ULL;}return h;}
static uint64_t det_hash(const object_detect_result_list&r){uint64_t h=hash_bytes(&r.count,sizeof(r.count));for(int i=0;i<r.count;i++){auto&d=r.results[i];h=hash_bytes(&d.cls_id,sizeof(d.cls_id),h);h=hash_bytes(&d.prop,sizeof(d.prop),h);h=hash_bytes(&d.box,sizeof(d.box),h);}return h;}
struct Row{std::array<double,7> p{};double total=0,scheduled=0,arrival=0,start=0,end=0,drop_at=0,prepare_cpu=0,input_cpu=0;int status=0,q_arrival=0,q_start=0;uint64_t raw=0,det=0;object_detect_result_list results{};};
struct Engine{
 rknn_app_context_t ctx{};std::string mode;std::vector<unsigned char> buffer;std::array<__fp16,256> lut{};rknn_tensor_mem* mem=nullptr;double allocation_ms=0,binding_ms=0;size_t n=0;
 Engine(const char*model,const std::string&m):mode(m){
  check(init_yolo11_model(model,&ctx),"init");n=size_t(ctx.model_width)*ctx.model_height*ctx.model_channel;
  if(ctx.model_width!=640||ctx.model_height!=640||ctx.model_channel!=3)throw std::runtime_error("unexpected shape");
  const std::vector<std::string> supported={"u8_nhwc","u8_nchw","f32_nhwc","f16_nhwc","f16_pass_scalar","f16_pass_lut","f16_bind_lut"};
  if(std::find(supported.begin(),supported.end(),mode)==supported.end())throw std::runtime_error("unknown mode");
  buffer.resize(n*4);for(int i=0;i<256;i++)lut[i]=(__fp16)(float(i)/255.f);
  if(mode.find("pass")!=std::string::npos||mode=="f16_bind_lut"){
   auto&a=ctx.input_attrs[0];if(a.type!=RKNN_TENSOR_FLOAT16||a.fmt!=RKNN_TENSOR_NHWC||a.size!=2*n)throw std::runtime_error("pass path requires native FP16 NHWC");
  }
  if(mode=="f16_bind_lut"){
   rknn_tensor_attr a{};check(rknn_query(ctx.rknn_ctx,RKNN_QUERY_NATIVE_INPUT_ATTR,&a,sizeof(a)),"native query");
   if(a.fmt!=RKNN_TENSOR_NHWC||a.type!=RKNN_TENSOR_FLOAT16||a.size_with_stride!=n*2||a.w_stride!=640)throw std::runtime_error("unhandled native stride");
   auto t=Clock::now();mem=rknn_create_mem2(ctx.rknn_ctx,a.size_with_stride,RKNN_FLAG_MEMORY_CACHEABLE);allocation_ms=ms(t,Clock::now());if(!mem)throw std::runtime_error("allocation");
   a.pass_through=1;t=Clock::now();check(rknn_set_io_mem(ctx.rknn_ctx,mem,&a),"bind input");binding_ms=ms(t,Clock::now());
  }
 }
 ~Engine(){if(mem)rknn_destroy_mem(ctx.rknn_ctx,mem);release_yolo11_model(&ctx);}
 void run(image_buffer_t&img,Row&r,bool rawhash){
  auto t0=Clock::now();image_buffer_t dst{};letterbox_t lb{};dst.width=640;dst.height=640;dst.format=IMAGE_FORMAT_RGB888;dst.size=get_image_size(&dst);dst.virt_addr=(unsigned char*)malloc(dst.size);if(!dst.virt_addr)throw std::runtime_error("malloc");
  std::memset(&r.results,0,sizeof(r.results));check(convert_image_with_letterbox(&img,&dst,&lb,114),"letterbox");auto t1=Clock::now();double c1=cpu_ms();
  rknn_input in{};in.index=0;in.type=RKNN_TENSOR_UINT8;in.fmt=RKNN_TENSOR_NHWC;in.buf=dst.virt_addr;in.size=n;
  if(mode=="u8_nchw"){
   for(size_t i=0;i<n/3;i++)for(int c=0;c<3;c++)buffer[c*(n/3)+i]=dst.virt_addr[i*3+c];in.buf=buffer.data();in.fmt=RKNN_TENSOR_NCHW;
  }else if(mode=="f32_nhwc"){
   auto*f=(float*)buffer.data();for(size_t i=0;i<n;i++)f[i]=dst.virt_addr[i];in.buf=f;in.type=RKNN_TENSOR_FLOAT32;in.size=n*4;
  }else if(mode!="u8_nhwc"){
   auto*f=(__fp16*)(mem?mem->virt_addr:buffer.data());
   if(mode=="f16_nhwc")for(size_t i=0;i<n;i++)f[i]=(__fp16)dst.virt_addr[i];
   else if(mode=="f16_pass_scalar")for(size_t i=0;i<n;i++)f[i]=(__fp16)(float(dst.virt_addr[i])/255.f);
   else for(size_t i=0;i<n;i++)f[i]=lut[dst.virt_addr[i]];
   in.buf=f;in.type=RKNN_TENSOR_FLOAT16;in.size=n*2;in.pass_through=(mode!="f16_nhwc");
  }
  auto t2=Clock::now();double c2=cpu_ms();if(mem)check(rknn_mem_sync(ctx.rknn_ctx,mem,RKNN_MEMORY_SYNC_TO_DEVICE),"input cache sync");else check(rknn_inputs_set(ctx.rknn_ctx,1,&in),"inputs set");
  double c3=cpu_ms();auto t3=Clock::now();r.prepare_cpu=c2-c1;r.input_cpu=c3-c2;check(rknn_run(ctx.rknn_ctx,nullptr),"run");auto t4=Clock::now();
  std::vector<rknn_output> out(ctx.io_num.n_output);for(size_t i=0;i<out.size();i++){out[i].index=i;out[i].want_float=!ctx.is_quant;}
  check(rknn_outputs_get(ctx.rknn_ctx,out.size(),out.data(),nullptr),"get");auto t5=Clock::now();
  check(post_process(&ctx,out.data(),&lb,BOX_THRESH,NMS_THRESH,&r.results),"postprocess");auto t6=Clock::now();
  // Validation-only hashing occurs before release; its separately measured interval is
  // subtracted. Validation timings are not used for performance conclusions. Formal and
  // stream tasks disable raw hashing. Detector hashing follows the total-time boundary.
  auto h0=Clock::now();uint64_t h=14695981039346656037ULL;if(rawhash)for(auto&o:out)h=hash_bytes(o.buf,o.size,h);auto h1=Clock::now();
  check(rknn_outputs_release(ctx.rknn_ctx,out.size(),out.data()),"release");free(dst.virt_addr);auto t7=Clock::now();
  double hash_ms=ms(h0,h1);r.p={ms(t0,t1),ms(t1,t2),ms(t2,t3),ms(t3,t4),ms(t4,t5),ms(t5,t6),ms(t6,t7)-hash_ms};r.total=ms(t0,t7)-hash_ms;r.raw=rawhash?h:0;r.det=det_hash(r.results);
 }
};
static void save_pred(const std::string&p,const image_buffer_t&im,const object_detect_result_list&r){FILE*f=fopen(p.c_str(),"wx");if(!f)throw std::runtime_error("prediction write");float W=im.width,H=im.height;for(int i=0;i<r.count;i++){auto&d=r.results[i];float x1=std::max(0.f,std::min(float(d.box.left),W)),x2=std::max(0.f,std::min(float(d.box.right),W));float y1=std::max(0.f,std::min(float(d.box.top),H)),y2=std::max(0.f,std::min(float(d.box.bottom),H));if(x2<=x1||y2<=y1)continue;fprintf(f,"%d %.8f %.8f %.8f %.8f %.8f\n",d.cls_id,d.prop,(x1+x2)*.5f/W,(y1+y2)*.5f/H,(x2-x1)/W,(y2-y1)/H);}fclose(f);}
int main(int argc,char**argv){try{
 if(argc!=10){fprintf(stderr,"model image_dir output mode task warmups count_or_rate duration policy\n");return 2;}
 std::string dest=argv[3],mode=argv[4],task=argv[5],policy=argv[9];int warmup=atoi(argv[6]);double rate=atof(argv[7]),duration=atof(argv[8]);fresh(dest);
 std::vector<std::string>names;DIR*d=opendir(argv[2]);if(!d)throw std::runtime_error("images");while(auto e=readdir(d)){std::string n=e->d_name;auto p=n.find_last_of('.');if(p!=std::string::npos){auto ext=n.substr(p);if(ext==".jpg"||ext==".png"||ext==".jpeg"||ext==".bmp")names.push_back(n);}}closedir(d);std::sort(names.begin(),names.end());if(names.size()!=234)throw std::runtime_error("expected 234 images");
 std::vector<image_buffer_t>ims(names.size());for(size_t i=0;i<names.size();i++)check(read_image((std::string(argv[2])+"/"+names[i]).c_str(),&ims[i]),"read image");check(init_post_process(),"post init");Engine en(argv[1],mode);Row tmp;for(int i=0;i<warmup;i++)en.run(ims[i%234],tmp,false);
 size_t N=task=="stream"?size_t(rate*duration+.5):size_t(rate);if(!N)throw std::runtime_error("zero samples");std::vector<Row>rows(N);auto t0=Clock::now();double wall=0;
 if(task=="stream"){
  if(policy!="fifo"&&policy!="latest")throw std::runtime_error("queue policy");std::mutex mu;std::condition_variable cv;std::deque<size_t>queue;bool done=false;
  t0=Clock::now()+std::chrono::milliseconds(100);
  std::thread producer([&]{for(size_t i=0;i<N;i++){auto target=t0+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(i/rate));std::this_thread::sleep_until(target);std::lock_guard<std::mutex>g(mu);auto&r=rows[i];r.scheduled=i*1000./rate;r.arrival=ms(t0,Clock::now());if(policy=="latest"&&!queue.empty()){auto j=queue.back();queue.pop_back();rows[j].status=2;rows[j].drop_at=r.arrival;}queue.push_back(i);r.q_arrival=queue.size();cv.notify_one();}std::lock_guard<std::mutex>g(mu);done=true;cv.notify_one();});
  while(true){size_t i;{std::unique_lock<std::mutex>lock(mu);cv.wait(lock,[&]{return !queue.empty()||done;});if(queue.empty()&&done)break;i=queue.front();queue.pop_front();rows[i].q_start=queue.size();}auto&r=rows[i];r.start=ms(t0,Clock::now());en.run(ims[i%234],r,false);r.end=ms(t0,Clock::now());r.status=1;}
  producer.join();wall=ms(t0,Clock::now());
 }else{
  fresh(dest+"/predictions");for(size_t i=0;i<N;i++){auto&r=rows[i];r.start=ms(t0,Clock::now());en.run(ims[i%234],r,task=="validate");r.end=ms(t0,Clock::now());r.status=1;}wall=ms(t0,Clock::now());
  for(size_t i=0;i<N;i++){auto stem=names[i%234].substr(0,names[i%234].find_last_of('.'));save_pred(dest+"/predictions/"+stem+".txt",ims[i%234],rows[i].results);}
 }
 FILE*f=fopen((dest+"/frames.csv").c_str(),"wx");if(!f)throw std::runtime_error("csv");fprintf(f,"seq,image,status,scheduled_ms,arrival_ms,start_ms,end_ms,drop_ms,queue_on_arrival,queue_on_start,preprocess_ms,prepare_ms,input_api_ms,run_ms,get_ms,post_ms,cleanup_ms,total_ms,raw_hash,det_hash,detections,prepare_cpu_ms,input_cpu_ms\n");for(size_t i=0;i<N;i++){auto&r=rows[i];fprintf(f,"%zu,%s,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%d,%d",i,names[i%234].c_str(),r.status,r.scheduled,r.arrival,r.start,r.end,r.drop_at,r.q_arrival,r.q_start);for(double p:r.p)fprintf(f,",%.9f",p);fprintf(f,",%.9f,%016llx,%016llx,%d,%.9f,%.9f\n",r.total,(unsigned long long)r.raw,(unsigned long long)r.det,r.results.count,r.prepare_cpu,r.input_cpu);}fclose(f);
 f=fopen((dest+"/summary.json").c_str(),"wx");fprintf(f,"{\"mode\":\"%s\",\"task\":\"%s\",\"policy\":\"%s\",\"count\":%zu,\"rate\":%.4f,\"duration_s\":%.4f,\"wall_ms\":%.9f,\"allocation_ms\":%.9f,\"binding_ms\":%.9f,\"warmups\":%d}\n",mode.c_str(),task.c_str(),policy.c_str(),N,rate,duration,wall,en.allocation_ms,en.binding_ms,warmup);fclose(f);
 for(auto&im:ims)free(im.virt_addr);deinit_post_process();printf("COMPLETE %s %s %zu %.3f ms\n",task.c_str(),mode.c_str(),N,wall);return 0;
 }catch(const std::exception&e){fprintf(stderr,"FAILED %s\n",e.what());return 1;}}
