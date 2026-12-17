// Smoke-only check: compare the default invocation and an explicitly blocking run.
#include <rknn_api.h>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>
#include <fstream>
#include <stdexcept>
using Clock=std::chrono::steady_clock;
void check(int v){if(v!=0)throw std::runtime_error("RKNN "+std::to_string(v));}
int main(int argc,char** argv) {
    if(argc!=2)return 2;
    std::ifstream f(argv[1],std::ios::binary);
    std::vector<unsigned char> b((std::istreambuf_iterator<char>(f)),{}),data(640*640*3,114);
    if(b.empty())return 2;
    rknn_context ctx=0;check(rknn_init(&ctx,b.data(),b.size(),0,nullptr));
    rknn_input in{};in.type=RKNN_TENSOR_UINT8;in.fmt=RKNN_TENSOR_NHWC;in.buf=data.data();in.size=data.size();
    check(rknn_inputs_set(ctx,1,&in));
    std::vector<unsigned char> previous;
    std::cout<<"iteration,explicit_block,run_us,get_us,runtime_us,identical\n";
    for(int j=0;j<16;++j){
        rknn_run_extend ex{};
        ex.fence_fd=-1;ex.timeout_ms=5000;ex.non_block=0;
        auto t=Clock::now();
        check(rknn_run(ctx,j%2?&ex:nullptr));
        auto m=Clock::now();
        rknn_output out[9]{};
        for(int i=0;i<9;++i)out[i].index=i;
        check(rknn_outputs_get(ctx,9,out,nullptr));
        auto t2=Clock::now();
        rknn_perf_run perf{};check(rknn_query(ctx,RKNN_QUERY_PERF_RUN,&perf,sizeof(perf)));
        std::vector<unsigned char> all;
        for(auto& x:out) {
            auto ptr=static_cast<const unsigned char*>(x.buf);
            all.insert(all.end(),ptr,ptr+x.size);
        }
        if(!j)previous=all;
        std::cout<<j<<','<<j%2<<','<<std::setprecision(10)<<std::chrono::duration<double,std::micro>(m-t).count()<<','<<std::chrono::duration<double,std::micro>(t2-m).count()<<','<<perf.run_duration<<','<<(previous==all)<<'\n';
        check(rknn_outputs_release(ctx,9,out));
    }
    check(rknn_destroy(ctx));
}
