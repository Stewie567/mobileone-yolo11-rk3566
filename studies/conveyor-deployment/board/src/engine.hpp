#pragma once
#include "decoder.hpp"
#include <opencv2/opencv.hpp>
#include <chrono>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <iomanip>
#include <memory>
#include <filesystem>
#include <cstring>
#include <time.h>
#include <iostream>
extern "C" unsigned char *SHA256(const unsigned char*, size_t, unsigned char*);
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Time=Clock::time_point;
using Bytes=std::vector<unsigned char>;
inline double elapsed(Time t0,Time t1=Clock::now()){return std::chrono::duration<double,std::milli>(t1-t0).count();}
inline double cpu_ms(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1000.+t.tv_nsec/1e6;}
inline void ok(int r,const char* op){if(r!=RKNN_SUCC)throw std::runtime_error(std::string(op)+" "+std::to_string(r));}
inline std::string hash256(const Bytes& b) {
    unsigned char h[32]; demand(SHA256(b.data(),b.size(),h)!=nullptr,"SHA256");
    std::ostringstream s; for(uint8_t v:h) s<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(v);
    return s.str();
}
inline uint64_t fingerprint(const std::vector<Det>& dets){
    static_assert(sizeof(Det)==24);
    uint64_t h=14695981039346656037ULL;
    const auto* p=reinterpret_cast<const uint8_t*>(dets.data());
    for(size_t i=0;i<sizeof(Det)*dets.size();++i){h^=p[i];h*=1099511628211ULL;}
    return h;
}
struct Row {
    double scheduled=0,arrival=0,start=0,end=0,drop=0,total=0,prep_cpu=0,api_cpu=0;
    std::array<double,7> stage{};
    size_t q_in=0,q_start=0;
    int status=0;
    std::string raw_hash;
    uint64_t det_hash=0;
    std::vector<Det> boxes;
    size_t compared=0,changed=0; double max_abs=0,sum_abs=0;
};
struct Engine {
    rknn_context ctx=0; rknn_tensor_attr input{},native{}; Attrs attr{};
    size_t pixels=side*side, n=pixels*3;
    int classes;std::string mode;
    std::array<__fp16,256> lut{};
    std::vector<float> scratch;
    std::vector<__fp16> half;
    Bytes planar;
    rknn_tensor_mem* mem=nullptr;
    double init_ms=0,allocation_ms=0,binding_ms=0;
    static void describe(const char* where,const rknn_tensor_attr& a) {
        std::cout<<where<<" "<<a.index<<" "<<a.name<<" "<<get_format_string(a.fmt)<<" "<<get_type_string(a.type)
                 <<" "<<a.dims[0]<<"x"<<a.dims[1]<<"x"<<a.dims[2]<<"x"<<a.dims[3]
                 <<" size "<<a.size<<" stride "<<a.w_stride<<" bytes_with_stride "<<a.size_with_stride
                 <<" zp "<<a.zp<<" scale "<<std::setprecision(10)<<a.scale<<std::endl;
    }
    Engine(const std::string& path,int nc,const std::string& fmt):classes(nc),mode(fmt) {
        demand(classes==4 || classes==6,"class count");
        std::ifstream f(path,std::ios::binary);demand(bool(f),"model file");
        Bytes b((std::istreambuf_iterator<char>(f)),{});demand(!b.empty(),"empty model");
        auto t=Clock::now(); ok(rknn_init(&ctx,b.data(),b.size(),0,nullptr),"rknn_init");
        init_ms=elapsed(t);
        rknn_sdk_version v{};ok(rknn_query(ctx,RKNN_QUERY_SDK_VERSION,&v,sizeof(v)),"SDK");
        std::cout<<"API "<<v.api_version<<" driver "<<v.drv_version<<" flags=0 blocking"<<std::endl;
        rknn_input_output_num io{};ok(rknn_query(ctx,RKNN_QUERY_IN_OUT_NUM,&io,sizeof(io)),"io");
        demand(io.n_input==1 && io.n_output==9,"input/output count");
        ok(rknn_query(ctx,RKNN_QUERY_INPUT_ATTR,&input,sizeof(input)),"input");
        ok(rknn_query(ctx,RKNN_QUERY_NATIVE_INPUT_ATTR,&native,sizeof(native)),"native");
        describe("input",input);describe("native",native);
        demand(input.n_dims==4 && input.dims[0]==1 && input.n_elems==n && input.fmt==RKNN_TENSOR_NHWC &&
               input.dims[1]==side && input.dims[2]==side && input.dims[3]==3,"expected NHWC 640 input");
        for(unsigned i=0;i<9;i++) {
            auto& a=attr[i];a.index=i;
            ok(rknn_query(ctx,RKNN_QUERY_OUTPUT_ATTR,&a,sizeof(a)),"output attr");
            describe("output",a);
            unsigned c=i%3==0 ? 64u : (i%3==1 ? unsigned(classes) : 1u),g=80u>>(i/3);
            demand(a.fmt==RKNN_TENSOR_NCHW && a.n_dims==4 && a.dims[0]==1 && a.dims[1]==c &&
                a.dims[2]==g && a.dims[3]==g && a.n_elems==c*g*g,"detection output contract");
            if(a.type==RKNN_TENSOR_INT8 || a.type==RKNN_TENSOR_UINT8)
                demand(a.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a.scale>0,"invalid scale");
        }
        for(int i=0;i<256;++i) lut[i]=(__fp16)(float(i)/255.f);
        if(mode=="f32_nhwc")scratch.resize(n);
        else if(mode=="u8_nchw")planar.resize(n);
        else if(mode=="f16_nhwc"||mode=="f16_pass_scalar"||mode=="f16_pass_lut")half.resize(n);
        else demand(mode=="u8_nhwc"||mode=="f16_bind_lut","unknown mode");
        if(mode.find("pass")!=std::string::npos || mode=="f16_bind_lut")
            demand(input.type==RKNN_TENSOR_FLOAT16 && input.size==n*2,"native FP16 required");
        if(mode=="f16_bind_lut") {
            demand(native.fmt==RKNN_TENSOR_NHWC && native.type==RKNN_TENSOR_FLOAT16 &&
                   native.size_with_stride==n*2 && native.w_stride==side,"unexpected native stride/layout");
            t=Clock::now();mem=rknn_create_mem2(ctx,native.size_with_stride,RKNN_FLAG_MEMORY_CACHEABLE);
            allocation_ms=elapsed(t);demand(mem!=nullptr && mem->virt_addr,"allocation");
            native.pass_through=1;t=Clock::now();ok(rknn_set_io_mem(ctx,mem,&native),"input bind");binding_ms=elapsed(t);
        }
    }
    ~Engine(){if(mem)rknn_destroy_mem(ctx,mem);if(ctx)rknn_destroy(ctx);}
    rknn_input prepare(unsigned char* src){
        rknn_input in{};in.index=0;in.type=RKNN_TENSOR_UINT8;in.fmt=RKNN_TENSOR_NHWC;in.size=n;in.buf=src;
        if(mode=="u8_nchw"){
            for(size_t j=0;j<pixels;++j)for(int c=0;c<3;++c)planar[c*pixels+j]=src[j*3+c];
            in.buf=planar.data();in.fmt=RKNN_TENSOR_NCHW;
        }else if(mode=="f32_nhwc"){
            for(size_t i=0;i<n;i++)scratch[i]=src[i];
            in.buf=scratch.data();in.type=RKNN_TENSOR_FLOAT32;in.size=n*4;
        }else if(mode!="u8_nhwc"){
            auto* dst=mem?static_cast<__fp16*>(mem->virt_addr):half.data();
            if(mode=="f16_nhwc")for(size_t i=0;i<n;i++)dst[i]=(__fp16)src[i];
            else if(mode=="f16_pass_scalar")for(size_t i=0;i<n;i++)dst[i]=(__fp16)(float(src[i])/255.f);
            else for(size_t i=0;i<n;i++)dst[i]=lut[src[i]];
            in.buf=dst;in.type=RKNN_TENSOR_FLOAT16;in.size=n*2;in.pass_through=(mode!="f16_nhwc");
        }
        return in;
    }
    void submit(rknn_input& in){
        if(mem)ok(rknn_mem_sync(ctx,mem,RKNN_MEMORY_SYNC_TO_DEVICE),"cache sync");
        else ok(rknn_inputs_set(ctx,1,&in),"input set");
    }
    void invoke(){ok(rknn_run(ctx,nullptr),"rknn_run");}
    void validate_raw(Row& r,Outputs& out,const fs::path& file,bool write,bool compare){
        Bytes raw;
        for(auto& o:out){
            const auto* ptr=static_cast<const uint8_t*>(o.buf);
            demand(o.size==attr[o.index].size,"output length");
            raw.insert(raw.end(),ptr,ptr+o.size);
        }
        r.raw_hash=hash256(raw);
        if(write){
            std::ofstream f(file,std::ios::binary);f.write((char*)raw.data(),raw.size());demand(bool(f),"reference write");
        } else if(compare) {
            std::ifstream f(file,std::ios::binary);demand(bool(f),"reference open");
            Bytes ref(raw.size());f.read((char*)ref.data(),ref.size());
            demand(f.gcount()==std::streamsize(ref.size()) && f.peek()==EOF,"reference length");
            size_t off=0;
            for(unsigned i=0;i<9;++i) {
                auto& a=attr[i];r.compared+=a.n_elems;
                if(std::memcmp(ref.data()+off,raw.data()+off,a.size)) {
                    Tensor x{a,ref.data()+off},y{a,raw.data()+off};
                    for(unsigned j=0;j<a.n_elems;++j) {
                        double diff=std::abs(double(x[j])-y[j]);demand(std::isfinite(diff),"nonfinite output");
                        r.changed+=diff!=0;r.sum_abs+=diff;r.max_abs=std::max(r.max_abs,diff);
                    }
                }
                off+=a.size;
            }
        }
    }
    void infer(const cv::Mat& rgb,Row& r,bool validate=false,fs::path ref={},bool write=false,bool compare=false){
        auto t0=Clock::now();
        cv::Mat dst;cv::resize(rgb,dst,cv::Size(side,side),0,0,cv::INTER_LINEAR);
        demand(dst.isContinuous(),"input layout");auto t1=Clock::now();double c1=cpu_ms();
        auto in=prepare(dst.data);auto t2=Clock::now();double c2=cpu_ms();submit(in);double c3=cpu_ms();
        auto t3=Clock::now();invoke();auto t4=Clock::now();
        Outputs out{};
        for(unsigned i=0;i<9;++i){out[i].index=i;out[i].want_float=0;}
        ok(rknn_outputs_get(ctx,9,out.data(),nullptr),"outputs get");auto t5=Clock::now();
        decode(attr,out,classes,rgb.cols,r.boxes);auto t6=Clock::now();
        if(validate)validate_raw(r,out,ref,write,compare);
        ok(rknn_outputs_release(ctx,9,out.data()),"outputs release");dst.release();auto t7=Clock::now();
        r.total=elapsed(t0,t7);r.prep_cpu=c2-c1;r.api_cpu=c3-c2;
        r.stage={elapsed(t0,t1),elapsed(t1,t2),elapsed(t2,t3),elapsed(t3,t4),elapsed(t4,t5),elapsed(t5,t6),elapsed(t6,t7)};
        // Verification-only frames include hashing and are never used as timing data.
        r.det_hash=fingerprint(r.boxes);
    }
};
