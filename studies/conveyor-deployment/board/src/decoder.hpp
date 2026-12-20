// YOLO11 nine-output DFL decoder. The same code handles both class counts.
#pragma once
#include <rknn_api.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <cmath>

inline void demand(bool condition, const std::string& msg) {
    if (!condition) throw std::runtime_error(msg);
}
struct Det {
    int cls, x1, y1, x2, y2;
    float score;
};
struct Candidate {
    int cls;
    float x1, y1, x2, y2, score;
};
struct Tensor {
    const rknn_tensor_attr& a;
    const void* p;
    float operator[](int j) const {
        if (a.type == RKNN_TENSOR_INT8)
            return (static_cast<const int8_t*>(p)[j] - a.zp) * a.scale;
        if (a.type == RKNN_TENSOR_UINT8)
            return (static_cast<const uint8_t*>(p)[j] - a.zp) * a.scale;
        if (a.type == RKNN_TENSOR_FLOAT16)
            return float(static_cast<const __fp16*>(p)[j]);
        if (a.type == RKNN_TENSOR_FLOAT32)
            return static_cast<const float*>(p)[j];
        throw std::runtime_error("unexpected dtype");
    }
};
constexpr int side=640;
constexpr float floor_score=.001f, nms_thresh=.45f;
constexpr size_t max_boxes=128;
using Attrs=std::array<rknn_tensor_attr,9>;
using Outputs=std::array<rknn_output,9>;
inline float nms_overlap(const Candidate& a,const Candidate& b) {
    // Inclusive pixel extent in model space, matching the deployment convention.
    float w=std::max(0.f,std::min(a.x2,b.x2)-std::max(a.x1,b.x1)+1.f);
    float h=std::max(0.f,std::min(a.y2,b.y2)-std::max(a.y1,b.y1)+1.f);
    float u=(a.x2-a.x1+1.f)*(a.y2-a.y1+1.f)+(b.x2-b.x1+1.f)*(b.y2-b.y1+1.f)-w*h;
    return u>0 ? w*h/u : 0;
}
inline float distance(const Tensor& box,int offset,int cells) {
    float values[16],hi=-INFINITY;
    for(int i=0;i<16;++i) {
        values[i]=box[offset+i*cells]; hi=std::max(hi,values[i]);
    }
    float z=0, num=0;
    for(int i=0;i<16;++i) {
        float e=std::exp(values[i]-hi); z+=e; num+=i*e;
    }
    if (!(z>0) || !std::isfinite(num)) throw std::runtime_error("invalid regression");
    return num/z;
}
inline void decode(const Attrs& a,const Outputs& o,int classes,int original,std::vector<Det>& dst) {
    std::vector<Candidate> boxes;
    boxes.reserve(256);
    for (int h=0;h<3;++h) {
        const int g=80>>h, size=g*g, step=side/g;
        Tensor b{a[3*h],o[3*h].buf},p{a[3*h+1],o[3*h+1].buf};
        // Apply the score threshold to the actual dequantized class values.
        // The separately quantized channel sum is not used to veto candidates.
        for(int i=0;i<size;++i) {
            float top=0;int label=-1;
            for(int c=0;c<classes;++c) {
                float prob=p[c*size+i];
                if(!std::isfinite(prob))throw std::runtime_error("invalid probability");
                if(prob>top){top=prob;label=c;}
            }
            if (top<=floor_score) continue;
            demand(top<=1.000001f && label>=0,"probability out of range");
            float x=(i%g)+.5f, y=(i/g)+.5f;
            float l=distance(b,i,size),t=distance(b,i+16*size,size);
            float r=distance(b,i+32*size,size),bt=distance(b,i+48*size,size);
            boxes.push_back({label,(x-l)*step,(y-t)*step,(x+r)*step,(y+bt)*step,top});
        }
    }
    std::stable_sort(boxes.begin(),boxes.end(),[](auto& x,auto& y){return x.score>y.score;});
    std::vector<Candidate> keep;
    keep.reserve(max_boxes);
    dst.clear();
    auto restore=[original](float x){return int(std::clamp(x,0.f,float(side))*float(original)/side);};
    for (const auto& x:boxes) {
        bool reject=false;
        for(const auto& b:keep)
            if(b.cls==x.cls && nms_overlap(b,x)>nms_thresh){ reject=true;break;}
        if(reject)continue;
        Det d{x.cls,restore(x.x1),restore(x.y1),restore(x.x2),restore(x.y2),x.score};
        if (d.x1>=d.x2 || d.y1>=d.y2) continue;
        keep.push_back(x); dst.push_back(d);
        if(dst.size()==max_boxes)break;
    }
}
