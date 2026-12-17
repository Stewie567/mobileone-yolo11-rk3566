// Non-timed training probes for the H6 UINT8 layout diagnostic.
#include "src/engine.hpp"
#include <array>
struct Example {
    std::string layout;
    Bytes x;
    rknn_tensor_format fmt;
};
int main(int argc,char** argv){
    if(argc!=4)return 2;
    cv::setNumThreads(1);
    fs::path order=argv[2],result=argv[3];
    demand(!fs::exists(result),"new probe only");
    std::ifstream file(order);std::ofstream report(result);
    demand(bool(file) && bool(report),"probe files");
    Engine engine(argv[1],4,"u8_nchw");
    std::string image;
    report<<"index,case,declared,payload_sha256,output_sha256,detection_hash,detections\n";
    for(int i=0;i<8;++i){
        demand(bool(std::getline(file,image)) && !image.empty(),"probe image");
        cv::Mat bgr=cv::imread((order.parent_path()/image).string(),cv::IMREAD_COLOR),rgb;
        cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
        demand(rgb.isContinuous() && rgb.rows==side && rgb.cols==side,"RGB layout");
        auto in=engine.prepare(rgb.data);
        demand(in.type==RKNN_TENSOR_UINT8 && in.size==engine.n && in.fmt==RKNN_TENSOR_NCHW && !in.pass_through,"declaration");
        auto start=static_cast<unsigned char*>(in.buf);
        Bytes planar(start,start+in.size),packed(rgb.data,rgb.data+in.size);
        std::vector<cv::Mat> channels;cv::split(rgb,channels);Bytes independent;
        for(auto& c:channels){
            demand(c.isContinuous(),"channel storage");
            independent.insert(independent.end(),c.data,c.data+c.total());
        }
        demand(independent==planar,"planar disagrees with OpenCV split");
        std::vector<cv::Mat> planes;
        for(int c=0;c<3;++c)planes.emplace_back(side,side,CV_8UC1,planar.data()+c*side*side);
        cv::Mat merged;cv::merge(planes,merged);
        Bytes restored(merged.data,merged.data+merged.total()*3);
        demand(restored==packed,"planar round trip");
        std::vector<Example> cases={{"reference",packed,RKNN_TENSOR_NHWC},
             {"planar",planar,RKNN_TENSOR_NCHW},{"planar_as_packed",planar,RKNN_TENSOR_NHWC},
             {"packed_as_planar",packed,RKNN_TENSOR_NCHW},{"host_restored",restored,RKNN_TENSOR_NHWC},
             {"repeat_planar",independent,RKNN_TENSOR_NCHW},{"repeat_reference",packed,RKNN_TENSOR_NHWC}};
        for(auto& item:cases){
            in.fmt=item.fmt;in.buf=item.x.data();
            std::string payload=hash256(item.x);
            engine.submit(in);engine.invoke();
            Outputs out{};for(unsigned j=0;j<9;++j)out[j].index=j;
            ok(rknn_outputs_get(engine.ctx,9,out.data(),nullptr),"get output");
            Row r;engine.validate_raw(r,out,{},false,false);
            decode(engine.attr,out,4,side,r.boxes);
            ok(rknn_outputs_release(engine.ctx,9,out.data()),"release");
            report<<i<<','<<item.layout<<','<<get_format_string(in.fmt)<<','<<payload<<','<<r.raw_hash<<','<<std::hex<<fingerprint(r.boxes)<<std::dec<<','<<r.boxes.size()<<'\n';
        }
    }
    report.close();demand(bool(report),"probe results");
}
