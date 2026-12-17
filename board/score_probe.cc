// Post-hoc output-format diagnostic. Excluded from the timing matrix.
#include "src/engine.hpp"
int main(int argc,char** argv) {
    if(argc!=5)return 2;
    try {
        cv::setNumThreads(1);
        fs::path order=argv[2],dest=argv[4];
        std::ifstream file(order);
        demand(bool(file) && !fs::exists(dest),"check order and destination");
        int nc=std::stoi(argv[3]); Engine e(argv[1],nc,"u8_nhwc");
        std::ofstream report(dest);demand(bool(report),"open diagnostic CSV");
        report<<"index,grid,classes,values,native_type,scale,zp,minimum,maximum,at_minimum,accepted_cells,highest_tied,all_equal_cells,largest_abs_diff,changed,raw_sha256,float_sha256,rgb_sha256\n";
        std::string name;
        for(int i=0;i<8;++i) {
            demand(bool(std::getline(file,name)) && !name.empty(),"training order");
            cv::Mat bgr=cv::imread((order.parent_path()/name).string(),cv::IMREAD_COLOR),rgb;
            demand(bgr.rows==bgr.cols && !bgr.empty(),"training input");
            cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
            cv::resize(rgb,rgb,cv::Size(side,side),0,0,cv::INTER_LINEAR);
            demand(rgb.isContinuous(),"contiguous");
            auto input=e.prepare(rgb.data);
            std::array<Bytes,3> stored;
            for(int as_float=0;as_float<=1;++as_float) {
                e.submit(input);e.invoke();Outputs out{};
                for(unsigned k=0;k<out.size();++k){out[k].index=k;out[k].want_float=as_float;}
                ok(rknn_outputs_get(e.ctx,9,out.data(),nullptr),"diagnostic output");
                for(int h=0;h<3;++h) {
                    int k=1+3*h,g=80>>h,n=g*g;
                    auto& a=e.attr[k];auto& o=out[k];
                    const auto* p=static_cast<const unsigned char*>(o.buf);
                    if(!as_float) {
                        demand(o.size==a.size,"native byte count");
                        stored[h]=Bytes(p,p+o.size);
                        continue;
                    }
                    demand(o.size==4*a.n_elems && a.n_elems==unsigned(n*nc),"runtime FP32 length");
                    Tensor v{a,stored[h].data()};
                    const auto* f=static_cast<const float*>(o.buf);
                    float lo=INFINITY,hi=-INFINITY,mx=0;
                    int nmin=0,accepted=0,ties=0,all=0,changed=0;
                    for(int j=0;j<n*nc;++j){
                        float x=v[j],err=std::abs(x-f[j]);
                        demand(std::isfinite(x) && std::isfinite(f[j]),"nonfinite probability");
                        changed+=err>0;mx=std::max(mx,err);
                        if(x<lo){lo=x;nmin=0;}
                        nmin+=x==lo;hi=std::max(hi,x);
                    }
                    for(int j=0;j<n;++j){
                        float best=-INFINITY;int equal=0;
                        for(int c=0;c<nc;++c){
                            float x=v[j+c*n];
                            if(x>best){best=x;equal=0;}
                            equal+=x==best;
                        }
                        if(best>floor_score){accepted++;ties+=equal>1;all+=equal==nc;}
                    }
                    report<<std::setprecision(12)<<i<<','<<g<<','<<nc<<','<<a.n_elems<<','<<get_type_string(a.type)
                      <<','<<a.scale<<','<<a.zp<<','<<lo<<','<<hi<<','<<nmin<<','<<accepted<<','<<ties<<','<<all<<','<<mx<<','<<changed
                      <<','<<hash256(stored[h])<<','<<hash256(Bytes(p,p+o.size))<<','<<hash256(Bytes(rgb.data,rgb.data+e.n))<<'\n';
                }
                ok(rknn_outputs_release(e.ctx,9,out.data()),"diagnostic release");
            }
        }
        report.close();demand(bool(report),"write diagnostic CSV");
    } catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
