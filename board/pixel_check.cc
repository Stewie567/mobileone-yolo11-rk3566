// Offline comparison of the image bytes used by the host and device programs.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <stdexcept>
extern "C" unsigned char *SHA256(const unsigned char*, size_t, unsigned char*);
namespace fs=std::filesystem;
static std::string digest(const cv::Mat &x) {
    if (x.type()!=CV_8UC3 || !x.isContinuous()) throw std::runtime_error("RGB layout");
    unsigned char h[32];
    if (!SHA256(x.data,x.total()*x.elemSize(),h)) throw std::runtime_error("digest");
    std::ostringstream s;
    for (unsigned char v:h) s << std::hex << std::setw(2) << std::setfill('0') << unsigned(v);
    return s.str();
}
int main(int argc,char** argv) {
    cv::setNumThreads(1);
    std::cout << "source,row,width,decoded,prepared\n";
    for(int j=1;j<argc;++j) {
        fs::path f(argv[j]);std::ifstream src(f);
        if (!src) throw std::runtime_error("missing manifest");
        std::string name;size_t n=0;
        while(std::getline(src,name)) {
            if (!name.empty() && name.back()=='\r') name.pop_back();
            if (name.empty() || fs::path(name).filename()!=name) throw std::runtime_error("name");
            cv::Mat bgr=cv::imread((f.parent_path()/name).string(),cv::IMREAD_COLOR);
            if (bgr.rows!=bgr.cols || (bgr.rows!=640 && bgr.rows!=200) || bgr.type()!=CV_8UC3)
                throw std::runtime_error("shape");
            cv::Mat rgb,dst;
            cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
            cv::resize(rgb,dst,cv::Size(640,640),0,0,cv::INTER_LINEAR);
            std::cout << f.parent_path().filename().string() << "," << n++ << "," << bgr.cols
                      << "," << digest(rgb) << "," << digest(dst) << "\n";
        }
        if (!n) throw std::runtime_error("no images");
    }
    std::cerr<<"OpenCV "<<CV_VERSION<<" on "<<argc-1<<" lists\n";
    return !std::cout;
}
