// Controlled predecoded-image replay and input measurements on a single RK3566.
#include "engine.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>
#include <deque>
#include <set>
#include <cstdlib>

struct Images {
    std::vector<std::string> names;
    std::vector<cv::Mat> images;
    explicit Images(const fs::path& list,int nc) {
        cv::setNumThreads(1);
        std::ifstream f(list);
        std::string name;std::set<std::string> seen;
        while(std::getline(f,name)){
            if(!name.empty() && name.back()=='\r')name.pop_back();
            demand(!name.empty() && fs::path(name).filename()==name && name.find(',')==std::string::npos &&
                  seen.insert(fs::path(name).stem().string()).second,"invalid or duplicated manifest stem");
            cv::Mat bgr=cv::imread((list.parent_path()/name).string(),cv::IMREAD_COLOR),rgb;
            demand(bgr.cols==bgr.rows && bgr.cols==(nc==4 ? 640:200) && bgr.type()==CV_8UC3,"input shape");
            cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);names.push_back(name);images.push_back(rgb);
        }
        demand(!names.empty(),"manifest empty");
    }
    const cv::Mat& at(size_t i) const {return images.at(i%images.size());}
    std::string name(size_t i) const {return names.at(i%names.size());}
};
static void predict_file(const fs::path& path,const Row& r,int side0) {
    demand(!fs::exists(path),"duplicate output");
    std::ofstream f(path);f<<std::fixed<<std::setprecision(8);
    for(auto d:r.boxes) {
        f<<d.cls<<' '<<d.score<<' '<<double(d.x1+d.x2)/(2*side0)<<' '<<double(d.y1+d.y2)/(2*side0)<<' '
         <<double(d.x2-d.x1)/side0<<' '<<double(d.y2-d.y1)/side0<<'\n';
    }
    demand(bool(f),"prediction write");
}
static double replay(Engine& eng,const Images& imgs,std::vector<Row>& rows,double rate,const std::string& policy) {
    demand((policy=="fifo"||policy=="latest") && rate>0,"replay options");
    std::mutex mu;std::condition_variable cv;std::deque<size_t> q;
    bool done=false,abort=false;
    const auto t0=Clock::now()+std::chrono::milliseconds(100);
    std::thread producer([&]{
        for(size_t i=0;i<rows.size();++i) {
            auto target=t0+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(i/rate));
            std::this_thread::sleep_until(target);
            std::lock_guard<std::mutex> g(mu);
            if(abort)break;
            auto& r=rows[i];
            r.scheduled=1000.*i/rate;r.arrival=elapsed(t0);
            if(policy=="latest" && !q.empty()){
                auto j=q.back();q.pop_back();rows[j].status=2;rows[j].drop=r.arrival;
            }
            q.push_back(i);r.q_in=q.size();cv.notify_one();
        }
        std::lock_guard<std::mutex> g(mu);done=true;cv.notify_one();
    });
    try{
        for(;;) {
            size_t i;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock,[&]{return done||!q.empty();});
                if(done && q.empty())break;
                i=q.front();q.pop_front();rows[i].q_start=q.size();
                rows[i].start=elapsed(t0);
            }
            auto& r=rows[i];eng.infer(imgs.at(i),r);r.end=elapsed(t0);r.status=1;
        }
    }catch(...){
        {std::lock_guard<std::mutex> g(mu);abort=true;}
        producer.join();throw;
    }
    producer.join();
    return elapsed(t0);
}
static void write_frames(const fs::path& dest,const Images& imgs,const std::vector<Row>& rows){
    std::ofstream f(dest/"frames.csv");
    f<<"seq,image,status,scheduled_ms,arrival_ms,start_ms,end_ms,drop_ms,queue_on_arrival,queue_on_start,"
       "preprocess_ms,prepare_ms,input_api_ms,run_ms,get_ms,post_ms,cleanup_ms,total_ms,raw_sha256,det_hash,"
       "detections,prepare_cpu_ms,input_cpu_ms,elements,changed,max_abs,sum_abs\n";
    f<<std::fixed<<std::setprecision(9);
    for(size_t i=0;i<rows.size();++i){
        auto& r=rows[i];
        f<<i<<','<<imgs.name(i)<<','<<r.status<<','<<r.scheduled<<','<<r.arrival<<','<<r.start<<','<<r.end<<','
         <<r.drop<<','<<r.q_in<<','<<r.q_start;
        for(double s:r.stage)f<<','<<s;
        f<<','<<r.total<<','<<r.raw_hash<<','<<std::hex<<std::setw(16)<<std::setfill('0')<<r.det_hash
         <<std::dec<<','<<r.boxes.size()<<','<<r.prep_cpu<<','<<r.api_cpu<<','<<r.compared<<','<<r.changed<<','
         <<std::setprecision(15)<<r.max_abs<<','<<r.sum_abs<<std::setprecision(9)<<'\n';
    }
    demand(bool(f),"frame log write");
}
static void calls(Engine& eng,const Images& imgs,const fs::path& dest,bool micro,int warm,int count) {
    cv::Mat input;
    if(micro) cv::resize(imgs.at(0),input,cv::Size(side,side),0,0,cv::INTER_LINEAR);
    else input=cv::Mat(side,side,CV_8UC3,cv::Scalar(114,114,114));
    auto in=eng.prepare(input.data);
    if(!micro){eng.submit(in);for(int i=0;i<warm;++i)eng.invoke();}
    std::vector<std::array<double,2>> times(count);
    for(int i=0;i<count;++i){
        if(micro){
            auto t0=Clock::now();double c=cpu_ms();
            eng.submit(in);
            double d=cpu_ms()-c;times[i]={elapsed(t0),d};
        }else{
            auto t0=Clock::now();eng.invoke();auto t1=Clock::now();
            times[i]={elapsed(t0,t1),0};
        }
    }
    std::ofstream f(dest/"calls.csv");f<<"call,wall_ms,thread_cpu_ms\n"<<std::fixed<<std::setprecision(9);
    for(int i=0;i<count;i++){f<<i<<','<<times[i][0]<<',';if(micro)f<<times[i][1];f<<'\n';}
    demand(bool(f),"call log write");
}
int main(int argc,char** argv){
    try{
        if(argc!=13){
            std::cerr<<"sr_bench MODEL ORDER_TXT NC OUTPUT MODE TASK WARMUP COUNT HZ SECONDS POLICY REFERENCE_OR_DASH\n";return 2;
        }
        std::string model=argv[1],mode=argv[5],task=argv[6],policy=argv[11],ref=argv[12];
        int nc=std::stoi(argv[3]),warm=std::stoi(argv[7]),count=std::stoi(argv[8]);
        double hz=std::stod(argv[9]),duration=std::stod(argv[10]);fs::path dest=argv[4];
        demand(count>0 && warm>=0 && (task!="stream" || std::abs(hz*duration-count)<1e-6),"count");
        demand(fs::create_directory(dest),"output directory exists");
        auto t=Clock::now(); Images imgs(argv[2],nc);double preload=elapsed(t);
        t=Clock::now();Engine eng(model,nc,mode);double setup=elapsed(t);
        double wall=0;
        if(task=="call"||task=="micro") {
            demand(mode=="u8_nhwc" && (task!="micro" || warm==0),"benchmark mode");
            t=Clock::now();calls(eng,imgs,dest,task=="micro",warm,count);wall=elapsed(t);
        }else{
            bool predict=task=="predict",check=task=="check",valid=predict||check;
            demand(valid || task=="input" || task=="process" || task=="stream","task");
            Row warmup;
            for(int i=0;i<warm;++i)eng.infer(imgs.at(i),warmup);
            std::vector<Row> rows(count);
            if(task=="stream")wall=replay(eng,imgs,rows,hz,policy);
            else{
                demand(size_t(count)==imgs.names.size(),"full split must be measured exactly once");
                bool write=predict && ref!="-";demand(!check || ref!="-","missing reference");
                if(write)demand(fs::create_directory(ref),"raw reference exists");
                t=Clock::now();
                for(int i=0;i<count;i++){
                    auto& r=rows[i];r.start=elapsed(t);
                    eng.infer(imgs.at(i),r,valid,fs::path(ref)/(std::to_string(i)+".bin"),write,check);
                    r.end=elapsed(t);r.status=1;
                }
                wall=elapsed(t);
                demand(fs::create_directory(dest/"predictions"),"prediction directory");
                for(int i=0;i<count;i++){
                    auto stem=fs::path(imgs.name(i)).stem().string();
                    predict_file(dest/"predictions"/(stem+".txt"),rows[i],imgs.at(i).cols);
                }
            }
            write_frames(dest,imgs,rows);
        }
        std::ofstream f(dest/"summary.json");
        f<<std::setprecision(13)<<"{\"mode\":\""<<mode<<"\",\"task\":\""<<task<<"\",\"policy\":\""<<policy
         <<"\",\"count\":"<<count<<",\"warmup\":"<<warm<<",\"hz\":"<<hz<<",\"duration\":"<<duration
         <<",\"classes\":"<<nc<<",\"images\":"<<imgs.names.size()<<",\"wall_ms\":"<<wall
         <<",\"preload_ms\":"<<preload<<",\"setup_ms\":"<<setup<<",\"init_ms\":"<<eng.init_ms
         <<",\"allocation_ms\":"<<eng.allocation_ms<<",\"binding_ms\":"<<eng.binding_ms<<"}\n";
        f.close();demand(bool(f),"summary write");
        std::cout<<"COMPLETE "<<task<<" "<<mode<<" "<<count<<std::endl;
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAILED "<<e.what()<<std::endl;return 1;}
}
