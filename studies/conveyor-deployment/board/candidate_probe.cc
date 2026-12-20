// Non-timed, no inference. Restore each raw reference using its compiled model's metadata.
// Save all above-floor candidates in stable score order. Require bitwise stock decoder results.
#include "src/engine.hpp"
#include <limits>
struct CandidateRecord {
    int32_t grid, cls;
    float score, x1, y1, x2, y2;
    int32_t action;
    int32_t rx1, ry1, rx2, ry2;
};
static_assert(sizeof(CandidateRecord)==48);
struct Indexed {int cell; Candidate box;};
void inspect(const Attrs& a,const Outputs& o,std::vector<CandidateRecord>& rec,std::vector<Det>& kept) {
    std::vector<Indexed> boxes;
    int k=0;
    for (int h=0;h<3;++h) {
        const int g=80>>h, size=g*g, step=side/g;
        Tensor b{a[3*h],o[3*h].buf},p{a[3*h+1],o[3*h+1].buf};
        for(int i=0;i<size;++i,++k) {
            float top=0;int label=-1;
            for(int c=0;c<4;++c) {
                float prob=p[c*size+i];demand(std::isfinite(prob),"invalid probability");
                if(prob>top){top=prob;label=c;}
            }
            if(top<=floor_score)continue;
            demand(top<=1.000001f && label>=0,"probability out of range");
            float x=(i%g)+.5f, y=(i/g)+.5f;
            float l=distance(b,i,size),t=distance(b,i+16*size,size);
            float r=distance(b,i+32*size,size),bt=distance(b,i+48*size,size);
            boxes.push_back({k,{label,(x-l)*step,(y-t)*step,(x+r)*step,(y+bt)*step,top}});
        }
    }
    demand(k==8400,"grid size");
    std::stable_sort(boxes.begin(),boxes.end(),[](auto& x,auto& y){return x.box.score>y.box.score;});
    std::vector<Candidate> keep;
    auto restore=[](float x){return int(std::clamp(x,0.f,float(side))*float(side)/side);};
    for(auto& idx:boxes) {
        auto& x=idx.box;
        Det d{x.cls,restore(x.x1),restore(x.y1),restore(x.x2),restore(x.y2),x.score};
        // Positive = 1-based detection; -1 suppressed; -2 degenerate; 0 unexamined after cap.
        int action=0;
        if(kept.size()<max_boxes){
            for(const auto& b:keep)if(b.cls==x.cls && nms_overlap(b,x)>nms_thresh){action=-1;break;}
            if(!action){
                if(d.x1>=d.x2 || d.y1>=d.y2)action=-2;
                else {keep.push_back(x);kept.push_back(d);action=int(kept.size());}
            }
        }
        rec.push_back({idx.cell,x.cls,x.score,x.x1,x.y1,x.x2,x.y2,action,d.x1,d.y1,d.x2,d.y2});
    }
}
int main(int argc,char**argv)try{
    demand(argc==6,"MODEL ORDER REFS PREDICTIONS DEST");
    const fs::path ref=argv[3],pred=argv[4],dest=argv[5];
    Engine e(argv[1],4,"u8_nhwc");
    std::ifstream order(argv[2]);demand(bool(order),"order");
    demand(fs::create_directory(dest),"new destination required");
    std::ofstream frames(dest/"images.csv"),part(dest/"tensors.csv"),bin(dest/"candidates.bin",std::ios::binary);
    frames<<"seq,image,raw_sha256,det_hash,start_record,candidates,kept,text_sha256\n";
    part<<"seq,output,offset,bytes,elements,dtype,zero_point,scale,sha256\n"<<std::setprecision(std::numeric_limits<float>::max_digits10);
    std::string name;uint32_t seq=0;uint64_t offset=0;
    while(std::getline(order,name)){
        demand(!name.empty() && fs::path(name).filename()==name && name.find(',')==std::string::npos,"filename");
        std::ifstream raw(ref/(std::to_string(seq)+".bin"),std::ios::binary|std::ios::ate);
        demand(bool(raw),"raw reference open");
        const size_t sz=raw.tellg();
        demand(sz==8400*69||sz==8400*69*2||sz==8400*69*4||(sz>8400*69 && sz<8400*69*4),"reference size");
        Bytes bytes(sz);raw.seekg(0);raw.read((char*)bytes.data(),sz);demand(bool(raw),"raw read");
        Outputs o{};size_t off=0;
        for(unsigned i=0;i<9;i++){
            const auto& a=e.attr[i];
            demand(off+a.size<=bytes.size(),"tensor bounds");
            o[i].index=i;o[i].size=a.size;o[i].buf=bytes.data()+off;
            Bytes b(bytes.begin()+off,bytes.begin()+off+a.size);
            part<<seq<<','<<i<<','<<off<<','<<a.size<<','<<a.n_elems<<','<<get_type_string(a.type)<<','<<a.zp<<','<<a.scale<<','<<hash256(b)<<'\n';
            off+=a.size;
        }
        demand(off==bytes.size(),"tensor lengths");
        std::vector<Det> real,checked;std::vector<CandidateRecord> rec;
        decode(e.attr,o,4,640,real);inspect(e.attr,o,rec,checked);
        demand(real.size()==checked.size() && (real.empty() || std::memcmp(real.data(),checked.data(),real.size()*sizeof(Det))==0),"decode differs");
        std::ostringstream f;f<<std::fixed<<std::setprecision(8);
        for(auto d:real)f<<d.cls<<' '<<d.score<<' '<<double(d.x1+d.x2)/1280<<' '<<double(d.y1+d.y2)/1280<<' '<<double(d.x2-d.x1)/640<<' '<<double(d.y2-d.y1)/640<<'\n';
        std::string s=f.str();
        std::ifstream txt(pred/(fs::path(name).stem().string()+".txt"),std::ios::binary);
        demand(bool(txt),"formal prediction file");
        std::string stored((std::istreambuf_iterator<char>(txt)),{});
        demand(s==stored,"formal text differs");
        frames<<seq<<','<<name<<','<<hash256(bytes)<<','<<std::hex<<std::setw(16)<<std::setfill('0')<<fingerprint(real)<<std::dec
              <<','<<offset<<','<<rec.size()<<','<<real.size()<<','<<hash256(Bytes(s.begin(),s.end()))<<'\n';
        if(!rec.empty())bin.write((char*)rec.data(),rec.size()*sizeof(CandidateRecord));
        demand(bool(bin)&&bool(frames)&&bool(part),"write");
        offset+=rec.size();seq++;
    }
    frames.close();bin.close();part.close();demand(bool(bin)&&bool(frames)&&bool(part),"close");
    demand(seq==310 || seq==8,"expected familiar test or training pilot");
    std::cout<<"OFFLINE_COMPLETE "<<seq<<" "<<offset<<std::endl;
    return 0;
}catch(const std::exception& x){std::cerr<<"FAILED "<<x.what()<<std::endl;return 1;}
