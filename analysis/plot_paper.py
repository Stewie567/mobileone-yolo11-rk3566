"""Render the four figures and two supplementary figures from repository records.

Run from the repository root with Python 3.10 or newer. See docs/PAPER.md.
Example: python analysis/plot_paper.py --formats svg --out runs/paper
"""
import argparse, csv, os, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "results"
TIMING = ROOT / "realtime" / "results"
RECORDS = ROOT / "realtime" / "records"

os.environ.setdefault('SOURCE_DATE_EPOCH','1797379200')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from PIL import Image

# All page dimensions and typographic positions are in points.
W=170*72/25.4
INK='#182D39'; MUTED='#405461'; GRID='#D9E2E6'; LIGHT='#EEF3F5'
BLUE='#146792'; PALER='#E0EEF5'; DARK='#084B70'
AMBER='#EEB451'; ORANGE='#BA4F10'; TEAL='#007765'; GREEN='#C0E0D9'
GREY='#BBCAD1'; WHITE='#FFFFFF'
FONT=8.5
HYBRID='MobileOne-Hybrid-6'
BOUND='f16_bind_lut'; DEFAULT='u8_nhwc'
def config(font):
    fm.findfont(fm.FontProperties(family=font),fallback_to_default=False)
    mpl.rcParams.update({'font.family':font,'font.size':FONT,'font.weight':'normal',
       'axes.labelsize':9,'axes.labelcolor':INK,'axes.edgecolor':MUTED,
       'axes.linewidth':1,'axes.spines.right':False,'axes.spines.top':False,
       'xtick.labelsize':8.3,'ytick.labelsize':8.3,'xtick.color':INK,'ytick.color':INK,
       'xtick.major.width':1,'ytick.major.width':1,'xtick.major.size':3,'ytick.major.size':3,
       'xtick.major.pad':3,'ytick.major.pad':3,'text.color':INK,'lines.linewidth':1.35,
       'lines.solid_capstyle':'round','lines.dash_capstyle':'butt','patch.linewidth':1,
       'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'rk3566-article',
       'axes.formatter.useoffset':False,'figure.facecolor':WHITE,'savefig.facecolor':WHITE,
       'path.simplify':False,'legend.frameon':False,'legend.fontsize':FONT,'legend.borderpad':0,
       'axes.unicode_minus':True,'savefig.transparent':False,'figure.dpi':144})
def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plotted_nodes():
    """Select the exact local and accumulated estimates, including finite counts."""
    graphs = {
        "MobileOne": read_csv(EXAMPLES / "mobileone_node_statistics.csv"),
        "YOLO11n": read_csv(EXAMPLES / "yolo11n_node_statistics.csv"),
    }

    def point(panel, graph, series, node, prefix):
        match, = (row for row in graphs[graph] if row["layer_name"] == node)
        return dict(panel=panel, series=series, node=node,
                    n=match[prefix + "_cos_n"], cosine_mean=match[prefix + "_cos_mean"])

    front = [point("a", "MobileOne", measure, node, measure.lower())
             for measure in ("Single", "Entire")
             for node in ("relu", "relu_1", "relu_2", "relu_3")]
    outputs = [point("b", graph, graph, node, "entire")
               for graph in graphs for node in ("matmul_1_mm", "sigmoid")]
    return front + outputs


def replay_trace():
    """Round 2 for the two extended runs, retaining replaced arrivals."""
    rows = []
    for model in ("MobileOne_MMSE", "H6_bound"):
        run = f"r2_{model}_30_latest_60s"
        for item in read_csv(RECORDS / "long_streams" / run / "frames.csv"):
            rows.append(dict(run=run, **{k: item[k] for k in ("seq", "status", "arrival_ms", "end_ms")}))
    return rows


def historical_timings():
    """Select three integer models from batch I and all six prefixes from batch H."""
    records = []
    for batch in ("initial", "hybrids"):
        for row in read_csv(EXAMPLES / f"processing_{batch}_per_image_timings.csv"):
            if batch == "initial" and row["model"] == "Hybrid-6":
                continue  # The bridge observation has a separate batch identity.
            records.append(dict(config_id=row["model"], round=row["round"],
                                index=row["index"], total_ms=row["total_ms"]))
    return records


def canvas(height):
    fig=plt.figure(figsize=(W/72,height/72));fig.h=height
    return fig
def axes(f,x,y,w,h):
    return f.add_axes((x/W,1-(y+h)/f.h,w/W,h/f.h))
def txt(f,x,y,s,size=FONT,b=False,c=INK,ha='left',va='center',**kw):
    return f.text(x/W,1-y/f.h,s,ha=ha,va=va,color=c,fontsize=size,
                  weight='bold' if b else 'normal',linespacing=1.25,**kw)
def line(f,x1,y1,x2,y2,color=GRID,width=1,**kw):
    f.add_artist(Line2D([x1/W,x2/W],[1-y1/f.h,1-y2/f.h],color=color,lw=width,
        transform=f.transFigure,clip_on=False,solid_capstyle='butt',**kw))
def rect(f,x,y,w,h,face,edge='none',lw=1):
    f.add_artist(Rectangle((x/W,1-(y+h)/f.h),w/W,h/f.h,transform=f.transFigure,
                           facecolor=face,edgecolor=edge,linewidth=lw))
def symbol(f,x,y,marker,color,ms=5.7,openmark=False):
    f.add_artist(Line2D([x/W],[1-y/f.h],transform=f.transFigure,ls='',marker=marker,
        ms=ms,mfc=WHITE if openmark else color,mec=color,mew=1.25))
def letter(f,x,y,code,label,delta=14):
    txt(f,x,y,code,11.2,True)
    txt(f,x+delta,y,label,9.6,True)
def grid(a,direction='y'):
    a.set_axisbelow(True);a.grid(axis=direction,color=GRID,linewidth=1)
def key(f,x,y,s,mark,col,style='',ring=False):
    if style:line(f,x,y,x+18,y,col,1.4,linestyle=style)
    symbol(f,x+9,y,mark,col,6.4 if ring else 4.8,ring)
    txt(f,x+23,y,s)
def tile(f,x,y,w,label,face=PALER,c=DARK,b=False):
    rect(f,x,y-7.6,w,15.2,face)
    txt(f,x+w/2,y,label,8.25,b,c,ha='center')

def figure_1():
    """Schematic only. Letters A, B, C denote successive arrivals, not measurements."""
    f=canvas(286)
    for x,s in [(3,'Comparison'),(217,'Held fixed'),(352,'Measurements')]:
        txt(f,x,10,s,9.5,True)
    for y in [21,107,192,284]:line(f,3,y,W-3,y,MUTED if y in (21,284) else GREY,1.15 if y in (21,284) else 1)
    letter(f,3,34,'a','Precision and calibration')
    for y,name in [(55,'YOLO11n'),(73,'MobileOne')]:
        txt(f,17,y,name)
        for x,w,s in [(69,30,'FP'),(102,45,'Normal'),(150,47,'MMSE')]:
            tile(f,x,y,w,s)
    txt(f,17,91,'MobileOne')
    tile(f,69,91,128,'Hybrid-1 to Hybrid-6',LIGHT,INK)
    txt(f,217,64,'234 conveyor images\nCommon decoder\nCalibration set per pair')
    txt(f,352,64,'Detection accuracy\nPaired differences\nNode similarity')
    letter(f,3,120,'b','Input to a fixed detector')
    txt(f,17,141,'Runtime')
    for x,w,s in [(69,42,'UINT8'),(114,40,'FP32'),(157,40,'FP16')]:tile(f,x,141,w,s)
    txt(f,17,159,'Direct')
    tile(f,69,159,61,'FP16 scalar',LIGHT,INK);tile(f,133,159,64,'FP16 LUT',LIGHT,INK)
    txt(f,17,177,'Bound');tile(f,69,177,128,'FP16 LUT in bound memory',GREEN,INK)
    txt(f,217,149,'Compiled Hybrid-6\nSame 234 images\nSame postprocessing')
    txt(f,352,149,'Time by stage\nCalling-thread CPU time\nPrediction agreement')
    letter(f,3,205,'c','Independent arrivals')
    txt(f,89,220,'In service',8,False,MUTED,ha='center')
    txt(f,157,220,'Waiting',8,False,MUTED,ha='center')
    for y,policy in [(237,'FIFO'),(258,'Latest')]:
        txt(f,17,y,policy)
        tile(f,73,y,32,'A',BLUE,WHITE,True)
        tile(f,125,y,30,'B',LIGHT,MUTED);tile(f,159,y,30,'C',GREEN,INK,True)
        if policy=='Latest':line(f,125,y+7.6,155,y-7.6,ORANGE,1.65)
    txt(f,17,275,'Under latest, C replaces B while A runs.',8,False,MUTED)
    txt(f,217,239,'Detector and input path\nImage order and rate\n10, 20 or 30 images/s')
    txt(f,352,239,'Wait and response time\nReplaced arrivals\nTimely results per arrival')
    return f

def figure_2():
    rows=plotted_nodes()
    assert len(rows)==12
    f=canvas(208)
    letter(f,2,10,'a','MobileOne front end')
    letter(f,247,10,'b','Downstream outputs')
    key(f,34,30,'Local','o',BLUE,'-',True);key(f,112,30,'Accumulated','D',ORANGE,'--')
    key(f,278,30,'MobileOne','o',BLUE,'',True);key(f,372,30,'YOLO11n','s',TEAL)
    a=axes(f,40,48,183,119)
    grid(a)
    nodes=['relu','relu_1','relu_2','relu_3']
    a.set(ylim=(.96,1.0),xlim=(-.33,3.33),xticks=range(4),xticklabels=nodes,
          yticks=[.96,.97,.98,.99,1])
    a.set_ylabel('Cosine similarity',labelpad=4)
    for series,style,col,shape in [('Single','-',BLUE,'o'),('Entire','--',ORANGE,'D')]:
        d=[r for r in rows if r['series']==series]
        assert [r['node'] for r in d]==nodes and all(int(r['n'])==35 for r in d)
        yy=[float(r['cosine_mean']) for r in d]
        a.plot(range(4),yy,color=col,ls=style,lw=1.5,marker=shape,ms=7.2 if shape=='o' else 4.2,
               mec=col,mfc=WHITE if shape=='o' else col,mew=1.35 if shape=='o' else 1,zorder=4,clip_on=False)
        for k,y in enumerate(yy):
            if (series=='Single' and k==3) or (series=='Entire' and k in (0,3)):
                a.annotate(f'{y:.5f}',(k,y),xytext=(-9 if k==0 else 8,-19 if k==0 else -13),
                    textcoords='offset points',ha='left' if k==0 else 'right',fontsize=8.1,color=INK,
                    bbox=dict(fc=WHITE,ec='none',pad=.6))
    txt(f,131,198,'Ordered nodes (n = 35 each)',8.5,ha='center')
    a=axes(f,287,48,187,119);grid(a)
    a.set(ylim=(.75,1.00),xlim=(-.5,1.5),xticks=(0,1),xticklabels=('Attention','Classification'),
          yticks=[.75,.80,.85,.90,.95,1])
    a.set_ylabel('Accumulated cosine similarity',labelpad=4)
    a.axvline(.5,color=GRID,lw=1,ls='--')
    for row in [r for r in rows if r['panel']=='b']:
        m=row['series']=='MobileOne';y=float(row['cosine_mean'])
        x=(0 if row['node']=='matmul_1_mm' else 1)+(-.18 if m else .18)
        a.scatter([x],[y],marker='o' if m else 's',ec=BLUE if m else TEAL,fc=WHITE if m else TEAL,
                  s=42 if m else 26,lw=1.45,zorder=4)
        a.annotate(f"{y:.5f}\nn = {row['n']}",(x,y),xytext=(0,7),ha='center',va='bottom',
                   textcoords='offset points',fontsize=8,linespacing=1.1,
                   bbox=dict(fc=WHITE,ec='none',pad=.7))
    txt(f,334,198,'matmul_1_mm',8.2,False,MUTED,ha='center')
    txt(f,427,198,'sigmoid',8.2,False,MUTED,ha='center')
    return f

def figure_3():
    modes=[DEFAULT,'f32_nhwc','f16_nhwc','f16_pass_scalar','f16_pass_lut',BOUND]
    by={r['mode']:r for r in read_csv(TIMING / "input_summary.csv") if r['model']==HYBRID}
    assert len(by)==6
    d=[by[k] for k in modes]
    col=lambda name:np.array([float(r[name]) for r in d])
    stages=[col('run_ms_mean'),col('prepare_ms_mean'),col('input_api_ms_mean'),
            sum(col(i+'_ms_mean') for i in ['preprocess','get','post','cleanup'])]
    means=col('total_ms_mean');sds=col('total_ms_sd')
    assert np.allclose(sum(stages),means,atol=1e-6,rtol=0)
    gain=100*(1-means[-1]/means[0])
    f=canvas(253)
    colors=[DARK,AMBER,'#46A595','#D5E0E5']
    for x,k,c in zip([5,96,215,369],['NPU call','Input preparation','Input API or synchronization','Other stages'],colors):
        rect(f,x,6,12,9,c);txt(f,x+17,10.5,k)
    line(f,4,23,W-4,23)
    txt(f,4,35,'Runtime conversion',9,True)
    txt(f,W-5,35,'Total (ms)',9,True,ha='right')
    txt(f,4,130,'Normalized FP16',9,True)
    ys=[54,80,106,149,175,201]
    a=axes(f,92,46,300,175)
    a.set(xlim=(0,110),ylim=(221,46),xticks=np.arange(0,111,20),yticks=[])
    grid(a,'x');a.spines['left'].set_visible(False)
    a.set_xlabel('Time per image (ms)',labelpad=3)
    base=np.zeros(6)
    for s,c in zip(stages,colors):
        a.barh(ys,s,left=base,height=16.5,color=c,edgecolor='none',zorder=2)
        base+=s
    for k,(yy,lab) in enumerate(zip(ys,['UINT8 (default)','FP32','FP16','Scalar','LUT','LUT, bound'])):
        strong=k in [0,5]
        txt(f,5,yy,lab,8.6,strong,INK)
        txt(f,W-5,yy,f'{means[k]:.3f} ± {sds[k]:.3f}',8.6,strong,INK,ha='right')
        a.text(stages[0][k]/2,yy,f'{stages[0][k]:.3f}',color=WHITE,ha='center',va='center',size=8.5)
        for i in [1,2]:
            if stages[i][k]>=13:
                a.text(sum(stages[:i])[k]+stages[i][k]/2,yy,f'{stages[i][k]:.3f}',
                       ha='center',va='center',size=8.4,color=INK)
    a.errorbar(means,ys,xerr=sds,fmt='none',elinewidth=1.12,ecolor=INK,capsize=3.2,capthick=1.05,zorder=5)
    a.hlines(125,0,110,color=GRID,linewidth=1)
    a.annotate('',xy=(means[5],201),xytext=(means[0],201),
               arrowprops={'arrowstyle':'-|>','lw':1.35,'color':TEAL,'shrinkA':0,'shrinkB':0,'mutation_scale':9})
    a.vlines(means[0],195,207,color=TEAL,lw=1.35)
    a.text((means[0]+means[5])/2,191,f'{gain:.2f}% less than default',size=8.4,weight='bold',
           ha='center',color=TEAL,va='center',bbox=dict(fc=WHITE,ec='none',pad=.6))
    return f

# Additional figure functions

def figure_4():
    rows=[r for r in read_csv(TIMING / "stream_summary.csv") if float(r['duration_s'])==12]
    q={(r['model'],r['mode'],r['policy'],int(r['arrival_rate'])):r for r in rows}
    assert len(q)==24 and all(int(r['rounds'])==3 for r in rows)
    paths=[(HYBRID,DEFAULT,'Hybrid-6 default'),(HYBRID,BOUND,'Hybrid-6 bound'),
           ('MobileOne-MMSE',DEFAULT,'MobileOne-MMSE'),('YOLO11n-MMSE',DEFAULT,'YOLO11n-MMSE')]
    f=canvas(330);rates=[10,20,30]
    key(f,139,10,'FIFO','o',BLUE,'-',True);key(f,237,10,'Latest','D',ORANGE,'--')
    for j,(metric,label,panel,top,height) in enumerate([
        ('response_p95_ms','Response P95 (ms, log scale)','a',48,124),
        ('drop_percent','Arrivals replaced (%)','b',205,85)]):
        txt(f,2,top-17,panel,11.2,True)
        txt(f,7.5,top+height/2,label,8.7,False,INK,ha='center',rotation=90)
        for i,(model,mode,title) in enumerate(paths):
            left=49+i*108;wid=99
            if j==0:
                txt(f,left+wid/2,31,title,8.75,True,INK,ha='center')
                line(f,left,40,left+wid,40,TEAL if i==1 else GREY,1.65 if i==1 else 1)
            a=axes(f,left,top,wid,height)
            a.set_xlim(6,34);a.set_xticks(rates)
            if j==0:
                a.set_yscale('log');a.set_ylim(26,59000)
                a.set_yticks([30,100,300,1000,3000,10000,30000],
                             ['30','100','300','1,000','3,000','10,000','30,000'])
                a.yaxis.set_minor_locator(NullLocator())
            else:
                a.set_ylim(-5,76);a.set_yticks([0,20,40,60])
            a.tick_params(axis='x',labelsize=8)
            if i>0:a.tick_params(axis='y',which='both',left=False,labelleft=False);a.spines['left'].set_visible(False)
            grid(a)
            for policy,clr,ls,marker in [('fifo',BLUE,'-','o'),('latest',ORANGE,'--','D')]:
                yy=np.array([float(q[model,mode,policy,r][metric+'_mean']) for r in rates])
                err=np.array([float(q[model,mode,policy,r][metric+'_sd']) for r in rates])
                a.plot(rates,yy,color=clr,ls=ls,lw=1.45,zorder=2)
                ring=policy=='fifo'
                a.errorbar(rates,yy,yerr=err,fmt='none',color=clr,ecolor=clr,elinewidth=1.2,
                           capsize=3,capthick=1.1,zorder=3)
                a.plot(rates,yy,marker=marker,ms=7.5 if ring else 4.05,ls='none',mew=1.25 if ring else .8,
                    mfc=WHITE if ring else clr,mec=clr,zorder=4 if ring else 5)
                if j==0 or not ring:
                    text=f'{yy[-1]:,.2f}'+('%' if j else '')
                    a.annotate(text,(30,yy[-1]),xytext=(8,7 if ring else 6),
                        textcoords='offset points',ha='right',va='bottom',color=clr,
                        weight='bold' if i==1 else 'normal',fontsize=8.2,
                        bbox=dict(facecolor=WHITE,edgecolor='none',pad=.4),zorder=6)
    txt(f,260,320,'Arrival rate (images/s)',9,ha='center')
    return f

def figure_S1():
    d=replay_trace();assert len(d)==3600
    f=canvas(280)
    for j,(tag,name,mark) in enumerate([('H6_bound','Hybrid-6 bound','a'),('MobileOne_MMSE','MobileOne-MMSE','b')]):
        rows=[r for r in d if tag in r['run']]
        time=np.array([float(r['arrival_ms']) for r in rows])
        end=np.array([float(r['end_ms']) for r in rows])
        status=np.array([int(r['status']) for r in rows])
        assert len(rows)==1800 and set(status)=={1,2}
        top=25+j*121
        letter(f,3,top-16,mark,name)
        txt(f,W-5,top-16,f'{sum(status==1):,} completed     {sum(status==2):,} replaced',8.5,False,MUTED,ha='right')
        a=axes(f,41,top,W-49,75)
        a.set(xlim=(-.25,60.25),ylim=(30,90),xticks=np.arange(0,61,10),yticks=[30,50,70,90])
        a.set_ylabel('Response (ms)',fontsize=8.7,labelpad=4)
        grid(a)
        if not j:a.tick_params(axis='x',labelbottom=False)
        else:
            a.tick_params(axis='x',pad=14)
            a.set_xlabel('Actual arrival time (s)',labelpad=4)
        ok=status==1
        y=end[ok]-time[ok];assert min(y)>30 and max(y)<90
        a.scatter(time[ok]/1000,y,marker='o',s=2.3,c=BLUE,lw=0,zorder=4)
        # An event rug is in the margin, separate from the response scale.
        rug=axes(f,41,top+80,W-49,8);rug.set_xlim(a.get_xlim());rug.set_ylim(0,1);rug.set_axis_off()
        x=time[~ok]/1000
        for k in range(2):rug.vlines(x[k::2],.02+.51*k,.47+.51*k,lw=1,color=ORANGE)
        txt(f,36,top+84,'Replaced',8,False,MUTED,ha='right')
    return f

def figure_S2():
    d=historical_timings();s=read_csv(EXAMPLES / "Processing_9_Configurations.csv")
    assert len(d)==6318 and len(s)==9
    ids=['MobileOne-Normal','MobileOne-MMSE','YOLO11n-MMSE']+['Hybrid-'+str(i) for i in range(1,7)]
    unq={i:np.sort([float(r['total_ms']) for r in d if r['config_id']==i]) for i in ids}
    stats={r['config_id']:r for r in s}
    assert all(len(x)==702 for x in unq.values())
    for i in ids:assert abs(np.mean(unq[i])-float(stats[i]['total_mean_ms']))<1e-7
    f=canvas(208)
    letter(f,2,9,'a','Budget exceedance')
    letter(f,197,9,'b','Processing time and detection accuracy')
    a=axes(f,36.5,32,147,121);grid(a)
    a.set(xlim=(30,100),ylim=(0,103),xticks=[30,50,70,90],yticks=[0,25,50,75,100])
    a.set_xlabel('Processing budget (ms)',labelpad=4)
    a.set_ylabel('Images over budget (%)',labelpad=4)
    # Exact empirical survival function. Change points are recorded times.
    x=np.unique(np.r_[30.,np.concatenate(list(unq.values())),100.])
    y={i:(702-np.searchsorted(z,x,side='right'))*100/702 for i,z in unq.items()}
    stack=np.stack([y[i] for i in ids[3:]])
    a.fill_between(x,stack.min(0),stack.max(0),step='post',facecolor=GREEN,edgecolor='none')
    a.step(x,stack.max(0),where='post',color=TEAL,lw=1.1)
    a.step(x,stack.min(0),where='post',color=TEAL,lw=1.1)
    for i,c,ls,lw in [(ids[0],MUTED,'-',2.4),(ids[1],ORANGE,(0,(2,1.6)),1.4),(ids[2],BLUE,'--',1.5)]:
        a.step(x,y[i],where='post',color=c,ls=ls,lw=lw)
    for x0,label,colr in [(41.5,'MobileOne',INK),(52.5,'YOLO11n',BLUE),(77.7,'Hybrids',TEAL)]:
        a.text(x0,53,label,rotation=90,va='center',ha='center',fontsize=8.4,color=colr,
               bbox={'fc':WHITE,'ec':'none','pad':.6})
    names=['MobileOne-Normal','MobileOne-MMSE','YOLO11n-MMSE']+ids[3:]
    for j,(left,wid,field,title,xlim,ticks) in enumerate([(289,83,'total_mean_ms','Mean time (ms)',(30,92),[40,60,80]),
                                                          (391,84,'AP50_95','AP50:95 (%)',(32,48),[34,40,46])]):
        b=axes(f,left,32,wid,121)
        b.set(xlim=xlim,ylim=(8.6,-.6),xticks=ticks,yticks=range(9))
        b.tick_params(axis='y',length=0,pad=5,labelsize=8.1)
        b.set_yticklabels(names if j==0 else ['']*9);b.spines['left'].set_visible(False)
        grid(b,'x');b.set_xlabel(title,labelpad=4)
        for k,i in enumerate(ids):
            val=float(stats[i][field])*(100 if j else 1)
            clr=[MUTED,ORANGE,BLUE][k] if k<3 else TEAL
            b.hlines(k,xlim[0],xlim[1],color=LIGHT,lw=1,zorder=1)
            b.scatter([val],[k],marker=['o','s','^'][k] if k<3 else 'D',s=24 if k<3 else 17,
                    ec=clr,fc=WHITE if k==0 else clr,lw=1.15,zorder=4)
    key(f,4,197,'MobileOne-Normal','o',MUTED,'-',True)
    key(f,125,197,'MobileOne-MMSE','s',ORANGE,(0,(2,1.6)))
    key(f,247,197,'YOLO11n-MMSE','^',BLUE,'--')
    rect(f,366,192,16,10,GREEN,TEAL);txt(f,388,197,'Hybrid range')
    return f

def check_eps_glyph_names(path):
    """Reconcile FreeType's synthetic glyph names with embedded Type 42 names.

    On some Windows installations FreeType emits uniXXXXXXXX with the original
    glyph index. FontTools embeds the actual names. Only repair unresolved names,
    using the selected source font's exact glyph order. Positions never change.
    """
    from fontTools.ttLib import TTFont
    payload=path.read_bytes()
    pro,commands=payload.split(b'%%EndProlog',1)
    dictionaries={}
    for key,section in re.findall(rb'/FontName\s+/(\S+)\s+def(.*?)/sfnts',pro,re.S):
        dictionaries[key]=set(re.findall(rb'^/(\S+)\s+\d+\s+def',section.split(b'/CharStrings')[-1],re.M))
    orders={}
    for weight in ('normal','bold'):
        prop=fm.FontProperties(family=mpl.rcParams['font.family'],weight=weight)
        with TTFont(fm.findfont(prop,fallback_to_default=False)) as font:
            key=font['name'].getDebugName(6).encode('ascii')
            orders[key]=font.getGlyphOrder()
    current=None
    def fix(m):
        nonlocal current
        if m.group(1):
            current=m.group(1)
            return m.group(0)
        g=m.group(2)
        if g in dictionaries[current]:return m.group(0)
        if re.fullmatch(rb'uni[0-9a-fA-F]{8}',g):
            g=orders[current][int(g[3:],16)].encode('ascii')
        if g not in dictionaries[current]:
            raise ValueError('Unresolved EPS character: '+str((current,g)))
        return b'/'+g+b' glyphshow'
    commands=re.sub(rb'/(\S+)\s+[\d.]+\s+selectfont|/(\S+)\s+glyphshow',fix,commands)
    path.write_bytes(pro+b'%%EndProlog'+commands)

def export(name,fig,out,formats):
    stem=out/('Figure_'+name)
    # DejaVu Sans is wider than the Arial used in the reference artwork.
    # Leave the reference geometry and font sizes untouched for Arial.
    if mpl.rcParams['font.family'] == ['DejaVu Sans']:
        for label in fig.findobj(mpl.text.Text):
            label.set_fontsize(label.get_fontsize() * 0.90)
    fig.canvas.draw()
    # Check text bounds at the export size. All type is native vector text.
    rend=fig.canvas.get_renderer();bounds=fig.bbox
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text():continue
        bb=t.get_window_extent(rend)
        if bb.x0 < -1 or bb.x1 > bounds.x1+1 or bb.y0 < -1 or bb.y1 > bounds.y1+1:
            print(f'Check margin in {name}: {t.get_text()!r}',flush=True)
    for fmt in formats:
        if fmt in ('preview','tiff','png'):
            dpi=180 if fmt=='preview' else 600
            import io
            buf=io.BytesIO()
            fig.savefig(buf,dpi=dpi,format='png',facecolor='white')
            buf.seek(0)
            with Image.open(buf) as src:
                im=src.convert('RGB')
                if fmt=='tiff':im.save(stem.with_suffix('.tiff'),dpi=(dpi,dpi),compression='tiff_lzw')
                else:im.save(str(stem)+('_view.png' if fmt=='preview' else '.png'),dpi=(dpi,dpi),optimize=True)
        else:
            fig.savefig(stem.with_suffix('.'+fmt),format=fmt,dpi=600)
            if fmt == 'svg':
                path = stem.with_suffix('.svg')
                lines = path.read_text(encoding='utf-8').splitlines()
                path.write_bytes(('\n'.join(s.rstrip() for s in lines) + '\n').encode('utf-8'))
            if fmt=='eps':check_eps_glyph_names(stem.with_suffix('.eps'))
    print(stem.name,' '.join(formats),flush=True)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs'/'paper')
    families = {f.name for f in fm.fontManager.ttflist}
    default_font = next(f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in families)
    p.add_argument('--font', default=default_font, help='Font family (default: %(default)s)')
    p.add_argument('--formats',nargs='+',default=['svg','pdf','eps','png','tiff'],choices=['svg','pdf','eps','png','tiff','preview'])
    p.add_argument('--only',nargs='+',default=['1','2','3','4','S1','S2'],choices=['1','2','3','4','S1','S2'])
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    config(args.font)
    for k in args.only:export(k,globals()['figure_'+k](),args.out,args.formats)
if __name__=='__main__':main()
