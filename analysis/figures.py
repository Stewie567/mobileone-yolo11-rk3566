"""Regenerate the six manuscript figures from verified study tables and frame records."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
from datetime import datetime
from pathlib import Path
import csv, gzip, hashlib, json, math, argparse
from collections import Counter, defaultdict
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, MaxNLocator
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
INK='#182B3B'
MUTED='#435563'
BLUE='#1D5F96'
ORANGE='#B34C17'
TEAL='#00796A'
PURPLE='#72578F'
GREY='#718493'
PALE='#DBE3E8'
DARKGREY='#536778'
BLACK='#101B21'
DARKBLUE='#173F5F'
RED='#A2392C'
STAGE=['#305F8D','#55B39A','#D4843D','#BFC9D2']
DESIGN={'width_mm':174,'font_pt':9,'stroke_pt':1.05,'screen_dpi':300,'print_dpi':600}
W=DESIGN['width_mm']
LW=DESIGN['stroke_pt']
FONT=next((s for s in ('Arial','Liberation Sans','DejaVu Sans') if s in {x.name for x in font_manager.fontManager.ttflist}),'DejaVu Sans')
STYLE={'font.family':FONT,'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'text.color':INK,
      'xtick.labelsize':9,'ytick.labelsize':9,'axes.edgecolor':DARKGREY,'axes.labelcolor':INK,
      'xtick.color':INK,'ytick.color':INK,'axes.linewidth':LW,'axes.spines.top':False,'axes.spines.right':False,
      'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':LW,'ytick.major.width':LW,
      'axes.axisbelow':True,'axes.unicode_minus':True,'grid.color':PALE,'grid.linewidth':LW,
      'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','savefig.transparent':False,
      'pdf.fonttype':42,'ps.fonttype':3,'svg.fonttype':'none','svg.hashsalt':'rk3566',
      'lines.linewidth':1.35,'lines.markeredgewidth':LW,'lines.markersize':5.6,'patch.linewidth':LW,
      'legend.frameon':False,'legend.fontsize':9,'legend.handlelength':1.9,'legend.handletextpad':.55,
      'legend.columnspacing':1.6,'path.simplify':False,'savefig.pad_inches':0}
def need(test,*msg):
    if not test:raise ValueError(msg)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def where(rows,**selectors):
    return [r for r in rows if all(r[k]==str(v) for k,v in selectors.items())]
def one(rows,**selectors):
    m=where(rows,**selectors)
    need(len(m)==1,selectors,len(m))
    return m[0]
def canvas(height):
    f=plt.figure(figsize=(W/25.4,height/25.4),dpi=144)
    f.height_mm=height
    return f
def lab(f,x,y,s,align='left',color=INK,weight='normal',size=9,**kw):
    return f.text(x/W,1-y/f.height_mm,s,fontsize=size,ha=align,va='center',weight=weight,color=color,**kw)
def panel(f,x,y,letter,title):
    lab(f,x,y,letter,weight='bold',size=11)
    if title:lab(f,x+6,y,title,weight='bold')
def area(f,x,y,w,h):
    return f.add_axes([x/W,1-(y+h)/f.height_mm,w/W,h/f.height_mm])
def legend(f,y,lines,labels,ncol=None,**kw):
    return f.legend(lines,labels,bbox_to_anchor=(.5,1-y/f.height_mm),loc='center',ncol=ncol or len(labels),borderaxespad=0,**kw)
def nice(x):
    return f'{x:,.0f}'
def figure_1(tables):
    # This drawing uses boundaries and counts only. Widths are schematic.
    plan=read(ROOT/'protocol/matrix.csv')
    models=read(ROOT/'protocol/models.csv')
    belt=[m for m in models if m['model'].startswith('belt_')]
    tests=where(read(ROOT/'data/belt/manifest.csv'),split='test')
    calls=where(plan,phase='call')
    replay=where(plan,phase='stream',duration='12')
    inputs=where(plan,phase='input',model='belt_M_H6')
    need(len(calls)==3*len(models) and {x['count'] for x in calls}=={'200'},'calls')
    need(len(replay)==72 and len(inputs)==18 and len(belt)==12,'study scope')
    need({int(x['hz']) for x in replay}=={10,20,30} and {x['warm'] for x in plan if x['phase']!='micro'}=={'20'},'loads')
    f=canvas(119)
    ax=area(f,0,0,W,119)
    ax.set(xlim=(0,W),ylim=(119,0))
    ax.set_axis_off()
    def rule(x0,y0,x1,y1,c=PALE,ls='-',w=LW):
        ax.plot([x0,x1],[y0,y1],ls=ls,color=c,lw=w,solid_capstyle='butt')
    def arr(x0,y0,x1,y1,c=DARKGREY):
        ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=8,shrinkA=0,shrinkB=0,color=c,lw=LW))
    panel(f,1,4,'a','Conveyor tests and isolated calls')
    for x,s in [(3,'Trained detector'),(58,'RK3566 conversion'),(130,'Measurement')]:
        lab(f,x,12,s,weight='bold',color=MUTED)
    for y,s in [(19,'YOLO11n'),(26,'MobileOne-YOLO11')]:
        lab(f,3,y,s)
        arr(42,y,55,y)
    lab(f,58,19,'FP, Normal and MMSE')
    lab(f,58,26,'FP, Normal, MMSE and six hybrids')
    rule(115,19,118,19,DARKGREY);rule(115,26,118,26,DARKGREY);rule(118,19,118,26,DARKGREY)
    arr(118,22.5,127,22.5)
    lab(f,130,19,f'{len(belt)} models × {len(tests)} images')
    lab(f,130,26,'3 runs × 200 calls each')
    rule(1,32,173,32)
    panel(f,1,38,'b','One compiled Hybrid-6 detector, six input paths')
    start=3
    for width,color,line1,line2 in [(28,'#E6ECF0','Resize','or copy'),(32,'#D9F1E9','Prepare','input'),(36,'#F8E2CE','Submit or','synchronize'),(31,'#DAE9F6','Run','inference'),(37,'#E6ECF0','Read, decode','and release')]:
        ax.add_patch(Rectangle((start,46),width,14,fc=color,ec='none'))
        lab(f,start+width/2,50.5,line1,'center')
        lab(f,start+width/2,55.5,line2,'center')
        start+=width+1
    for p,q,y,txt,c in [(32,101,63,'Input handling',TEAL),(102,133,63,'NPU call',BLUE),(3,171,72,'Processing time per predecoded image',INK)]:
        q=min(q,174-1.5)
        rule(p,y-1,p,y+1,c);rule(q,y-1,q,y+1,c);rule(p,y+1,q,y+1,c)
        lab(f,(p+q)/2,y+4.6,txt,'center',color=c,weight='bold' if c==INK else 'normal')
    rule(1,81,173,81)
    panel(f,1,87,'c','Arrival of frame C while frame A is in service')
    def frame(x,y,s,c):
        ax.add_patch(Rectangle((x,y-3.5),10,7,edgecolor=c,fc='white',lw=LW))
        lab(f,x+5,y,s,'center',weight='bold',color=c)
    for y,label in [(98,'FIFO'),(109,'Latest')]:
        lab(f,3,y,label,weight='bold')
        frame(23,y,'A',BLUE)
        arr(35,y,41,y)
        if label=='FIFO':
            frame(43,y,'B',DARKGREY);frame(55,y,'C',TEAL)
            lab(f,70,y,'B and C wait')
        else:
            frame(43,y,'C',TEAL)
            lab(f,70,y,'C replaces B')
    rule(105,93,105,114)
    lab(f,111,96,'10, 20 or 30 images/s',weight='bold')
    lab(f,111,102.5,'4 implementations × 2 policies')
    lab(f,111,109,'3 runs × 12 s per condition')
    return f


def figure_2(tables):
    data=read(tables/'plotted_nodes.csv')
    m,y='belt_M_Normal','belt_Y_Normal'
    a=[one(data,model=m,node=n) for n in ('relu','relu_1','relu_2','relu_3')]
    b=[one(data,model=model,node=n) for n in ('matmul_1_mm','sigmoid') for model in (m,y)]
    f=canvas(125)
    need(len(data)==8 and all(r['images']=='35' for r in a+b),'validation set')
    for index,(lst,names,heading,top) in enumerate([
        (a,['ReLU 1','ReLU 2','ReLU 3','ReLU 4'],'MobileOne activations',0),
        (b,['MobileOne, attention','YOLO11n, attention','MobileOne, class output','YOLO11n, class output'],'Attention and classification',60)]):
        panel(f,1,top+4,'ab'[index],heading)
        ax=area(f,43,top+11,78,36)
        cols=['local_cos','cumulative_cos']
        vals=[[float(r[k+'_mean']) for r in lst] for k in cols]
        left=min(min(q) for q in vals)
        step=next(z for z in [.0002,.0005,.001,.002,.005,.01,.02,.05,.1,.2,.25,.5] if (1-left)/z<=5)
        k=max(2,math.ceil((1-left)/step))
        ticks=[1-i*step for i in range(k,-1,-1)]
        ax.set_xlim(ticks[0]-.12*step,1+.12*step)
        ax.set_xticks(ticks,[format(v,'.3f' if step<.01 else '.2f') for v in ticks])
        ax.set_ylim(3.5,-.5);ax.set_yticks(range(4),names)
        ax.grid(axis='x')
        ax.tick_params(axis='y',length=0,pad=6)
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('Mean cosine similarity',labelpad=4)
        for j,(metric,mark,col,head,x,off) in enumerate(zip(cols,['o','D'],[BLUE,ORANGE],['Local','Cumulative'],[134,160],[-.17,.17])):
            ax.plot(vals[j],np.arange(4)+off,marker=mark,linestyle='none',mec=col,mfc='white' if j==0 else col,ms=6,mew=1.4)
            lab(f,x,top+7,head,'center',weight='bold',color=col)
            for pos,r in enumerate(lst):
                lab(f,x,top+15.5+9*pos,f"{float(r[metric+'_mean']):.4f} ({r[metric+'_n']})",'center',size=9)
        for pos,r in enumerate(lst):
            ax.plot([vals[0][pos],vals[1][pos]],[pos-.17,pos+.17],color=GREY,zorder=1,lw=LW)
        if not index:
            for x,s,c,mk in [(59,'Local',BLUE,'o'),(80,'Cumulative',ORANGE,'D')]:
                f.add_artist(Line2D([(x-4)/W],[1-4/f.height_mm],transform=f.transFigure,linestyle='none',marker=mk,
                                    ms=5.6,mfc='white' if mk=='o' else c,mec=c,mew=1.4))
                lab(f,x,4,s,color=c)
    lab(f,172,121.5,'Parentheses give the number of finite values among 35 validation images.','right',color=MUTED)
    return f


H='belt_M_H6'
M='belt_M_MMSE'
Y='belt_Y_MMSE'
DEFAULT='u8_nhwc'
BOUND='f16_bind_lut'
PATHS=[DEFAULT,'f32_nhwc','f16_nhwc','f16_pass_scalar','f16_pass_lut',BOUND]
LABELS=['UINT8, runtime','FP32, runtime','FP16, runtime','FP16, scalar','FP16, lookup','FP16, bound']
DEPLOYS=[(H,DEFAULT),(H,BOUND),(M,DEFAULT),(Y,DEFAULT)]
NICKS=['Hybrid-6, default','Hybrid-6, bound','MobileOne, MMSE','YOLO11n, MMSE']
def figure_3(tables):
    data=read(tables/'input_summary.csv');checks=read(tables/'equivalence.csv')
    rows=[one(data,model=H,mode=m) for m in PATHS]
    need(all(float(r['images'])==222 and int(r['runs'])==3 for r in rows),'input sample')
    labels=[s if p==DEFAULT or one(checks,model=H,mode=p)['equivalent']=='1' else s+'*' for s,p in zip(LABELS,PATHS)]
    f=canvas(87)
    ax=area(f,37,16,108,56)
    key=['run_ms','prepare_ms','input_api_ms','preprocess_ms','get_ms','post_ms','cleanup_ms']
    times=np.array([[float(r[k]) for r in rows] for k in key])
    grouped=np.vstack([times[:3],times[3:].sum(axis=0)])
    total=np.array([float(r['total_ms']) for r in rows])
    sd=np.array([float(r['total_ms_sd']) for r in rows])
    need(np.allclose(grouped.sum(axis=0),total,atol=1e-6,rtol=0),'stage sum')
    ix=np.arange(len(rows))
    x=np.zeros(len(rows))
    for color,vals in zip(STAGE,grouped):
        ax.barh(ix,vals,left=x,height=.6,color=color,edgecolor='none',zorder=2)
        x+=vals
    ax.errorbar(total,ix,xerr=sd,fmt='|',ms=7,ecolor=INK,color=INK,lw=1.2,capthick=1.2,capsize=3,zorder=3)
    ax.set(ylim=(len(rows)-.5,-.5),xlim=(0,1.035*(total+sd).max()))
    ax.set_yticks(ix,labels)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.grid(axis='x')
    xmin,xmax=ax.get_xlim()
    ax.set_xticks([t for t in MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]).tick_values(xmin,xmax) if xmin<=t<=xmax])
    ax.set_xlabel('Processing time per image (ms)')
    lab(f,159,12,'Mean ± SD','center',weight='bold')
    for i,(t,s) in enumerate(zip(total,sd)):
        lab(f,159,16+56*(i+.5)/6,f'{t:.2f} ± {s:.2f}','center')
    handles=[Rectangle((0,0),1,1,fc=c,ec='none') for c in STAGE]
    legend(f,5,handles,['NPU call','Preparation','Input call or synchronization','Other stages'],handlelength=1.3)
    return f


def figure_4(tables):
    from matplotlib.transforms import ScaledTranslation
    short=where(read(tables/'stream_summary.csv'),duration=12)
    need(len(short)==24 and {int(r['runs']) for r in short}=={3},'replay conditions')
    f=canvas(146)
    opts=[dict(color=BLUE,ls='-',marker='o',mfc='white',ms=6,mew=1.35),dict(color=ORANGE,ls='--',marker='^',mfc=ORANGE,ms=5,mew=LW)]
    legend(f,5,[Line2D([],[],**s) for s in opts],['First-in, first-out (FIFO)','Latest waiting frame'],columnspacing=3)
    metrics=['response_p95_ms','by100_pct','replaced_pct']
    axes=['Response P95 (ms)','Within 100 ms (%)','Replaced (%)']
    rates=[10,20,30]
    for j,(metric,label) in enumerate(zip(metrics,axes)):
        top=20+j*39
        panel(f,1,top+1,'abc'[j],'')
        lo=min(float(r[metric])-float(r[metric+'_sd']) for r in short)
        hi=max(float(r[metric])+float(r[metric+'_sd']) for r in short)
        for c,((model,mode),name) in enumerate(zip(DEPLOYS,NICKS)):
            x=23+38.1*c
            ax=area(f,x,top,34,32)
            if j==0:lab(f,x+17,14,name,'center',weight='bold')
            for p,(policy,style) in enumerate(zip(['fifo','latest'],opts)):
                rows=[one(short,model=model,mode=mode,policy=policy,hz=hz) for hz in rates]
                mean=np.array([float(r[metric]) for r in rows])
                sd=[float(r[metric+'_sd']) for r in rows]
                # Shift symbols in print space to show both policies when values agree.
                shift=ScaledTranslation((-3.8 if p==0 else 3.8)/72,0.,f.dpi_scale_trans)
                ax.errorbar(rates,mean,yerr=sd,**style,transform=ax.transData+shift,
                            capsize=2.5,elinewidth=LW,capthick=LW,zorder=4-p)
            ax.set_xticks(rates);ax.set_xlim(7,33)
            if j==0:
                need(lo>0,'positive lower endpoints required for log axis')
                ax.set_yscale('log')
                ax.set_ylim(lo/1.65,hi*1.65)
                ticks=[10.**k for k in range(-2,8) if lo/1.65<10.**k<hi*1.65]
                if len(ticks)<3:
                    ticks=[i*10.**k for k in range(-2,8) for i in (1,3) if lo/1.65<i*10.**k<hi*1.65]
                ax.yaxis.set_major_locator(FixedLocator(ticks))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda t,_:nice(t)))
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ax.set_yticks([0,25,50,75,100])
                ax.set_ylim(min(-7,lo-3),max(107,hi+3))
            # Leave clearance for both the marker radius and its stroke at the extremes.
            lower,upper=ax.get_ylim()
            interval=np.log if j==0 else lambda x:x
            free=min(interval(lo)-interval(lower),interval(upper)-interval(hi))
            need(free*32*72/25.4/(interval(upper)-interval(lower))>4.5,'symbol or cap near boundary')
            ax.grid(axis='y')
            if c:ax.tick_params(labelleft=False,left=False)
            else:ax.set_ylabel(label,labelpad=4)
            if j<2:ax.tick_params(labelbottom=False,bottom=False)
    lab(f,96,142,'Arrival rate (images/s)','center')
    return f


def figure_S1(tables):
    records=read(ROOT/'records/board/stream.csv.gz')
    runs=read(tables/'stream_runs.csv')
    chosen=[];peak=100
    for model,mode in DEPLOYS[1:3]:
        row=one(runs,model=model,mode=mode,rep=2,duration=60,hz=30,policy='latest')
        obs=where(records,id=row['id'])
        need([int(r['seq']) for r in obs]==list(range(1800)),'trace order')
        complete=[r for r in obs if r['status']=='1']
        dropped=[r for r in obs if r['status']=='2']
        need(len(complete)==int(row['completed']) and len(dropped)==int(row['replaced']),'trace counts')
        x=[float(r['arrival_ms'])/1000 for r in complete]
        t=[float(r['end_ms'])-float(r['arrival_ms']) for r in complete]
        lost=[float(r['arrival_ms'])/1000 for r in dropped]
        peak=max(peak,max(t))
        need(sum(y<=100 for y in t)==int(row['by100']),'frame timing')
        chosen.append((x,t,lost))
    f=canvas(124)
    step=next(s for s in (20,25,40,50,100,200,250,500,1000,2000,5000,10000) if peak/s<5.8)
    for j,(x,t,lost) in enumerate(chosen):
        top=10+56*j
        panel(f,1,top-6,'ab'[j],NICKS[j+1])
        lab(f,172,top-6,f'{nice(len(x))} completed, {nice(len(lost))} replaced','right',color=MUTED)
        ax=area(f,20,top,152,35)
        ax.set_ylim(0,peak*1.08)
        ax.set_xlim(-.15,60.15)
        ax.set_yticks(np.arange(0,peak*1.08,step))
        ax.set_xticks(np.arange(0,61,10))
        ax.grid(axis='y')
        ax.tick_params(axis='x',bottom=False,labelbottom=False)
        ax.spines['bottom'].set_visible(False)
        ax.set_ylabel('Response (ms)')
        ax.axhline(100,ls=(0,(4,3)),color=GREY,lw=1.3)
        ax.plot(x,t,linestyle='none',marker='o',color=BLUE,ms=1.9,mew=0)
        ticks=area(f,20,top+35,152,6)
        ticks.set(xlim=(-.15,60.15),ylim=(0,2))
        for k in range(2):
            ticks.vlines(lost[k::2],k+.14,k+.86,colors=ORANGE,lw=LW)
        ticks.set_yticks([1],['Replaced'])
        ticks.tick_params(axis='y',length=0)
        ticks.set_xticks(np.arange(0,61,10))
        if not j:ticks.tick_params(labelbottom=False)
        else:ticks.set_xlabel('Enqueue time (s)')
    return f

def figure_S2(tables):
    frames=read(ROOT/'records/board/process.csv.gz')
    runs=read(ROOT/'records/board/runs.csv')
    a=read(tables/'process_summary.csv')
    scores=read(tables/'accuracy.csv')
    hybrids=['belt_M_H'+str(i) for i in range(1,7)]
    normal='belt_M_Normal'
    order=[normal,M,*hybrids,Y]
    display=['MobileOne, Normal','MobileOne, MMSE',*[f'Hybrid-{i}' for i in range(1,7)],'YOLO11n, MMSE']
    groups=defaultdict(list)
    model_by_id={r['id']:r['model'] for r in where(runs,phase='process')}
    for r in frames:groups[model_by_id[r['id']]].append(float(r['total_ms']))
    need(set(groups)==set(order) and {len(s) for s in groups.values()}=={666},'default-input measurements')
    f=canvas(157)
    panel(f,1,4,'a','Processing times above each budget')
    lab(f,172,4,'3 runs × 222 images per configuration','right',color=MUTED)
    ax=area(f,20,20,151,41)
    x=np.unique([0,*[x for vals in groups.values() for x in vals]])
    def exceed(v):return 100*(1-np.searchsorted(np.sort(v),x,side='right')/len(v))
    ys=np.array([exceed(groups[m]) for m in hybrids])
    ax.fill_between(x,ys.min(0),ys.max(0),step='post',color='#D4DFEB',linewidth=0)
    styles=[(normal,TEAL,(0,(5,2,1,2))),(M,ORANGE,(0,(4,2))),(Y,PURPLE,(0,(1,2))),(H,BLUE,'-')]
    handles=[Rectangle((0,0),1,1,fc='#D4DFEB',ec='none')]
    for model,col,style in styles:
        line,=ax.step(x,exceed(groups[model]),where='post',lw=1.6,color=col,ls=style)
        handles.append(line)
    legend(f,12.5,handles,['Hybrid range','M Normal','M MMSE','Y MMSE','Hybrid-6'],columnspacing=1.3)
    ax.set_ylim(-3,103);ax.set_yticks([0,25,50,75,100])
    xmin,xmax=max(0,x[1]-3),x[-1]+2
    ax.set_xlim(xmin,xmax);ax.grid(axis='y')
    ax.set_xticks([t for t in MaxNLocator(nbins=7,steps=[1,2,2.5,5,10]).tick_values(xmin,xmax) if xmin<=t<=xmax])
    ax.set_ylabel('Above budget (%)')
    ax.set_xlabel('Processing budget (ms)')
    panel(f,1,80,'b','Processing time and test accuracy')
    lab(f,172,80,'Filled symbols, study AP     Open symbols, COCO AP','right',color=MUTED)
    points=[one(a,model=n,mode=DEFAULT) for n in order]
    t=np.array([float(r['total_ms']) for r in points])
    sd=np.array([float(r['total_ms_sd']) for r in points])
    ap=100*np.array([float(one(scores,model=m,split='test',mode=DEFAULT)['AP5095']) for m in order])
    coco=100*np.array([float(one(scores,model=m,split='test',mode=DEFAULT)['coco_AP5095']) for m in order])
    need(np.isfinite(np.r_[coco,ap]).all() and np.all((np.r_[coco,ap]>=0)&(np.r_[coco,ap]<=100)),'supported AP')
    need(all(abs(np.mean(groups[m])-value)<1e-6 for m,value in zip(order,t)),'process means')
    y=np.arange(9)
    for j,(vals,label) in enumerate([(t,'Processing time (ms)'),(ap,'AP50:95 (%)')]):
        ax=area(f,37+71*j,87,62,56)
        ax.set_ylim(8.5,-.5)
        ax.set_yticks(y,display if not j else ['']*9)
        ax.tick_params(axis='y',length=0,pad=6)
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)
        ax.set_xlabel(label)
        ticks=MaxNLocator(nbins=6,steps=[1,2,2.5,5,10])
        low=(t-sd).min() if j==0 else min(ap.min(),coco.min())
        high=(t+sd).max() if j==0 else max(ap.max(),coco.max())
        pad=max((high-low)*.1,.1)
        start,end=max(0,low-pad),high+pad
        ax.set_xlim(start,end)
        ax.set_xticks([x for x in ticks.tick_values(start,end) if start<=x<=end])
        for i,(m,value) in enumerate(zip(order,vals)):
            color={normal:TEAL,M:ORANGE,Y:PURPLE}.get(m,BLUE)
            sym={normal:'s',M:'D',Y:'^'}.get(m,'o')
            if j:
                ax.plot([value,coco[i]],[i,i],color=GREY,lw=LW,zorder=2)
                ax.plot(coco[i],i,marker=sym,ls='none',mfc='white',mec=color,ms=5.6,mew=1.25,zorder=3)
            ax.errorbar(value,i,xerr=sd[i] if j==0 else None,fmt=sym,color=color,ms=5.3,mew=LW,elinewidth=1.25,capsize=2.8,zorder=4)
    return f


NAMES={'1':'Fig_1','2':'Fig_2','3':'Fig_3','4':'Fig_4','S1':'Fig_S1','S2':'Fig_S2'}
INPUTS={
'1':['protocol/models.csv','protocol/matrix.csv','data/belt/manifest.csv'],
'2':['tables/plotted_nodes.csv'],
'3':['tables/input_summary.csv','tables/equivalence.csv'],
'4':['tables/stream_summary.csv'],
'S1':['tables/stream_runs.csv','records/board/stream.csv.gz'],
'S2':['records/board/runs.csv','tables/process_summary.csv','tables/accuracy.csv','records/board/process.csv.gz']}
def audit_labels(f):
    from matplotlib.text import Text
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    txt=[]
    for a in f.findobj(Text):
        if not a.get_visible() or not a.get_text() or not a.get_text().strip():continue
        box=a.get_window_extent(renderer)
        if box.width<=0 or box.height<=0:continue
        txt.append((a,box))
    edge=[];overlap=[]
    for i,(a,x) in enumerate(txt):
        if x.x0<-.5 or x.y0<-.5 or x.x1>f.bbox.width+.5 or x.y1>f.bbox.height+.5:edge.append(a.get_text())
        for b,y in txt[:i]:
            w=min(x.x1,y.x1)-max(x.x0,y.x0)
            h=min(x.y1,y.y1)-max(x.y0,y.y0)
            if w>1.5 and h>1.5:overlap.append([a.get_text(),b.get_text()])
    checksum=hashlib.sha256('\n'.join(sorted(' '.join(a.get_text().split()) for a,r in txt)).encode('utf8')).hexdigest()
    return dict(labels=len(txt),visible_text_sha256=checksum,min_pt=min(t.get_fontsize() for t,r in txt),edge=edge,overlap=overlap)
def export(f,key,out,tables):
    from PIL import Image
    info=audit_labels(f)
    name=NAMES[key]
    print(name,'labels',info)
    for ext in ('svg','eps','pdf'):
        f.savefig(out/(name+'.'+ext),format=ext,dpi=DESIGN['print_dpi'],metadata={'Creator':'Matplotlib'})
    for dpi,suffix in [(DESIGN['print_dpi'],'.png'),(DESIGN['screen_dpi'],'_300.png')]:
        file=out/(name+suffix)
        f.savefig(file,dpi=dpi,metadata={'Software':'Matplotlib'})
        with Image.open(file) as im:
            im.convert('RGB').save(file,dpi=(dpi,dpi),optimize=True)
    plt.close(f)
    sources={q:digest((tables/q[7:]) if q.startswith('tables/') else ROOT/q) for q in INPUTS[key]}
    hashes={p.name:digest(p) for p in sorted(out.glob(name+'*.*')) if p.suffix in ('.pdf','.png','.eps','.svg')}
    return dict(figure=name,**info,width_mm=W,height_mm=f.height_mm,inputs=sources,sha256=hashes)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tables',type=Path,default=ROOT/'results')
    ap.add_argument('--out',type=Path,default=ROOT/'generated/figures')
    ap.add_argument('--only',nargs='+',choices=list(NAMES),default=list(NAMES))
    opts=ap.parse_args()
    out=opts.out;out.mkdir(parents=True,exist_ok=True)
    latest=max(row['end'] for row in read(ROOT/'records/board/runs.csv'))
    os.environ['SOURCE_DATE_EPOCH']=str(int(datetime.fromisoformat(latest).timestamp()))
    result=dict(font=FONT,matplotlib=mpl.__version__,numpy=np.__version__,style=DESIGN,script_sha256=digest(Path(__file__)),figures=[])
    with mpl.rc_context(STYLE):
        for key in opts.only:
            result['figures'].append(export(globals()['figure_'+key](opts.tables),key,out,opts.tables))
    (out/'render.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
if __name__=='__main__':main()
