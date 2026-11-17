"""Recreate report figures from measured CSVs; Matplotlib, NumPy only."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]/'realtime'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=R/'results');p.add_argument('--records',type=Path,default=R/'records');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
A=a.results;B=a.records;O=a.output;O.mkdir(parents=True,exist_ok=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})
def rows(p):return list(csv.DictReader(p.open()))
def save(fig,name):
 for ext in ['svg','pdf','png']:fig.savefig(O/(name+'.'+ext),dpi=200)
 plt.close(fig)
inp=rows(A/'input_summary.csv');ss=rows(A/'stream_summary.csv')
modes=['u8_nhwc','f32_nhwc','f16_nhwc','f16_pass_scalar','f16_pass_lut','f16_bind_lut']
names=['UINT8 / runtime conversion','FP32 / runtime conversion','FP16 / runtime conversion','Normalized FP16 / scalar','Normalized FP16 / LUT','Bound normalized FP16 / LUT']
xs=[next(x for x in inp if x['model']=='MobileOne-Hybrid-6' and x['mode']==m) for m in modes]
fig,ax=plt.subplots(figsize=(9,4.5));y=np.arange(6);left=np.zeros(6)
series=[('prepare_ms_mean','Host format preparation','#E69F00',''),('input_api_ms_mean','Input API or cache sync','#0072B2','//'),('rest','Other processing','#B5B5B5','')]
for k,lab,col,hatch in series:
 vals=np.array([float(x[k]) if k!='rest' else float(x['total_ms_mean'])-float(x['prepare_ms_mean'])-float(x['input_api_ms_mean']) for x in xs]);ax.barh(y,vals,left=left,label=lab,color=col,hatch=hatch,edgecolor='white',height=.65);left+=vals
ax.errorbar(left,y,xerr=[float(x['total_ms_sd']) for x in xs],fmt='none',ecolor='black',capsize=3);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel('Mean processing time (ms)');ax.set_xlim(left=0);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.legend(loc='upper center',bbox_to_anchor=(.45,1.15),ncol=3,fontsize=9);fig.tight_layout();save(fig,'Input_Path_Costs')
fig,ax=plt.subplots(figsize=(7.3,4));h=np.arange(1,7)
for mode,label,col,marker in [('u8_nhwc','UINT8 runtime conversion','#D55E00','s'),('f16_bind_lut','Bound normalized FP16 + LUT','#0072B2','o')]:
 xs=[next(x for x in inp if x['model']==f'MobileOne-Hybrid-{i}' and x['mode']==mode) for i in h];ax.errorbar(h,[float(x['total_ms_mean']) for x in xs],yerr=[float(x['total_ms_sd']) for x in xs],color=col,marker=marker,capsize=3,label=label)
ax.set_xticks(h,[f'Hybrid-{i}' for i in h]);ax.set_ylabel('Mean processing time (ms)');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout();save(fig,'All_Hybrid_Input_Comparison')
paths=[('MobileOne-Hybrid-6','u8_nhwc','Hybrid-6 default','#D55E00','s','-'),('MobileOne-Hybrid-6','f16_bind_lut','Hybrid-6 bound FP16','#0072B2','o','--'),('MobileOne-MMSE','u8_nhwc','MobileOne-MMSE','#009E73','^',':'),('YOLO11n-MMSE','u8_nhwc','YOLO11n-MMSE','#CC79A7','D','-.')]
fig,axes=plt.subplots(2,2,figsize=(9,6.7),sharex=True)
for i,policy in enumerate(['fifo','latest']):
 for model,mode,label,col,marker,ls in paths:
  xs=[next(x for x in ss if x['model']==model and x['mode']==mode and x['policy']==policy and float(x['duration_s'])==12 and int(x['arrival_rate'])==r) for r in [10,20,30]]
  for j,metric in enumerate(['response_p95_ms','drop_percent']):axes[i,j].errorbar([10,20,30],[float(x[metric+'_mean']) for x in xs],yerr=[float(x[metric+'_sd']) for x in xs],color=col,marker=marker,linestyle=ls,capsize=3,label=label)
 axes[i,0].set_yscale('log');axes[i,0].set_ylabel(f'{policy.upper()}: P95 response (ms, log scale)');axes[i,1].set_ylabel(f'{policy.upper()}: dropped arrivals (%)');axes[i,1].set_ylim(-2,70)
 for ax in axes[i]:ax.set_xticks([10,20,30]);ax.grid(alpha=.15)
for ax in axes[1]:ax.set_xlabel('Periodic arrival rate (images/s)')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.03));fig.tight_layout(rect=[0,0,1,.93]);save(fig,'Arrival_Rate_and_Queue_Policy')
fig,axes=plt.subplots(1,2,figsize=(9,3.7),sharey=True)
for ax,(name,label,col) in zip(axes,[('H6_bound','Hybrid-6 bound FP16','#0072B2'),('MobileOne_MMSE','MobileOne-MMSE','#009E73')]):
 data=rows(B/'long_streams'/f'r2_{name}_30_latest_60s'/'frames.csv');done=[x for x in data if x['status']=='1'];x=np.array([float(r['arrival_ms'])/1000 for r in done]);y=np.array([float(r['end_ms'])-float(r['arrival_ms']) for r in done]);ax.plot(x,y,linewidth=.5,color=col,label=label);ax.set_xlabel('Actual arrival time (s)');ax.set_title(label,fontsize=10);ax.set_xlim(0,60);ax.set_ylim(bottom=0);ax.grid(alpha=.15)
axes[0].set_ylabel('Response time of processed images (ms)');fig.tight_layout();save(fig,'Sixty_Second_Response_Trace')
print('Four figures exported as SVG, PDF and PNG')
