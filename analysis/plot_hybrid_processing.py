import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
rows=list(csv.DictReader((R/'examples/results/Hybrid_1_to_6.csv').open(encoding='utf-8-sig')))
for row in rows:
    for key in row:
        if key not in {'config_id','measurement_batch','input_type','endpoint'}: row[key]=float(row[key])
O=args.output_dir;O.mkdir(exist_ok=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':9,'legend.fontsize':8.5,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
def save(fig,name):
    for ext in ['svg','pdf','eps','png']:fig.savefig(O/(name+'.'+ext),dpi=220,facecolor='white')
    plt.close(fig)
fig,ax=plt.subplots(figsize=(6.85,3.6));fig.subplots_adjust(left=.22,right=.98,bottom=.17,top=.85)
y=np.arange(6);left=np.zeros(6)
values=[np.array([r['inputs_set_ms'] for r in rows]),np.array([r['rknn_run_ms'] for r in rows]),np.array([r['total_mean_ms']-r['inputs_set_ms']-r['rknn_run_ms'] for r in rows])]
for value,label,color in zip(values,['Input setting','RKNN run','Other stages'],['#E69F00','#0072B2','#B9BEC4']):
    ax.barh(y,value,left=left,height=.62,color=color,edgecolor='white',linewidth=.6,label=label);left+=value
for i,r in enumerate(rows):
    ax.errorbar(r['total_mean_ms'],i,xerr=r['total_round_sd_ms'],fmt='none',color='black',capsize=3,linewidth=.9)
    ax.text(r['total_mean_ms']+1.7,i,f"{r['total_mean_ms']:.2f}",va='center',fontsize=8.5)
ax.set_yticks(y,[f"Hybrid-{i+1} ({r['endpoint']})" for i,r in enumerate(rows)]);ax.invert_yaxis()
ax.set_xlim(0,100);ax.set_xlabel('Mean processing time (ms)');ax.grid(axis='x',color='.9',linewidth=.5);ax.set_axisbelow(True)
ax.legend(loc='lower center',bbox_to_anchor=(.48,1.02),ncol=3,frameon=False,columnspacing=1)
save(fig,'Hybrid_Processing_Breakdown')
fig,axs=plt.subplots(1,3,figsize=(6.85,2.6));fig.subplots_adjust(left=.11,right=.98,bottom=.23,top=.91,wspace=.60)
x=np.arange(1,7)
for ax,key,title,color,marker,limits in zip(axs,['AP50','AP50_95','total_mean_ms'],['AP50','AP50:95','Processing time (ms)'],['#0072B2','#D55E00','#333333'],['o','s','D'],[(.60,.80),(.32,.45),(75,90)]):
    vals=[r[key] for r in rows]
    if key=='total_mean_ms':ax.errorbar(x,vals,yerr=[r['total_round_sd_ms'] for r in rows],fmt=marker,color=color,capsize=3,markersize=4,linestyle='none')
    else:ax.plot(x,vals,marker,linestyle='none',color=color,markersize=4)
    ax.set_xticks(x,[f'H{i}' for i in x]);ax.set_xlim(.6,6.4);ax.set_ylim(*limits);ax.set_ylabel(title);ax.set_xlabel('Prefix boundary');ax.grid(axis='y',color='.9',linewidth=.5);ax.set_axisbelow(True)
save(fig,'Hybrid_Boundary_Observations')
print('FIGURES_CREATED')
