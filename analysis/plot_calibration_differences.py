"""Plot paired AP differences from an explicitly supplied, provenance-labelled CSV."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    with a.input.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 4: raise ValueError('Expected four architecture/dataset pairs')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none',
                         'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(8.2,3.5),layout='constrained')
    y = np.arange(len(rows)); width = .32
    for shift,key,label,color in [(-width/2,'AP50_difference','AP50','#0072B2'),
                                   (width/2,'AP50_95_difference','AP50:95','#D55E00')]:
        values = [float(r[key]) for r in rows]
        bars = axes[0].barh(y+shift,values,height=width,label=label,color=color)
        axes[0].bar_label(bars,labels=[f'{v:.5f}' for v in values],padding=3,fontsize=8)
    axes[0].set_yticks(y,[r['pair'] for r in rows]); axes[0].invert_yaxis()
    axes[0].set_xlabel('MMSE minus Normal (absolute AP)')
    axes[0].set_xlim(0,max(float(r['AP50_difference']) for r in rows)*1.32)
    axes[0].legend(loc='lower right',frameon=False)
    values = [float(r['mean_runtime_difference_ms']) for r in rows]
    bars = axes[1].barh(y,values,color='#555555',height=.55)
    axes[1].bar_label(bars,labels=[f'{v:+.3f}' for v in values],padding=3,fontsize=8)
    axes[1].set_yticks(y,[]);axes[1].invert_yaxis()
    axes[1].set_xlabel('MMSE minus Normal (ms)\nHistorical pure rknn_run timing; not remeasured')
    axes[1].set_xlim(0,max(values)*1.28)
    for ax in axes: ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    for ext in ['png','svg','pdf']:
        fig.savefig(a.output_dir/('Fig5_Calibration_Differences_corrected.'+ext),dpi=300,facecolor='white')
    plt.close(fig)


if __name__ == '__main__': main()
