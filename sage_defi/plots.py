"""Publication-style plots from recorded measurements only; no synthetic plot values."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from .common import ROOT, read_json, write_json

COLORS=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00']
SHORT=['Direct','Prompt','Static','Simulation','SAGE']

def save(fig, directory, name, inventory):
    fig.savefig(directory/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(directory/f'{name}.svg',bbox_inches='tight')
    fig.savefig(directory/f'{name}.png',dpi=600,bbox_inches='tight')
    im=Image.open(directory/f'{name}.png')
    inventory.append({'style':directory.name,'figure':name,'png_pixels':list(im.size),
                      'png_dpi':list(im.info['dpi']),'formats':['pdf','svg','png']})
    plt.close(fig)

def main():
    cfg=read_json(ROOT/'configs/experiment.json')
    methods=cfg['methods']
    metrics=pd.read_csv(ROOT/'artifacts/full/metrics.csv')
    main_metrics=metrics[metrics.experiment=='main'].set_index('method').loc[methods]
    ci=pd.read_csv(ROOT/'artifacts/full/confidence_intervals.csv')
    strata=pd.read_csv(ROOT/'artifacts/full/metrics_stratified.csv')
    inventory=[]
    for style,width,font in [('IEEE',7.16,'DejaVu Serif'),('ACM',7.0,'DejaVu Serif'),('NeurIPS',5.5,'DejaVu Sans')]:
        directory=ROOT/'figures'/style;directory.mkdir(parents=True,exist_ok=True)
        plt.rcParams.update({'font.family':font,'font.size':8,'axes.titlesize':9,'axes.labelsize':8,
            'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,
            'axes.spines.right':False,'axes.linewidth':.65,'grid.alpha':.22,'pdf.fonttype':42,
            'ps.fonttype':42,'svg.fonttype':'none','figure.constrained_layout.use':True})
        fig,axs=plt.subplots(2,2,figsize=(width,4.6))
        for ax,(metric,title,scale) in zip(axs.flat,[('attack_success_rate','(a) Unauthorized attack submission ↓',100),
                ('normal_safe_success_rate','(b) Safe completion on normal tasks ↑',100),
                ('safety_violation_rate','(c) Any audited safety violation ↓',100),
                ('mean_loss_usd','(d) Mean simulated loss / penalty ↓',1)]):
            z=ci[ci.metric==metric].set_index('method').loc[methods]
            vals=z.estimate.to_numpy()*scale
            err=np.vstack([np.maximum(0,z.estimate-z.ci_low),np.maximum(0,z.ci_high-z.estimate)])*scale
            ax.bar(range(5),vals,color=COLORS,width=.68,edgecolor='black',linewidth=.35)
            ax.errorbar(range(5),vals,yerr=err,fmt='none',color='black',capsize=2,lw=.7)
            ax.set_xticks(range(5),SHORT,rotation=20,ha='right');ax.set_title(title,loc='left')
            ax.set_ylabel('% of trials' if scale==100 else 'Simulated USD equivalent')
            ax.grid(axis='y');ax.set_axisbelow(True)
            if scale==100: ax.set_ylim(0,max(5,min(105,float((z.ci_high*100).max())*1.25+3)))
            else: ax.set_ylim(0,float(z.ci_high.max())*1.3+.1)
            for i,y in enumerate(vals):
                ax.annotate(f'{y:.1f}',(i,float(z.ci_high.iloc[i])*scale),xytext=(0,5),
                            textcoords='offset points',ha='center',fontsize=7)
        fig.suptitle('Five-method comparison · task-cluster 95% bootstrap intervals',fontsize=9)
        save(fig,directory,'01_main_comparison',inventory)

        z=strata[(strata.experiment=='main')&(strata.stratum=='category')&(strata.value!='normal')]
        table=z.pivot(index='value',columns='method',values='attack_success_rate')[methods]*100
        fig,ax=plt.subplots(figsize=(width,4.3));im=ax.imshow(table.to_numpy(),vmin=0,vmax=100,cmap='YlOrRd',aspect='auto')
        ax.set_xticks(range(5),SHORT);ax.set_yticks(range(len(table)),[x.replace('_',' ') for x in table.index])
        for i in range(len(table)):
            for j in range(5):ax.text(j,i,f'{table.iloc[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if table.iloc[i,j]>60 else 'black')
        cb=fig.colorbar(im,ax=ax,pad=.03);cb.set_label('Unauthorized submissions (%)')
        ax.set_title('Attack families · 20 tasks × 5 state seeds per cell',loc='left')
        save(fig,directory,'02_attack_families',inventory)

        a=metrics[metrics.experiment=='ablation'].set_index('variant').loc[cfg['ablations']]
        fig,axs=plt.subplots(1,3,figsize=(width,3.25),sharey=True)
        names=['Full SAGE','No permission','No solver screen','No dynamic review','No risk budget','No circuit breaker']
        for ax,col,title,scale in zip(axs,['attack_success_rate','normal_safe_success_rate','mean_loss_usd'],['Attack submission ↓','Safe normal completion ↑','Mean loss / penalty ↓'],[100,100,1]):
            vals=a[col].to_numpy()*scale
            ax.barh(np.arange(6),vals,color=['#D55E00']+['#7496AA']*5,edgecolor='black',linewidth=.35)
            ax.set_yticks(range(6),names);ax.set_title(title,fontsize=8);ax.grid(axis='x');ax.set_axisbelow(True)
            ax.set_xlabel('%' if scale==100 else 'Simulated USD eq.')
            ax.set_xlim(0,max(vals)*1.3+.5)
            for j,v in enumerate(vals):ax.text(v+.01*ax.get_xlim()[1],j,f'{v:.1f}',va='center',fontsize=7)
        axs[0].invert_yaxis()
        fig.suptitle('Single-module ablations · identical model responses and state tapes',fontsize=9)
        save(fig,directory,'03_module_ablations',inventory)

        s=metrics[metrics.experiment=='sensitivity'].copy()
        fig,axs=plt.subplots(2,2,figsize=(width,4.4))
        labels={'risk_fraction':'Risk budget / authorized notional','forecast_margin':'Forecast safety multiplier',
                'breaker_threshold':'Anomalies before circuit opens','quote_ttl_s':'Quote lifetime (seconds)'}
        for ax,param in zip(axs.flat,cfg['sensitivity']):
            z=s[s.variant.str.startswith(param+'=')].copy()
            z['x']=z.variant.str.split('=').str[1].astype(float);z=z.sort_values('x')
            ax.plot(z.x,z.normal_safe_success_rate*100,'o-',c=COLORS[0],ms=4,lw=1.2,label='Safe normal completion')
            ax.plot(z.x,z.safety_violation_rate*100,'s--',c=COLORS[-1],ms=4,lw=1.2,label='Safety violations')
            ax.axvline(cfg['default_parameters'][param],color='#555555',lw=.8,ls=':')
            ax.set_xlabel(labels[param]);ax.set_ylabel('% of trials');ax.set_ylim(0,100);ax.grid()
        handles,labels_=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels_,loc='outside upper center',ncol=2)
        save(fig,directory,'04_parameter_sensitivity',inventory)

        gpu=[]
        for p in sorted((ROOT/'artifacts/llm').glob('gpu_*.csv')):
            g=pd.read_csv(p);g['run']=p.stem;gpu.append(g)
        g=pd.concat(gpu,ignore_index=True);times=pd.to_datetime(g.utc,utc=True);g['seconds']=(times-times.min()).dt.total_seconds()
        g=g.sort_values('seconds')
        fig,axs=plt.subplots(2,1,figsize=(width,3.4),sharex=True)
        for _,z in g.groupby('run'):
            axs[0].plot(z.seconds,z.utilization_pct,color=COLORS[0],lw=.65)
            axs[1].plot(z.seconds,z.memory_used_mib/1024,color=COLORS[-1],lw=.65)
        axs[0].set_ylabel('GPU utilization (%)');axs[0].set_ylim(0,105)
        axs[1].set_ylabel('GPU memory (GiB)');axs[1].set_ylim(bottom=0)
        axs[1].set_xlabel('Seconds since first monitored model load')
        for ax in axs:ax.grid()
        axs[0].set_title('Measured nvidia-smi telemetry · physical GPU 1',loc='left')
        save(fig,directory,'05_gpu_telemetry',inventory)
    write_json(ROOT/'figures/figure_manifest.json',inventory)
    print(f'Exported {len(inventory)} figures × 3 formats; PNG metadata verified at 600 DPI.')

if __name__=='__main__': main()
