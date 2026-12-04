"""Descriptive paired analysis, seed-block bootstrap, publication-ready data/figures."""
from collections import defaultdict
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from real_benchmark import scan_figure
from scenes import layout

def report(out,primary,ab,sensitivity,conic,loss,episodes,steps):
    from final_benchmark import csv_write,PRIMARY,VARIANTS
    figs=out/'figures';figs.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(figs/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    def group(rows,fields):
        d=defaultdict(list)
        for r in rows:d[tuple(r[k] for k in fields)].append(r)
        return sorted(d.items())
    def stats(rows,fields):
        results=[]
        for key,rr in group(rows,fields):
            gaps=[r['gap']*100 for r in rr if r['gap']!=''];times=[r['elapsed_s']*1000 for r in rr];nodes=[r['nodes'] for r in rr if r.get('nodes','')!=''];outrow=dict(zip(fields,key));outrow.update(runs=len(rr),actual_blocks_mean=float(np.mean([r['n'] for r in rr])),mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),mean_gap_pct=float(np.mean(gaps)) if gaps else '',median_gap_pct=float(np.median(gaps)) if gaps else '',certified=sum(r['certified'] for r in rr),certified_pct=100*sum(r['certified'] for r in rr)/len(rr) if gaps else '',mean_excess_pct=100*float(np.mean([r['excess'] for r in rr])),median_nodes=float(np.median(nodes)) if nodes else '',frontier_limits=sum(r['status']=='frontier_limit' for r in rr),overruns=sum(r['overrun_s']!='' and r['overrun_s']>.05 for r in rr))
            for name in ('pruned_inherited','pruned_affine','pruned_union','pruned_directional_family'):
                vals=[r[name] for r in rr if r.get(name,'')!=''];outrow[name+'_sum']=sum(vals) if vals else ''
            results.append(outrow)
        return results
    detailed=stats(primary,['source','dataset','nominal_blocks','k','method']);summary=stats(primary,['source','nominal_blocks','method']);ab_summary=stats(ab,['source','nominal_blocks','method']);sens_summary=stats(sensitivity,['study','source','nominal_blocks','method']);csv_write(out/'table_primary_detail.csv',detailed);csv_write(out/'table_primary_by_size.csv',summary);csv_write(out/'table_primary_by_dataset.csv',stats(primary,['source','dataset','method']));csv_write(out/'table_ablation.csv',ab_summary);csv_write(out/'table_sensitivity.csv',sens_summary)
    if conic:csv_write(out/'table_conic.csv',stats(conic,['source','dataset','nominal_blocks','method']))
    paired=[];bootstrap=[];rng=np.random.default_rng(27183)
    for stage,rr,reference in [('primary',primary,'DIR-BB'),('ablation',ab,'Full (instrumented)'),('conic',conic,'DIR-BB')]:
        for (src,ds,nb,k),rs in group(rr,['source','dataset','nominal_blocks','k']):
            ix={(r['case'],r['method']):r for r in rs};methods=sorted(set(r['method'] for r in rs)-{reference})
            for method in methods:
                ps=[(r,ix[r['case'],method]) for r in rs if r['method']==reference];both=[(a,b) for a,b in ps if a['certified'] and b['certified']];od=np.array([(b['objective']-a['objective'])/b['objective'] for a,b in ps]);gd=np.array([b['gap']-a['gap'] for a,b in ps if a['gap']!='' and b['gap']!='']);spd=np.array([b['elapsed_s']/max(a['elapsed_s'],1e-12) for a,b in both]);paired.append(dict(study=stage,source=src,dataset=ds,nominal_blocks=nb,k=k,reference=reference,comparator=method,pairs=len(ps),objective_wins=int((od>1e-7).sum()),objective_losses=int((od< -1e-7).sum()),objective_ties=int((abs(od)<=1e-7).sum()),mean_objective_improvement_pct=100*float(od.mean()),gap_wins=int((gd>1e-7).sum()) if len(gd) else '',gap_losses=int((gd< -1e-7).sum()) if len(gd) else '',mean_gap_improvement_pp=100*float(gd.mean()) if len(gd) else '',both_certified=len(both),median_speedup_both_certified=float(np.median(spd)) if len(spd) else '',runtime_wins=sum(a['elapsed_s']<b['elapsed_s'] for a,b in ps),reference_certified=sum(a['certified'] for a,b in ps),comparator_certified=sum(b['certified'] for a,b in ps)))
                if src=='synthetic_independent' and len(ps)>=2:
                    # One independent geometry seed per case at fixed n,k. No scan-level pseudo-replication.
                    for metric,values in [('objective_improvement_pct',od*100),('gap_improvement_pp',gd*100)]:
                        if len(values)<2:continue
                        lo,hi=np.quantile(values[rng.integers(len(values),size=(5000,len(values)))].mean(1),[.025,.975]);bootstrap.append(dict(study=stage,nominal_blocks=nb,k=k,reference=reference,comparator=method,metric=metric,independent_seeds=len(values),mean=float(values.mean()),ci95_low=float(lo),ci95_high=float(hi)))
    csv_write(out/'table_paired.csv',paired);csv_write(out/'table_synthetic_bootstrap.csv',bootstrap)
    for src in sorted(set(r['source'] for r in summary)):
        fig,axes=plt.subplots(1,3,figsize=(13,3.8))
        for ax,metric,label in zip(axes,['median_ms','mean_gap_pct','certified_pct'],['Median runtime (ms)','Mean certificate gap (%)','Certified (%)']):
            for method in PRIMARY:
                vals=sorted([r for r in summary if r['source']==src and r['method']==method and r[metric]!=''],key=lambda r:r['nominal_blocks'])
                if vals:ax.plot([r['nominal_blocks'] for r in vals],[r[metric] for r in vals],marker='o',label=method)
            if metric=='median_ms':ax.set_yscale('log')
            ax.set(xlabel='Nominal blocks',ylabel=label);ax.grid(alpha=.2)
        axes[0].legend(fontsize=7);save(fig,src+'_scaling')
    for src in sorted(set(r['source'] for r in ab_summary)):
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,metric,label in zip(axes,['mean_gap_pct','median_nodes'],['Mean gap (%)','Median visited nodes']):
            for m in VARIANTS:
                rr=sorted([r for r in ab_summary if r['source']==src and r['method']==m and r[metric]!=''],key=lambda r:r['nominal_blocks'])
                if rr:ax.plot([r['nominal_blocks'] for r in rr],[r[metric] for r in rr],marker='o',label=m)
            ax.set(xlabel='Nominal blocks',ylabel=label);ax.grid(alpha=.2)
        axes[0].legend(fontsize=7);save(fig,src+'_ablation')
    if sensitivity:
        for src in sorted(set(r['source'] for r in sensitivity)):
            rr=[r for r in sensitivity if r['source']==src and r['study'].startswith('frontier_')];fig,ax=plt.subplots(figsize=(5.8,4))
            for nb in sorted(set(r['nominal_blocks'] for r in rr)):
                vals=[r for r in rr if r['nominal_blocks']==nb];caps=sorted(set(r['frontier_cap'] for r in vals));ax.plot(caps,[100*np.mean([r['gap'] for r in vals if r['frontier_cap']==c]) for c in caps],marker='o',label=f'{nb} bins')
            ax.set(xlabel='Frontier node cap',ylabel='Mean gap (%)');ax.legend();save(fig,src+'_frontier_sensitivity')
    if sensitivity:
        for src in sorted(set(r['source'] for r in sensitivity)):
            rr=[r for r in sensitivity if r['source']==src and r['study'].startswith('time_')];fig,axes=plt.subplots(1,2,figsize=(10,4))
            for ax,metric,label in zip(axes,['gap','certified'],['Mean gap (%)','Certified (%)']):
                for method in ('DIR-BB','MILP-OA','MILP-OA-LP'):
                    vals=[r for r in rr if r['method']==method];budgets=sorted(set(r['budget_s'] for r in vals));ax.plot(budgets,[100*np.mean([r[metric] for r in vals if r['budget_s']==b]) for b in budgets],marker='o',label=method)
                ax.set(xlabel='Nominal time budget (s)',ylabel=label);ax.grid(alpha=.2)
            axes[0].legend(fontsize=8);save(fig,src+'_time_sensitivity')
    for ds in sorted(set(r['dataset'] for r in primary if r['source']=='real')):
        r=next(r for r in primary if r['source']=='real' and r['dataset']==ds and r['method']=='DIR-BB')
        with np.load(out/r['scan'],allow_pickle=False) as d:p=d['points'];valid=d['valid']
        with np.load(out/r['matrix'],allow_pickle=False) as d:blocks=d['blocks'];g=d['g']
        scan_figure(figs,ds,p,valid,blocks,np.array(json.loads(r['subset'])),g,r['nominal_blocks'],r['k'])
    ls=[]
    for (src,ds,m,f),rr in group(loss,['source','dataset','method','failure_group']):ls.append(dict(source=src,dataset=ds,method=m,failure_group=f,cases=len(rr),median_variance=float(np.median([r['directional_variance'] for r in rr])),mean_variance=float(np.mean([r['directional_variance'] for r in rr])),mean_retained_blocks=float(np.mean([r['retained_blocks'] for r in rr]))))
    csv_write(out/'table_failure_scenarios.csv',ls)
    if loss:
        fig,ax=plt.subplots(figsize=(7,4));rr=[r for r in loss if r['source']=='real'];methods=['DIR-BB','Robust Greedy','Nominal Greedy'];labels=['No loss','Sector 0','Sector 1','Sector 2','Sector 3'];x=np.arange(5)
        if rr:
            for m in methods:
                values=[np.median([r['directional_variance'] for r in rr if r['method']==m and r['failure_group']==f]) for f in [-1,0,1,2,3]];ax.plot(x,values,marker='o',label=m)
            ax.set_xticks(x,labels);ax.set_ylabel('Median directional variance');ax.legend();save(fig,'real_sector_loss')
        else:plt.close(fig)
    if episodes:
        fig,axes=plt.subplots(1,2,figsize=(11,4));conditions=sorted(set(r['condition'] for r in episodes));methods=sorted(set(r['method'] for r in episodes));width=.8/len(methods);x=np.arange(len(conditions))
        for ax,metric,label in zip(axes,['ate_rmse','mean_total_ms'],['ATE RMSE (m)','Mean step time (ms)']):
            for i,m in enumerate(methods):ax.bar(x+(i-(len(methods)-1)/2)*width,[np.mean([r[metric] for r in episodes if r['condition']==c and r['method']==m]) for c in conditions],width,label=m)
            ax.set_xticks(x,conditions,rotation=20);ax.set_ylabel(label)
        axes[0].legend(fontsize=7);save(fig,'webots_localization')
        scene=episodes[0]['scene'];seed=episodes[0]['seed'];cond='sector_loss';rr=[r for r in steps if r['scene']==scene and r['seed']==seed and r['condition']==cond]
        if rr:
            fig,ax=plt.subplots(figsize=(6,5))
            for seg in layout(scene):ax.plot(seg[::2],seg[1::2],c='.7')
            first=[r for r in rr if r['method']==methods[0]];ax.plot([r['truth_x'] for r in first],[r['truth_y'] for r in first],'k--',label='Reference')
            for m in methods:
                vals=[r for r in rr if r['method']==m];ax.plot([r['x'] for r in vals],[r['y'] for r in vals],label=m)
            ax.set(aspect='equal',xlabel='x (m)',ylabel='y (m)');ax.legend(fontsize=7);save(fig,'webots_trajectory_example')
