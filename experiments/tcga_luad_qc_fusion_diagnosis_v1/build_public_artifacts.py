#!/usr/bin/env python3
"""Create aggregate-only tables and figures from the completed diagnosis run."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PRIV = ROOT / 'tables' / 'private'
TABLES = ROOT / 'tables'
PUB = ROOT / 'tables' / 'public'
FIG = ROOT / 'figures'
PUB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
TIERS = ['baseline', 'loose', 'moderate', 'strict']
PRIMARY = ['E1_concat_CVS', 'E2_equal_graph_CSV', 'E3_adaptive_graph_CSV']
METHODS = PRIMARY + ['E4_C_only','E4_S_only','E4_V_only','E5_equal_graph_CS','E5_equal_graph_CV','E5_equal_graph_SV']
COLORS = {'E1_concat_CVS':'#344f68','E2_equal_graph_CSV':'#6a9a83','E3_adaptive_graph_CSV':'#c17b42',
          'E4_C_only':'#528b9a','E4_S_only':'#9277a6','E4_V_only':'#b85e5e',
          'E5_equal_graph_CS':'#4d8c70','E5_equal_graph_CV':'#bf9a45','E5_equal_graph_SV':'#72839a'}
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})

def read(name):
    private_path = PRIV / name
    return pd.read_csv(private_path if private_path.exists() else TABLES / name)

def savefig(fig, stem):
    fig.tight_layout()
    fig.savefig(FIG / f'{stem}.png', dpi=300, bbox_inches='tight')
    fig.savefig(FIG / f'{stem}.pdf', bbox_inches='tight')
    svg_path = FIG / f'{stem}.svg'
    fig.savefig(svg_path, bbox_inches='tight')
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    plt.close(fig)

def main():
    ret=read('qc_retention_patient_loss.csv')
    full=read('full_cluster_metrics_all_seeds.csv')
    cvstab=read('cv_seed_stability.csv')
    fullpairs=read('full_seed_pairwise_stability.csv')
    cv=read('cv_patient_out_metrics.csv')
    gd=read('graph_diagnostics.csv')
    overlap=read('knn_neighbor_overlap.csv')
    sim=read('graph_similarity.csv')
    weights=read('adaptive_weight_trace.csv')
    cvweights=read('cv_adaptive_weight_trace.csv')
    support=read('modality_support_for_niches.csv')
    niche_support=read('niche_view_graph_support.csv')
    common=read('qc_common_row_ARI_NMI.csv')
    edgeweights=read('graph_weight_distribution.csv')
    distances=read('knn_distance_distribution.csv')

    # Aggregate-only outputs: no patient identifiers or neighborhood labels.
    full_seed=full.loc[full.seed.ne(-1)]
    full_sum=full.loc[full.seed.eq(-1), ['tier','method','n_clusters','medoid_seed','cross_seed_ARI_median','cross_seed_NMI_median']]
    cluster_counts=full_seed.groupby(['tier','method']).agg(cluster_count_median=('n_clusters','median'),
        cluster_count_min=('n_clusters','min'),cluster_count_max=('n_clusters','max'),
        min_cluster_size_median=('min_cluster_size','median'),clusters_lt25_median=('clusters_lt25','median')).reset_index()
    cvsum=cvstab.groupby(['tier','method']).agg(cv_validation_ARI_median=('validation_ARI_median_across_seeds','median'),
        cv_validation_ARI_p10=('validation_ARI_median_across_seeds',lambda x:x.quantile(.1)),
        cv_validation_ARI_p90=('validation_ARI_median_across_seeds',lambda x:x.quantile(.9)),
        cv_validation_ARI_fold_min=('validation_ARI_median_across_seeds','min'),
        cv_validation_ARI_fold_max=('validation_ARI_median_across_seeds','max'),
        cv_validation_NMI_median=('validation_NMI_median_across_seeds','median')).reset_index()
    pairq=fullpairs.groupby(['tier','method']).ARI.agg(full_seed_ARI_p25=lambda x:x.quantile(.25),
        full_seed_ARI_p75=lambda x:x.quantile(.75)).reset_index()
    cva=cv.groupby(['tier','method']).agg(cv_assignment_vote_mean=('mean_validation_vote_confidence','mean'),
        cv_assignment_vote_median=('median_validation_vote_confidence','median'),
        cv_train_cluster_recovery_fraction=('fraction_train_clusters_seen_in_validation','mean')).reset_index()
    allsum=(full_sum.merge(cluster_counts,on=['tier','method'],how='left')
        .merge(cvsum,on=['tier','method'],how='left').merge(pairq,on=['tier','method'],how='left')
        .merge(cva,on=['tier','method'],how='left'))
    allsum.to_csv(PUB/'all_method_summary.csv',index=False)
    allsum[allsum.method.isin(PRIMARY)].to_csv(PUB/'primary_method_summary.csv',index=False)
    ret.to_csv(PUB/'qc_retention_summary.csv',index=False)
    common.to_csv(PUB/'qc_common_row_agreement.csv',index=False)
    qc_features=read('qc_feature_retained_removed.csv')
    qc_features.to_csv(PUB/'qc_feature_retained_removed.csv',index=False)

    graph=gd.loc[gd.view.isin(['C','S','V','V_cross_patient'])].copy()
    graph.to_csv(PUB/'graph_diagnostics.csv',index=False)
    overlap.to_csv(PUB/'knn_neighbor_overlap.csv',index=False)
    sim.to_csv(PUB/'graph_similarity.csv',index=False)
    support.to_csv(PUB/'modality_support.csv',index=False)
    niche_support.to_csv(PUB/'niche_view_graph_support.csv',index=False)
    edgeweights.to_csv(PUB/'graph_weight_distribution.csv',index=False)
    distances.to_csv(PUB/'knn_distance_distribution.csv',index=False)

    wf=weights.sort_values('iteration').groupby('tier',as_index=False).tail(1)
    wf[['tier','iteration','weight_C','weight_S','weight_V','converged','weighted_squared_distance_objective']].to_csv(PUB/'adaptive_weights_full_cohort.csv',index=False)
    wcv=cvweights.sort_values('iteration').groupby(['tier','fold'],as_index=False).tail(1)
    wcv.groupby('tier').agg(weight_C_median=('weight_C','median'),weight_C_p10=('weight_C',lambda x:x.quantile(.1)),weight_C_p90=('weight_C',lambda x:x.quantile(.9)),
        weight_S_median=('weight_S','median'),weight_S_p10=('weight_S',lambda x:x.quantile(.1)),weight_S_p90=('weight_S',lambda x:x.quantile(.9)),
        weight_V_median=('weight_V','median'),weight_V_p10=('weight_V',lambda x:x.quantile(.1)),weight_V_p90=('weight_V',lambda x:x.quantile(.9))).reset_index().to_csv(PUB/'adaptive_weights_patient_cv.csv',index=False)

    # 1. Retention and patient loss.
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.2))
    colors=['#9aa8b5','#476f91','#6c9f85','#c17b42']
    ax[0].bar(ret.tier.to_numpy(),ret.n_kept.to_numpy(),color=colors)
    for x,y in enumerate(ret.n_kept.to_numpy()): ax[0].text(x,y+220,f'{y:,}',ha='center',fontsize=8)
    ax[0].set_ylim(0,9200); ax[0].set_ylabel('Neighborhoods retained'); ax[0].set_title('QC retention')
    x=np.arange(len(ret)); ax[1].bar(x-.18,100*ret.patient_loss_fraction_median.to_numpy(),.36,label='Median patient loss',color='#6c9f85')
    ax[1].bar(x+.18,100*ret.patient_loss_fraction_p90.to_numpy(),.36,label='Patient loss P90',color='#c17b42')
    ax[1].set_xticks(x,ret.tier.to_numpy()); ax[1].set_ylabel('Removed per patient (%)'); ax[1].set_title('Patient-level loss'); ax[1].legend(frameon=False)
    savefig(fig,'01_qc_retention')

    # 2. Seed stability and patient-held-out reference-label reproducibility.
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.5))
    xloc=np.arange(len(TIERS))
    for method in PRIMARY:
        d=allsum[allsum.method.eq(method)].set_index('tier').reindex(TIERS)
        med=d.cross_seed_ARI_median.to_numpy(float)
        lo=med-d.full_seed_ARI_p25.to_numpy(float); hi=d.full_seed_ARI_p75.to_numpy(float)-med
        ax[0].errorbar(xloc,med,yerr=np.vstack([lo,hi]),marker='o',lw=2,capsize=2,label=method.split('_')[0],color=COLORS[method])
        ax[1].errorbar(xloc,d.cv_validation_ARI_median.to_numpy(float),
            yerr=np.vstack([d.cv_validation_ARI_median.to_numpy(float)-d.cv_validation_ARI_fold_min.to_numpy(float),
                            d.cv_validation_ARI_fold_max.to_numpy(float)-d.cv_validation_ARI_median.to_numpy(float)]),
            marker='o',lw=2,capsize=2,label=method.split('_')[0],color=COLORS[method])
    ax[0].set_title('Full cohort: seed-pair stability (IQR)'); ax[0].set_ylabel('Median pairwise ARI across 45 seed pairs'); ax[0].set_ylim(.55,.85)
    ax[1].set_title('Patient-held-out: fold range'); ax[1].set_ylabel('Median validation ARI across 10 seed pairs'); ax[1].set_ylim(.55,.85)
    for a in ax: a.set_xlabel('QC tier'); a.set_xticks(xloc,TIERS); a.legend(frameon=False)
    savefig(fig,'02_primary_stability')

    # 3. Graph disagreement and patient-specific edges.
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.5))
    for (va,vb),g in overlap.groupby(['view_a','view_b']):
        g=g.set_index('tier').reindex(TIERS)
        ax[0].plot(TIERS,g.mean_per_neighborhood_jaccard.to_numpy(float),
                   marker='o',label=f'{va}–{vb}')
    ax[0].set_title('KNN neighbor overlap'); ax[0].set_ylabel('Mean per-neighborhood Jaccard'); ax[0].set_ylim(0,.11); ax[0].legend(frameon=False)
    g=graph[graph.diag_type.eq('view_graph') | graph.view.eq('V_cross_patient')]
    specs=[('C','C','#276f9e','o'),('S','S','#dd7f20','s'),('V','V','#2c9b49','^'),
           ('V_cross_patient','V, cross-patient','#7c5aa6','D')]
    for v,label,color,marker in specs:
        d=g[g.view.eq(v)].set_index('tier').reindex(TIERS)
        ax[1].plot(TIERS,100*d.same_patient_edge_fraction.to_numpy(float),marker=marker,label=label,color=color)
    ax[1].set_title('Patient identity in graph edges'); ax[1].set_ylabel('Same-patient undirected edges (%)'); ax[1].set_ylim(-1,45); ax[1].legend(frameon=False)
    savefig(fig,'03_graph_structure')

    # 4. Final full-cohort weights and their patient-fold range.
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.4))
    wf=wf.set_index('tier').reindex(TIERS)
    wcvsum=pd.read_csv(PUB/'adaptive_weights_patient_cv.csv').set_index('tier').reindex(TIERS)
    xloc=np.arange(len(TIERS))
    for v,c,m,dx in [('C','#476f91','o',-.055),('S','#6c9f85','s',0),('V','#c17b42','^',.055)]:
        ax[0].plot(xloc+dx,wf[f'weight_{v}'].to_numpy(float),marker=m,lw=1.5,label=v,color=c)
        median=wcvsum[f'weight_{v}_median'].to_numpy(float)
        low=median-wcvsum[f'weight_{v}_p10'].to_numpy(float); high=wcvsum[f'weight_{v}_p90'].to_numpy(float)-median
        ax[1].errorbar(xloc+dx,median,yerr=np.vstack([low,high]),marker=m,lw=1.5,capsize=2,label=v,color=c)
    for a in ax: a.set_ylim(.2,.45); a.set_xticks(xloc,TIERS); a.set_xlabel('QC tier'); a.legend(frameon=False)
    ax[0].set_ylabel('Weight'); ax[0].set_title('Full-cohort adaptive weights')
    ax[1].set_ylabel('Median weight; bars show fold P10–P90'); ax[1].set_title('Train-only patient-fold weights')
    savefig(fig,'04_adaptive_weights')

    # 5. Modality ablation: stability, not outcome prediction.
    fig,ax=plt.subplots(1,2,figsize=(7.2,4.6))
    base=allsum[allsum.tier.eq('baseline')].set_index('method').reindex(METHODS)
    x=np.arange(len(METHODS))
    errlo=base.cross_seed_ARI_median.to_numpy(float)-base.full_seed_ARI_p25.to_numpy(float)
    errhi=base.full_seed_ARI_p75.to_numpy(float)-base.cross_seed_ARI_median.to_numpy(float)
    ax[0].bar(x,base.cross_seed_ARI_median.to_numpy(float),yerr=np.vstack([errlo,errhi]),capsize=2,color=[COLORS[m] for m in METHODS])
    short=['E1','E2','E3','C','S','V','C+S','C+V','S+V']
    ax[0].set_xticks(x,short,fontsize=7)
    ax[0].set_ylim(.45,.85); ax[0].set_ylabel('Median seed-pair ARI (IQR)'); ax[0].set_title('Full-cohort stability')
    cvb=base.cv_validation_ARI_median.to_numpy(float)
    ax[1].bar(x,cvb,yerr=np.vstack([cvb-base.cv_validation_ARI_fold_min.to_numpy(float),base.cv_validation_ARI_fold_max.to_numpy(float)-cvb]),capsize=2,color=[COLORS[m] for m in METHODS])
    ax[1].set_xticks(x,short,fontsize=7)
    ax[1].set_ylim(.45,.90); ax[1].set_ylabel('Median validation ARI (5-fold range)'); ax[1].set_title('Patient-held-out label agreement')
    savefig(fig,'05_modality_ablation')

    # 6. View-graph affinity within each primary partition.
    sb=support[support.tier.eq('baseline')].copy()
    piv=sb.pivot(index='view_graph',columns='method_partition',values='same_niche_edge_fraction').reindex(index=['C','S','V'],columns=PRIMARY)
    piv.to_csv(PUB/'modality_niche_edge_agreement.csv')
    fig,ax=plt.subplots(figsize=(6.4,3.8)); im=ax.imshow(piv.values,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set_xticks(range(3),['E1 concatenate','E2 equal graph','E3 adaptive graph']); ax.set_yticks(range(3),['C graph','S graph','V graph'])
    ax.set_title('Fraction of each modality graph inside the same Niche')
    for i in range(3):
        for j in range(3): ax.text(j,i,f'{piv.iloc[i,j]:.2f}',ha='center',va='center',color='black',fontsize=9)
    fig.colorbar(im,ax=ax,label='Same-Niche edge fraction',shrink=.8); savefig(fig,'06_modality_support')

    # 7. Spatial cutoff robustness.
    sp=read('spatial_cutoff_sensitivity_summary.csv')
    d=sp[(sp.stratum.eq('all'))&(sp.feature.isin(['edge_count','pair_entropy']))].copy()
    d.to_csv(PUB/'spatial_cutoff_sensitivity.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.3))
    for a,feat,title in [(ax[0],'edge_count','Adjacency edge count'),(ax[1],'pair_entropy','Cell-pair entropy')]:
        g=d[d.feature.eq(feat)].sort_values('cutoff_um'); a.plot(g.cutoff_um.to_numpy(float),g.spearman_vs_30um.to_numpy(float),marker='o',lw=2,color='#476f91')
        a.set_xticks([25,30,35]); a.set_ylim(.95,1.01); a.set_xlabel('Spatial cutoff (µm)'); a.set_ylabel('Spearman correlation to 30 µm'); a.set_title(title)
    savefig(fig,'07_spatial_cutoff_sensitivity')

    # 8. Distance and edge-weight scales after the stated graph calibration.
    names=['C','S','V','E1_concat','E2_equal','E3_adaptive']
    d=edgeweights[edgeweights.tier.eq('baseline')].set_index('graph').reindex(names)
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.5))
    xx=np.arange(len(names))
    med=d.weight_q50.to_numpy(float); lo=d.weight_q10.to_numpy(float); hi=d.weight_q90.to_numpy(float)
    q=d[['weight_q10','weight_q50','weight_q90']].to_numpy(float)
    if not np.all(np.isfinite(q)) or np.any(q <= 0):
        raise ValueError('Normalized graph edge-weight quantiles must be finite and positive for log plotting')
    ax[0].errorbar(xx,med,yerr=np.vstack([med-lo,hi-med]),fmt='o',capsize=3,color='#476f91')
    ax[0].set_yscale('log'); ax[0].set_yticks([1e-4,1e-3,1e-2]); ax[0].set_xticks(xx,['C','S','V','E1','E2','E3'],fontsize=7); ax[0].set_ylabel('Normalized edge weight (log scale)')
    ax[0].set_title('Edge weights: median and P10–P90')
    dd=distances[distances.tier.eq('baseline')].set_index('view').reindex(['C','S','V'])
    xx=np.arange(3)
    med=dd.distance_q50.to_numpy(float); lo=dd.distance_q10.to_numpy(float); hi=dd.distance_q90.to_numpy(float)
    ax[1].errorbar(xx,med,yerr=np.vstack([med-lo,hi-med]),fmt='o',capsize=3,color='#c17b42')
    ax[1].set_xticks(xx,['C','S','V']); ax[1].set_ylabel('Cosine distance'); ax[1].set_title('KNN distances: median and P10–P90')
    savefig(fig,'08_graph_distance_and_weights')

    # 9. Per-Niche graph coherence by modality, without biological naming.
    ns=niche_support[niche_support.tier.eq('baseline')]
    fig,ax=plt.subplots(1,3,figsize=(7.2,3.8),sharey=True)
    for a,method in zip(ax,PRIMARY):
        arrays=[]
        for v in ['C','S','V']:
            values=ns[(ns.method.eq(method))&(ns.view_graph.eq(v))].within_niche_edge_weight_purity.to_numpy(float)
            arrays.append(values[np.isfinite(values)])
        a.boxplot(arrays,showfliers=False,widths=.55)
        for i,values in enumerate(arrays,1):
            if len(values): a.scatter(np.full(len(values),i),values,s=11,alpha=.55,color=['#476f91','#6c9f85','#c17b42'][i-1],zorder=3)
        a.set_xticks([1,2,3],['C','S','V']); a.set_title(method.split('_')[0])
        a.set_xlabel('View')
    ax[0].set_ylabel('Within-Niche share of incident graph weight')
    fig.suptitle('Graph support varies across individual Niches; no names assigned')
    savefig(fig,'09_per_niche_graph_support')

    # Public niche profiles are group aggregates only.
    profile=PRIV/'primary_niche_profiles.csv'
    if not profile.exists(): profile=TABLES/'primary_niche_profiles.csv'
    if profile.exists():
        p=pd.read_csv(profile)
        p.to_csv(PUB/'primary_niche_profiles.csv',index=False)
    prev15=read('previous_E3_Niche15_review.csv')
    prev15.to_csv(PUB/'previous_E3_Niche15_review.csv',index=False)
    print(f'Wrote aggregate tables to {PUB} and figures to {FIG}')

if __name__=='__main__': main()
