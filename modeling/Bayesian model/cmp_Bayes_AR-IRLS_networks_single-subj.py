#%% Network-mean mnt-correct HRF of one subject: Bayesian HRF + AR model vs Cedalion AR-IRLS (reads saved fits)
# Inputs:
# - Bayes: run_Bayes_image-space_gaussian-kernel_mnt-correct.py fit on every sensitive parcel, all three runs
#   (BAYES_PARCEL / BAYES_RUN_KEYS=gradcpt1,gradcpt2,gradcpt3) -> <subject>/bayes/<subject>_<model>_<parcel>_idata.nc
#   1 stage (Gaussian kernels + per-run drift + GSR jointly), 0.02 Hz highpass, BIC AR order, Student-t innovations.
# - AR-IRLS: comparison/cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.py (all runs)
#   -> <subject>/<subject>_mnt-correct_gauss_cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.pkl
#   3 stages (OLS drift -> OLS GSR -> Cedalion AR-IRLS), 0.01 Hz highpass. Same 20 Gaussian kernels (-2 to 18 s).
# Both HRFs are in µM and baseline-corrected (mean over t < 0 subtracted per parcel), as in
# visualization/vis_hrf_cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.py. A network HRF is the mean over its parcels (network =
# parcel-name prefix). Parcels whose Bayes fit did not converge (max R-hat of h > rhat_max) are left out of both models.
# Bands: 95% estimation uncertainty of the network mean, treating the parcels' fits as independent
#   Bayes: 2.5-97.5 percentiles of the per-draw network mean (draw i of every parcel averaged)
#   AR-IRLS: ±1.96 SE from the kernel-weight covariances, var = sum_p Bc cov_p Bc' / n^2 (Bc: baseline-corrected basis)
# Neighbouring parcels share noise, so both bands are too narrow; use them to compare the two models, not as CIs.
# Bayes variants (BAYES_VARIANTS, comma-separated, default 'ridge'): 'ridge' = h ~ N(0, tau_h) with tau_h learned;
#   'noRidge' = h ~ N(0, 10) (BAYES_RIDGE=0). With several variants, a parcel is kept only if every variant converged.
# Outputs (derivatives/eeg/run_Bayes_image-space_gaussian-kernel_mnt-correct/<subject>/<out_name>/):
#   <subject>_networks_Bayes_vs_AR-IRLS.png   12 networks, all models with bands
#   <subject>_parcel_agreement.png            per-parcel shape correlation by network, peak amplitude scatter
#   <subject>_parcel_metrics.csv, <subject>_network_metrics.csv
import os
import sys
import glob
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import arviz as az
modeling_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
sys.path.insert(0, modeling_path)
from params_setting import project_path

#%% settings
subject = os.environ.get('BAYES_SUBJECT', 'sub-723')
variants = os.environ.get('BAYES_VARIANTS', 'ridge').split(',')
bayes_models = {
    'ridge': 'Bayes-HRF-AR_mnt-correct_gauss_1-stage_gradcpt1-gradcpt2-gradcpt3_Hp_noSmooth_hpDesign',
    'noRidge': 'Bayes-HRF-AR_mnt-correct_gauss_1-stage_gradcpt1-gradcpt2-gradcpt3_Hp_noSmooth_noRidge_hpDesign'}
labels = {'ridge': 'Bayes (ridge)', 'noRidge': 'Bayes (no ridge)'}
ev_model_name = 'mnt-correct_gauss_cmp_AR-IRLS_fixAR-IRLS_AR-iRRR'
network_order = ['VisCent', 'SomMotA', 'SomMotB', 'DorsAttnA', 'DorsAttnB', 'SalVentAttnA',
                 'SalVentAttnB', 'ContA', 'ContB', 'DefaultA', 'DefaultB', 'TempPar']
rhat_max = 1.2
peak_win = (0.0, 18.0)   # s, window for the peak amplitude and latency
colors = {'AR-IRLS': '#eb6834', 'ridge': '#2a78d6', 'noRidge': '#1f9e6e'}
out_name = 'cmp_Bayes_vs_AR-IRLS_networks_all-runs' + ('' if variants == ['ridge'] else '_' + '-'.join(variants))

der = os.path.join(project_path, 'derivatives', 'eeg')
out_dir = os.path.join(der, 'run_Bayes_image-space_gaussian-kernel_mnt-correct', subject, out_name)
os.makedirs(out_dir, exist_ok=True)


def network_of(parcels):
    return np.array([p.split('_')[0] for p in parcels])


#%% AR-IRLS: per-parcel HRF and covariance of the baseline-corrected HRF
with open(os.path.join(der, subject, f'{subject}_{ev_model_name}.pkl'), 'rb') as f:
    ev = pickle.load(f)
t = np.asarray(ev['hrf_t'], float)
pre = t < 0
basis = np.asarray(ev['hrf_basis'])                      # (lag, kernel)
Bc = basis - basis[pre].mean(0)                          # baseline-corrected basis
ar_parcels = list(ev['parcels'])
C = np.asarray(ev['ar_irls']['C']) * 1e6                 # (kernel, parcel), µM
cov = np.asarray(ev['ar_irls']['cov']) * 1e12            # (parcel, kernel, kernel), µM^2
hrf_saved = ev['ar_irls']['hrf'].sel(parcel=ar_parcels).transpose('parcel', 'time').values * 1e6
if not np.allclose(hrf_saved, (basis @ C).T, atol=1e-6 * np.abs(hrf_saved).max()):
    raise ValueError("AR-IRLS hrf != hrf_basis @ C; the kernel covariance cannot be used for the bands.")
ar_hrf = (Bc @ C).T                                      # (parcel, lag), baseline-corrected


#%% Bayes: per-parcel posterior draws and convergence, for each variant
def load_bayes(model):
    paths = sorted(glob.glob(os.path.join(der, subject, 'bayes', f'{subject}_{model}_*_idata.nc')))
    rows, draws_by = [], {}
    for p in paths:
        idata = az.from_netcdf(p)
        cd = idata.constant_data
        parcel = cd.attrs['parcel']
        if not np.allclose(cd['hrf_t'].values, t):
            raise ValueError(f"{parcel}: Bayes lag axis differs from AR-IRLS.")
        d = idata.posterior['hrf'].stack(s=('chain', 'draw')).values.T * float(cd['y_scale'])   # (draw, lag), µM
        draws_by[parcel] = d - d[:, pre].mean(1, keepdims=True)
        s = az.summary(idata, var_names=['h'], kind='diagnostics')
        rows.append({'parcel': parcel, 'network': parcel.split('_')[0], 'ar_order': int(cd['P']),
                     'ar_select': cd.attrs.get('ar_select', 'greedy'),   # fits before 2026-12-01: greedy
                     'max_rhat': float(s['r_hat'].max()), 'min_ess_bulk': float(s['ess_bulk'].min()),
                     'divergences': int(idata.sample_stats['diverging'].sum())})
    qc = pd.DataFrame(rows).set_index('parcel')
    qc['converged'] = qc['max_rhat'] <= rhat_max
    return qc, draws_by


qcs, draws = {}, {}
for v in variants:
    qcs[v], draws[v] = load_bayes(bayes_models[v])
    q = qcs[v]
    print(f"{labels[v]}: {len(q)} fits ({q['converged'].sum()} converged, R-hat <= {rhat_max}), "
          f"{len(set(ar_parcels) - set(q.index))} AR-IRLS parcels without a fit; AR order median "
          f"{q['ar_order'].median():.0f}, range {q['ar_order'].min()}-{q['ar_order'].max()}; "
          f"AR order rule: {q['ar_select'].value_counts().to_dict()}")
use = sorted(set(ar_parcels).intersection(*[set(qcs[v].index[qcs[v]['converged']]) for v in variants]))
print(f"{len(use)} parcels converged in every Bayes variant")

#%% per-parcel agreement with AR-IRLS
in_pk = (t >= peak_win[0]) & (t <= peak_win[1])
pm_rows = []
for parcel in sorted(set(ar_parcels).intersection(*[set(qcs[v].index) for v in variants])):
    a = ar_hrf[ar_parcels.index(parcel)]
    row = {'parcel': parcel, 'network': parcel.split('_')[0], 'used': parcel in use, 'peak_AR-IRLS_uM': a[in_pk].max()}
    for v in variants:
        b = draws[v][parcel].mean(0)
        row.update({f'ar_order_{v}': qcs[v].loc[parcel, 'ar_order'], f'max_rhat_{v}': qcs[v].loc[parcel, 'max_rhat'],
                    f'divergences_{v}': qcs[v].loc[parcel, 'divergences'], f'ar_select_{v}': qcs[v].loc[parcel, 'ar_select'],
                    f'shape_r_{v}': np.corrcoef(a, b)[0, 1], f'peak_{v}_uM': b[in_pk].max(),
                    f'rms_ratio_{v}/AR-IRLS': np.sqrt(np.mean(b ** 2) / np.mean(a ** 2))})
    pm_rows.append(row)
pm = pd.DataFrame(pm_rows).set_index('parcel')
pm.to_csv(os.path.join(out_dir, f'{subject}_parcel_metrics.csv'))

#%% network means (parcels converged in every variant, same parcels for all models)
net_rows, net_res = [], {}
for net in network_order:
    ps = [p for p in use if p.split('_')[0] == net]
    if not ps:
        continue
    idx = [ar_parcels.index(p) for p in ps]
    n = len(ps)
    ar_mean = ar_hrf[idx].mean(0)
    ar_se = np.sqrt(np.einsum('lk,km,lm->l', Bc, cov[idx].sum(0), Bc)) / n
    res = {'AR-IRLS': (ar_mean, ar_mean - 1.96 * ar_se, ar_mean + 1.96 * ar_se)}
    row = {'network': net, 'n_parcels': n, 'peak_AR-IRLS_uM': ar_mean[in_pk].max(),
           'latency_AR-IRLS_s': t[in_pk][ar_mean[in_pk].argmax()]}
    for v in variants:
        dm = np.mean([draws[v][p] for p in ps], 0)       # per-draw network mean
        m = dm.mean(0)
        lo, hi = np.percentile(dm, [2.5, 97.5], 0)
        res[v] = (m, lo, hi)
        row.update({f'shape_r_{v}': np.corrcoef(ar_mean, m)[0, 1], f'peak_{v}_uM': m[in_pk].max(),
                    f'latency_{v}_s': t[in_pk][m[in_pk].argmax()],
                    f'rms_ratio_{v}/AR-IRLS': np.sqrt(np.mean(m ** 2) / np.mean(ar_mean ** 2))})
    net_res[net] = dict(n=n, n_all=int((network_of(ar_parcels) == net).sum()), res=res)
    net_rows.append(row)
net_df = pd.DataFrame(net_rows).set_index('network')
net_df.to_csv(os.path.join(out_dir, f'{subject}_network_metrics.csv'))
print(net_df[[c for c in net_df.columns if c.startswith(('n_', 'shape', 'rms'))]].round(3).to_string())

#%% figure 1: 12 network HRFs, all models
fig, axes = plt.subplots(3, 4, figsize=(18, 11), sharex=True)
for ax, net in zip(axes.ravel(), network_order):
    if net not in net_res:
        ax.set_visible(False)
        continue
    r = net_res[net]
    for m in ['AR-IRLS'] + variants:
        mean, lo, hi = r['res'][m]
        ax.fill_between(t, lo, hi, color=colors[m], alpha=0.15, lw=0)
        ax.plot(t, mean, color=colors[m], lw=1.8, label=labels.get(m, m))
    rs = ', '.join(f"{net_df.loc[net, f'shape_r_{v}']:.2f}" for v in variants)
    ax.set_title(f"{net} ({r['n']}/{r['n_all']} parcels), r = {rs}", fontsize=10)
    ax.axhline(0, color='k', lw=0.6)
    ax.axvline(0, color='k', lw=0.6, ls=':')
    ax.set_xlim(t[0], t[-1])
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel('HbO (µM)')
for ax in axes[-1]:
    ax.set_xlabel('Delay from mnt-correct onset (s)')
next(ax for ax in axes.ravel() if ax.get_visible()).legend(fontsize=9, frameon=False)
fig.suptitle(f'{subject}, mnt-correct, all 3 runs: network-mean HRF, Bayes (BIC AR, 0.02 Hz, 1 stage) vs '
             f'AR-IRLS (0.01 Hz, 3 stages)\nbands: 95% estimation uncertainty, parcels treated as independent '
             f'(too narrow); r = shape correlation with AR-IRLS ({", ".join(labels[v] for v in variants)})')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, f'{subject}_networks_Bayes_vs_AR-IRLS.png'), dpi=150)
plt.close(fig)

#%% figure 2: per-parcel agreement
q = pm[pm['used'] & pm['network'].isin(network_order)]
nv = len(variants)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [1.6, 1]})
w = 0.7 / nv
for k, v in enumerate(variants):
    pos = np.arange(1, len(network_order) + 1) + (k - (nv - 1) / 2) * w
    data = [q.loc[q['network'] == net, f'shape_r_{v}'].values for net in network_order]
    bp = a1.boxplot(data, positions=pos, patch_artist=True, showfliers=False, widths=w * 0.85,
                    medianprops={'color': 'white', 'lw': 1.5})
    for b in bp['boxes']:
        b.set(facecolor=colors[v], edgecolor=colors[v])
    for i, d in zip(pos, data):
        a1.scatter(np.full(len(d), i) + np.random.default_rng(int(i * 100)).uniform(-w / 4, w / 4, len(d)), d,
                   s=6, color='#555555', alpha=0.5, zorder=3, lw=0)
    a1.plot([], [], 's', color=colors[v], label=labels[v])
a1.set_xticks(range(1, len(network_order) + 1))
a1.set_xticklabels(network_order, rotation=45, ha='right')
a1.axhline(0, color='#999999', lw=0.8)
a1.set(ylabel='Correlation of HRF shapes with AR-IRLS', title='Per-parcel shape agreement', ylim=(-1, 1.05))
if nv > 1:
    a1.legend(frameon=False, loc='lower left')
a1.spines[['top', 'right']].set_visible(False)
a1.grid(axis='y', alpha=0.3)
lim = np.nanmax(np.abs(q[['peak_AR-IRLS_uM'] + [f'peak_{v}_uM' for v in variants]].values)) * 1.05
for v in variants:
    a2.scatter(q['peak_AR-IRLS_uM'], q[f'peak_{v}_uM'], s=12, color=colors[v], alpha=0.6, lw=0,
               label=f"{labels[v]}, median RMS ratio {q[f'rms_ratio_{v}/AR-IRLS'].median():.2f}")
a2.plot([-lim, lim], [-lim, lim], color='#999999', lw=0.8, ls='--', label='y = x')
a2.set(xlim=(0, lim), ylim=(0, lim), xlabel='AR-IRLS peak (µM, 0-18 s)', ylabel='Bayes peak (µM, 0-18 s)',
       title='Peak amplitude per parcel')
a2.legend(frameon=False, fontsize=9)
a2.spines[['top', 'right']].set_visible(False)
a2.grid(alpha=0.3)
fig.suptitle(f'{subject}: per-parcel agreement with AR-IRLS, {len(q)} parcels in the 12 networks '
             f'(converged in every Bayes variant)')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, f'{subject}_parcel_agreement.png'), dpi=150)
plt.close(fig)
print(f"saved figures to {out_dir}")
