#%% Does Cedalion AR-IRLS change the AR order and coefficients across its iterations, and across runs?
# One subject, one parcel (HbO), each gradCPT run fit separately, plus the three runs concatenated (as in the saved
# AR-IRLS fit of comparison/cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.py).
# Preprocessing per run is the same as cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.py: 0.01 Hz highpass (Y and the event
# regressors, on the full run) -> truncate to [first event onset, last onset + 15 s] -> OLS Legendre drift -> OLS GSR.
# Design: the 20 mnt-correct Gaussian kernels only (drift and GSR were already removed), no intercept.
# AR-IRLS is cedalion.math.ar_irls.ar_irls_GLM written out so every iteration can be recorded:
#   iteration 0: RLM (Tukey biweight) on the raw data -> residuals
#   iteration k = 1..: bic_arfit(residuals of iteration k-1, pmax=30) -> whiten y and X -> RLM -> new residuals
# Cedalion stops after iteration 4, so the AR filter of iteration 4 is the one its betas use ("final").
# Here the loop runs n_iter (default 10) iterations to show whether the AR estimate settles after iteration 4.
# Outputs (derivatives/eeg/check_AR_structure/<parcel>/AR-IRLS_iterations_<subject>/):
#   AR-IRLS_iterations.csv         one row per fit x iteration: AR order, coefficients, changes from the previous iteration
#   AR_by_iteration.png            per fit: AR coefficients by iteration, AR order, coefficient and HRF change vs iteration
#   AR_by_run_first_final.png      per-run AR coefficients, AR spectra and HRFs at iteration 1 and the final iteration
#   AR_similarity_first_final.png  run x run distances of the AR structure at iteration 1 and the final iteration
import os
import sys
import gzip
import pickle
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import scipy.signal
import statsmodels.api as sm
from scipy.signal import butter, sosfiltfilt
modeling_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
git_path = os.path.join(modeling_path, os.pardir)
sys.path.insert(0, modeling_path)
sys.path.append(os.path.join(git_path, 'preproc_pipe'))
import model
from params_setting import *
import cedalion.io
import cedalion.models.glm as glm
from cedalion.math.ar_model import bic_arfit

#%% settings
subject = os.environ.get('AR_SUBJECT', 'sub-723')
select_parcel = os.environ.get('AR_PARCEL', 'DorsAttnB_PostC_2_RH')
select_chromo = 'HbO'
run_keys = ['gradcpt1', 'gradcpt2', 'gradcpt3']
l_cutoff = 0.01            # highpass (Hz), as in cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.py
len_delay = 15             # trial window ends len_delay s after the last onset
pmax = 30                  # max AR order (ar_order of the saved AR-IRLS fit)
n_iter = int(os.environ.get('AR_N_ITER', 10))
cedalion_iter = 4          # Cedalion's ar_irls_GLM stops here
irls_norm = sm.robust.norms.TukeyBiweight(c=4.685)
cfg_GLM['do_GSR'] = True
cfg_HRF_basis = {'t_pre': 2*units.s, 't_post': 18*units.s, 't_delta': 1*units.s, 't_std': 1*units.s}
fit_colors = {'gradcpt1': '#2a78d6', 'gradcpt2': '#eb6834', 'gradcpt3': '#1baf7a', 'all runs': '#555555'}
to_uM = 1e6

out_dir = os.path.join(project_path, 'derivatives', 'eeg', 'check_AR_structure', select_parcel,
                       f'AR-IRLS_iterations_{subject}')
os.makedirs(out_dir, exist_ok=True)
gauss_kernels = glm.GaussianKernels(cfg_HRF_basis['t_pre'], cfg_HRF_basis['t_post'],
                                    cfg_HRF_basis['t_delta'], cfg_HRF_basis['t_std'])

#%% sensitive parcels (same mask as cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.py; GSR is the mean over them)
Adot = cedalion.io.load_Adot('/projectnb/nphfnirs/s/datasets/gradCPT_NN24/derivatives/cedalion/fw/probe/Adot_v26.nc')
Adot_brain = Adot.sel(vertex=Adot.is_brain.values)
Adot_brain = Adot_brain.sel(vertex=~Adot_brain.parcel.isin([
    'Background+FreeSurfer_Defined_Medial_Wall_LH', 'Background+FreeSurfer_Defined_Medial_Wall_RH']))
sensitivity_mask = (np.log10(Adot_brain[:, :, 1].sum('channel')) > -2).drop_vars('wavelength')
sensitive_parcels = np.unique(Adot_brain.sel(vertex=sensitivity_mask.values).parcel.values)

#%% load and match runs
stim_path, ts_path = get_image_space_paths(subject)
with gzip.open(stim_path, 'rb') as f:
    all_stims = pickle.load(f)['stims']
with open(ts_path, 'rb') as f:
    all_runs = pickle.load(f)['parcel_ts']
all_runs = [run.sel(parcel=run.parcel.isin(sensitive_parcels) & (run.parcel != 'scalp'), chromo=[select_chromo])
            for run in all_runs]
for run in all_runs:
    run.time.attrs['units'] = units.s
fs = 1 / np.diff(all_runs[0].time.values).mean()
run_idx = model.match_run_keys_to_image_runs(subject, run_keys, all_stims, project_path)

# parcels finite in every run (the GSR is computed over these, as in the saved fit)
parcels = all_runs[0].parcel.values
for k in run_keys:
    r = all_runs[run_idx[k]].sel(parcel=parcels).pint.dequantify()
    parcels = parcels[np.isfinite(r.values).all(axis=tuple(i for i, d in enumerate(r.dims) if d != 'parcel'))]
if select_parcel not in parcels:
    raise ValueError(f"{select_parcel} is not among the {len(parcels)} usable parcels of {subject}.")


def preprocess_run(run_key):
    """Same steps as preprocess_run in cmp_AR-IRLS_fixAR-IRLS_AR-iRRR.py. Returns y (µM) and X (time x 20)."""
    i = run_idx[run_key]
    run = all_runs[i].sel(parcel=parcels)
    nirs_ev = pd.read_csv(os.path.join(project_path, subject, 'nirs',
                                       f"{subject}_task-gradCPT_run-{run_key[-1]:0>2}_events.tsv"), sep='\t')
    onsets = nirs_ev['onset'].values
    u = run.pint.units
    sos = butter(4, l_cutoff, btype='highpass', fs=fs, output='sos')
    run = xr.apply_ufunc(sosfiltfilt, sos, run.pint.dequantify(), input_core_dims=[[], ['time']],
                         output_core_dims=[['time']], exclude_dims={'time'}).transpose(*run.dims).pint.quantify(u)
    run = run.assign_coords(time=all_runs[i].time)
    run.time.attrs['units'] = units.s

    stim = all_stims[i]
    stim = stim[(stim['trial_type'] == 'mnt') & (stim['response_code'] == 0)].copy()
    stim['trial_type'] = 'mnt-correct'
    X = glm.design_matrix.hrf_regressors(run, stim, gauss_kernels).common.fillna(0)
    X = model.highpass_regressors(X, l_cutoff, fs)

    t = run.time.values
    keep = np.where((t >= onsets[0]) & (t <= onsets[-1] + len_delay))[0]
    run, X = run.isel(time=keep), X.isel(time=keep)
    t_rel = t[keep] - t[keep][0]
    run = run.assign_coords(time=t_rel)
    run.time.attrs['units'] = units.s
    X = X.assign_coords(time=t_rel)

    drift_dm = model.get_drift_legendre_regressors([run], cfg_GLM)[0]
    drift = glm.predict(run, glm.fit(run, drift_dm, noise_model='ols').sm.params, drift_dm)
    run = (run - drift.pint.dequantify().pint.quantify('molar')).transpose(*run.dims)
    gsr_dm = model.get_global_mean_regressor([run])[0]
    gsr = glm.predict(run, glm.fit(run, gsr_dm, noise_model='ols').sm.params, gsr_dm)
    run = (run - gsr.pint.dequantify().pint.quantify('molar')).transpose(*run.dims)

    y = run.sel(parcel=select_parcel, chromo=select_chromo).pint.to('molar').pint.dequantify().values * to_uM
    Xv = X.sel(chromo=select_chromo).transpose('time', 'regressor').values
    print(f"{run_key} (image run {i}): {len(y)} samples ({len(y) / fs:.0f} s), {len(stim)} mnt-correct trials")
    return y, Xv


#%% AR-IRLS, recording every iteration
def ar_irls_trace(y, X, n_iter):
    """Cedalion ar_irls_GLM with the loop extended to n_iter and every AR fit and beta kept.
    Returns a list of dicts (iteration 1..n_iter): order, phi (no intercept), betas, pmax_reached."""
    yorg, xorg = pd.Series(y), pd.DataFrame(X)
    params = sm.RLM(yorg, xorg, M=irls_norm).fit().params
    resid = pd.Series(yorg - xorg @ params)
    trace = [dict(iteration=0, order=np.nan, phi=np.array([]), beta=np.asarray(params), pmax_reached=False)]
    for it in range(1, n_iter + 1):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            arcoef = bic_arfit(resid, pmax=pmax)
        wf = np.hstack([1, -np.asarray(arcoef.params)[1:]])
        p = len(wf) - 1
        yf = pd.Series(scipy.signal.lfilter(wf, 1, yorg))
        xf = pd.DataFrame(scipy.signal.lfilter(wf, 1, xorg.values, axis=0))
        params = sm.RLM(yf[p:], xf.iloc[p:], M=irls_norm).fit().params
        resid = pd.Series(yorg - xorg @ params.values)
        trace.append(dict(iteration=it, order=p, phi=np.asarray(arcoef.params)[1:], beta=np.asarray(params),
                          pmax_reached=any('pmax was reached' in str(x.message) for x in w)))
    return trace


def pad(phi, n=pmax):
    out = np.zeros(n)
    out[:len(phi)] = phi
    return out


def ar_spectrum(phi, nfreq=512):
    """AR power spectrum (dB, unit innovation variance) on [0, fs/2]."""
    f, h = scipy.signal.freqz([1.0], np.hstack([1, -phi]) if len(phi) else [1.0], worN=nfreq, fs=fs)
    return f, 10 * np.log10(np.abs(h) ** 2)


data = {k: preprocess_run(k) for k in run_keys}
data['all runs'] = (np.concatenate([data[k][0] for k in run_keys]), np.vstack([data[k][1] for k in run_keys]))
basis = gauss_kernels(all_runs[0]).transpose('time', 'component')
hrf_t = basis.time.values
B = basis.values
pre = hrf_t < 0

traces = {k: ar_irls_trace(*data[k], n_iter) for k in data}

#%% table
rows = []
for k, tr in traces.items():
    for i, d in enumerate(tr):
        hrf = B @ d['beta']
        hrf = hrf - hrf[pre].mean()
        row = dict(fit=k, iteration=d['iteration'], order=d['order'], pmax_reached=d['pmax_reached'],
                   hrf_peak_uM=hrf.max(), hrf_min_uM=hrf.min())
        if i >= 1:
            row['phi_sum'] = d['phi'].sum()
        if i >= 2:
            prev = tr[i - 1]
            row['dphi_L2'] = np.linalg.norm(pad(d['phi']) - pad(prev['phi']))
            hp = B @ prev['beta']
            hp = hp - hp[pre].mean()
            row['dhrf_rel'] = np.linalg.norm(hrf - hp) / np.linalg.norm(hp)
        row.update({f'phi{j + 1}': v for j, v in enumerate(pad(d['phi']))} if i >= 1 else {})
        rows.append(row)
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(out_dir, 'AR-IRLS_iterations.csv'), index=False)
print(tab[['fit', 'iteration', 'order', 'pmax_reached', 'phi_sum', 'dphi_L2', 'dhrf_rel', 'hrf_peak_uM']]
      .round(4).to_string(index=False))

#%% figure 1: changes over iterations
fits = list(traces)
cmap = plt.get_cmap('viridis')
fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
for ax, k in zip(axes[0], fits):
    for d in traces[k][1:]:
        it = d['iteration']
        ax.plot(np.arange(1, len(d['phi']) + 1), d['phi'], '-o', ms=2.5, lw=1.4 if it in (1, cedalion_iter) else 0.8,
                color=cmap((it - 1) / max(n_iter - 1, 1)), label=f"iter {it} (P = {d['order']})")
    ax.axhline(0, color='k', lw=0.6)
    ax.set(title=f'{k}: AR coefficients by iteration', xlabel='lag', ylabel='φ')
    ax.legend(fontsize=7, frameon=False, ncol=2)
a_ord, a_dphi, a_dhrf, a_hrf = axes[1]
for k in fits:
    tk = tab[(tab['fit'] == k) & (tab['iteration'] >= 1)]
    a_ord.plot(tk['iteration'], tk['order'], '-o', color=fit_colors[k], label=k)
    a_dphi.semilogy(tk['iteration'], tk['dphi_L2'].clip(lower=1e-12), '-o', color=fit_colors[k], label=k)
    a_dhrf.semilogy(tk['iteration'], tk['dhrf_rel'].clip(lower=1e-12), '-o', color=fit_colors[k], label=k)
for k in run_keys:
    for d, ls in ((traces[k][1], ':'), (traces[k][cedalion_iter], '-')):
        h = B @ d['beta']
        a_hrf.plot(hrf_t, h - h[pre].mean(), ls, color=fit_colors[k])
a_hrf.plot([], [], 'k:', label='iteration 1')
a_hrf.plot([], [], 'k-', label=f'iteration {cedalion_iter} (Cedalion)')
for a in (a_ord, a_dphi, a_dhrf):
    a.axvline(cedalion_iter, color='#999999', ls='--', lw=0.8)
    a.set_xlabel('iteration')
a_ord.set(title='AR order (BIC)', ylabel='P')
a_dphi.set(title='change of AR coefficients from previous iteration', ylabel='‖φ_k − φ_{k−1}‖ (zero-padded)')
a_dhrf.set(title='relative change of HRF from previous iteration', ylabel='‖Δhrf‖ / ‖hrf‖')
a_hrf.set(title='HRF per run (iteration 1 vs Cedalion final)', xlabel='lag (s)', ylabel='HbO (µM)')
a_ord.legend(frameon=False, fontsize=8)
a_hrf.legend(frameon=False, fontsize=8)
for a in axes.ravel():
    a.grid(alpha=0.3)
    a.spines[['top', 'right']].set_visible(False)
fig.suptitle(f'{subject} {select_parcel} HbO: Cedalion AR-IRLS iterations (iteration 1 = AR of the unwhitened RLM '
             f'residuals; Cedalion stops at {cedalion_iter}, dashed line)')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'AR_by_iteration.png'), dpi=150)
plt.close(fig)

#%% figure 2: across runs, iteration 1 vs final
stages = {'iteration 1': 1, f'iteration {cedalion_iter} (final)': cedalion_iter}
fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharey='row')
for j, (lab, it) in enumerate(stages.items()):
    for k in run_keys:
        d = traces[k][it]
        axes[0, j].plot(np.arange(1, len(d['phi']) + 1), d['phi'], '-o', ms=3, color=fit_colors[k],
                        label=f"{k} (P = {d['order']})")
        f, s = ar_spectrum(d['phi'])
        axes[1, j].plot(f, s, color=fit_colors[k], label=k)
        h = B @ d['beta']
        axes[2, j].plot(hrf_t, h - h[pre].mean(), color=fit_colors[k], label=k)
    axes[0, j].axhline(0, color='k', lw=0.6)
    axes[0, j].set(title=f'{lab}: AR coefficients', xlabel='lag', ylabel='φ')
    axes[1, j].set(title=f'{lab}: AR spectrum 1/|A(f)|² (unit innovation variance)', xlabel='frequency (Hz)',
                   ylabel='dB', xscale='log', xlim=(fs / 2 / 512, fs / 2))
    axes[2, j].set(title=f'{lab}: HRF', xlabel='lag (s)', ylabel='HbO (µM)')
    axes[0, j].legend(frameon=False, fontsize=8)
for a in axes.ravel():
    a.grid(alpha=0.3)
    a.spines[['top', 'right']].set_visible(False)
fig.suptitle(f'{subject} {select_parcel} HbO: AR structure of each run, AR-IRLS iteration 1 vs final')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'AR_by_run_first_final.png'), dpi=150)
plt.close(fig)

#%% figure 3: run x run similarity, iteration 1 vs final
def lsd(phi_a, phi_b):
    """Log-spectral distance (dB RMS over frequency) between two AR spectra."""
    return np.sqrt(np.mean((ar_spectrum(phi_a)[1] - ar_spectrum(phi_b)[1]) ** 2))


nr = len(run_keys)
mats = {}
for lab, it in stages.items():
    phis = [traces[k][it]['phi'] for k in run_keys]
    D = np.zeros((nr, nr))
    S = np.zeros((nr, nr))
    for a in range(nr):
        for b in range(nr):
            D[a, b] = np.linalg.norm(pad(phis[a]) - pad(phis[b]))
            S[a, b] = lsd(phis[a], phis[b])
    mats[lab] = (D, S)
    print(f"{lab}: orders {[traces[k][it]['order'] for k in run_keys]}, mean off-diagonal coefficient distance "
          f"{D[~np.eye(nr, dtype=bool)].mean():.3f}, log-spectral distance {S[~np.eye(nr, dtype=bool)].mean():.2f} dB")
vmax_D = max(m[0].max() for m in mats.values())
vmax_S = max(m[1].max() for m in mats.values())
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for j, lab in enumerate(stages):
    for i, (M, vmax, name, unit) in enumerate([(mats[lab][0], vmax_D, 'AR coefficient distance', '‖φ_a − φ_b‖'),
                                                (mats[lab][1], vmax_S, 'AR log-spectral distance', 'dB')]):
        ax = axes[i, j]
        im = ax.imshow(M, cmap='Blues', vmin=0, vmax=vmax)
        for a in range(nr):
            for b in range(nr):
                ax.text(b, a, f'{M[a, b]:.2f}', ha='center', va='center',
                        color='white' if M[a, b] > 0.6 * vmax else 'black', fontsize=10)
        orders = [traces[k][stages[lab]]['order'] for k in run_keys]
        ax.set_xticks(range(nr), [f'{k}\nP={o}' for k, o in zip(run_keys, orders)], fontsize=8)
        ax.set_yticks(range(nr), run_keys, fontsize=8)
        ax.set_title(f'{lab}\n{name}', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, label=unit)
fig.suptitle(f'{subject} {select_parcel} HbO: similarity of the AR structure across runs\n'
             f'(0 = identical; coefficients zero-padded to {pmax} lags)')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'AR_similarity_first_final.png'), dpi=150)
plt.close(fig)
print(f"saved to {out_dir}")
