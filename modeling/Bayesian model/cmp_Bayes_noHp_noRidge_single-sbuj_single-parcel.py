#%% Bayes HRF + AR(P), flat prior on h (noRidge): no highpass vs highpass, one subject, one parcel
# Compares two preprocessing variants of the model in run_Bayes_image-space_gaussian-kernel_mnt-correct.py:
#   'noHp': no highpass on y and none on the event regressors (drift is left to the per-run Legendre columns)
#   'Hp'  : y and the event regressors both highpassed at l_cutoff (4th-order Butterworth, zero-phase, on the
#           full run before truncation; = the Hp + hpDesign fits of the Bayes script)
# on two datasets:
#   'sim' : simulated mnt-correct HRFs added to the real data (data simulation/simulate_mnt-correct_HRF.py),
#           compared with the ground truth (trial-mean injected HRF, unfiltered)
#   'real': sub-723 DorsAttnB_PostC_2_RH HbO, mnt-correct
#
# Model (same as the Bayes script with is_ridge = False, is_smooth_penalty = False):
#   y_s = X h + N b + e,  e ~ AR(P) with Student-t innovations,  h ~ N(0, h_flat_sd),  b ~ N(0, 1)
#   X: 20 Gaussian kernels (-2..18 s); N: per-run Legendre drift 0..DRIFT_ORDER and per-run GSR (unit SD per run)
#
# AR order P: the order Cedalion's AR-IRLS (cedalion.math.ar_irls.ar_irls_GLM) uses in its last iteration,
# computed on the same y_s and full design [X, N] as the Bayes fit. ar_irls_GLM does
#   RLM (Tukey biweight) -> 4 x [bic_arfit(residuals, pmax) -> whiten y and X -> RLM -> new residuals]
# and its betas use the AR filter of iteration 4, so P = order of iteration 4. Its loop is written out here
# because ar_irls_GLM returns only the RLM results, not the AR order. With several runs, the residuals are the
# concatenated series, as in Cedalion. P is fixed before sampling; the AR coefficients are learned by NUTS.
#
# Outputs (derivatives/eeg/run_Bayes_image-space_gaussian-kernel_mnt-correct/cmp_noHp_vs_Hp_noRidge/
#          <subject>_<parcel>_<runs>/):
#   <dataset>_<variant>_idata.nc   posterior of each fit (reused unless BAYES_CMP_OVERWRITE=1)
#   ar_irls_orders.csv             AR order of every AR-IRLS iteration, per dataset x variant
#   sim_cmp_truth.png / .csv       simulation: HRFs vs ground truth, error, peak amplitude/latency, metrics
#   real_cmp.png / .csv            sub-723: HRFs, AR coefficients, AR spectra, peak amplitude/latency, metrics
# Every figure and table also has Cedalion AR-IRLS (same y_s and design [X, N], betas of its last iteration) for
# each variant: HRF = B beta, 95% band = +-1.96 SE from the RLM covariance; peak amplitude / latency from 4000
# draws of N(beta, Cov) so they compare with the posterior draws.
#
# Shell overrides: BAYES_SUBJECT, BAYES_PARCEL, BAYES_RUN_KEYS (comma-separated), BAYES_SIM_NAME,
# BAYES_CMP_DRAWS (draws = tune, default 500), BAYES_CMP_OVERWRITE (0/1), BAYES_CMP_OUT (output dir),
# BAYES_TARGET_ACCEPT (default 0.9).
#%% load library
import os
import sys
import gzip
import pickle
import time
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import scipy.signal
import statsmodels.api as sm
import matplotlib.pyplot as plt
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from scipy.signal import butter, sosfiltfilt
from scipy.stats import t as t_dist
modeling_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
git_path = os.path.join(modeling_path, os.pardir)
sys.path.append(modeling_path)
sys.path.append(os.path.join(modeling_path, 'data simulation'))
sys.path.append(os.path.join(git_path, 'preproc_pipe'))
import model
from params_setting import *
from sim_utils import true_trial_hrfs
import cedalion.io
import cedalion.models.glm as glm
from cedalion.math.ar_model import bic_arfit

#%% settings
subject = os.environ.get('BAYES_SUBJECT', 'sub-723')
select_parcel = os.environ.get('BAYES_PARCEL', 'DorsAttnB_PostC_2_RH')
select_chromo = 'HbO'
run_keys = os.environ.get('BAYES_RUN_KEYS', 'gradcpt1').split(',')
# simulation fit by data simulation/cmp_HRF_simulation.py (same subject and parcel)
sim_name = os.environ.get('BAYES_SIM_NAME',
                          'sim_mnt-correct_10pct-city_dgfit-end15_A0.0275_cv0.25_slogsd0.15_jit3_seed0')
l_cutoff = 0.02          # highpass cutoff (Hz) of the 'Hp' variant
h_flat_sd = 10.0         # prior sd of h (y standardized, so effectively flat)
pmax = 30                # max AR order of bic_arfit (as in the Bayes script and the saved AR-IRLS fits)
n_ar_irls_iter = 4       # Cedalion's ar_irls_GLM runs 4 AR iterations; P is the order of the last one
irls_norm = sm.robust.norms.TukeyBiweight(c=4.685)   # ar_irls_GLM default
n_draws = int(os.environ.get('BAYES_CMP_DRAWS', 500))
target_accept = float(os.environ.get('BAYES_TARGET_ACCEPT', 0.9))
is_overwrite = os.environ.get('BAYES_CMP_OVERWRITE', '0') == '1'
peak_win = (0.0, 18.0)   # lag window (s) for peak amplitude and latency
cfg_HRF_basis = {'t_pre': 2*units.s, 't_post': 18*units.s, 't_delta': 1*units.s, 't_std': 1*units.s}
cfg_GLM['drift_order'] = DRIFT_ORDER

variants = {'noHp': False, 'Hp': True}             # variant -> highpass y and design
datasets = {'sim': sim_name, 'real': None}         # dataset -> sim_name (None = real data)
colors = {'noHp': '#2a78d6', 'Hp': '#eb6834', 'truth': '#222222'}

out_dir = os.environ.get('BAYES_CMP_OUT') or os.path.join(
    project_path, 'derivatives', 'eeg', 'run_Bayes_image-space_gaussian-kernel_mnt-correct',
    'cmp_noHp_vs_Hp_noRidge', f'{subject}_{select_parcel}_{"-".join(run_keys)}')
os.makedirs(out_dir, exist_ok=True)
gauss_kernels = glm.GaussianKernels(cfg_HRF_basis['t_pre'], cfg_HRF_basis['t_post'],
                                    cfg_HRF_basis['t_delta'], cfg_HRF_basis['t_std'])


# ----------------------------------------------------------------------------
# Model pieces (same as run_Bayes_image-space_gaussian-kernel_mnt-correct.py, which runs on import)
# ----------------------------------------------------------------------------
def pacf_to_ar(r, P):
    """Durbin-Levinson: partial autocorrelations in (-1, 1) -> stationary AR coefficients."""
    phi = r[:1]
    for k in range(1, P):
        phi = pt.concatenate([phi - r[k] * phi[::-1], r[k:k + 1]])
    return phi


def lag_index(run_starts, T, P):
    """Times whose P-lag history lies inside one run (t_idx), and their lags (lag_idx[i, k] = t_idx[i] - k - 1)."""
    bounds = list(run_starts) + [T]
    t_idx = np.concatenate([np.arange(s + P, stop) for s, stop in zip(bounds[:-1], bounds[1:])])
    return t_idx, t_idx[:, None] - np.arange(1, P + 1)[None, :]


def build_model(x, X_ev, N, B, P, run_starts, h_sd=10.0, pacf_scale=1.0):
    """Flat-prior (noRidge), no-smoothness version of build_model in the Bayes script."""
    T, L = X_ev.shape
    lag_scale = pacf_scale / np.arange(1, P + 1)
    t_idx, lag_idx = lag_index(run_starts, T, P)
    with pm.Model() as m:
        h = pm.Normal("h", 0.0, h_sd, shape=L)
        pm.Deterministic("hrf", pt.dot(B, h))
        b = pm.Normal("b", 0.0, 1.0, shape=N.shape[1])
        z = pm.Normal("z", 0.0, lag_scale, shape=P)
        phi = pm.Deterministic("phi", pacf_to_ar(pt.tanh(z), P))
        sigma = pm.HalfNormal("sigma", 1.0)
        nu = pm.Deterministic("nu", 2.0 + pm.Gamma("nu_minus2", 2.0, 0.1))
        e = x - pt.dot(X_ev, h) - pt.dot(N, b)
        innov = e[t_idx] - pt.dot(e[lag_idx], phi)
        pm.Potential("lik", pm.logp(pm.StudentT.dist(nu=nu, mu=0.0, sigma=sigma), innov).sum())
    return m


def ar_irls(y, X, n_iter=n_ar_irls_iter):
    """Cedalion ar_irls_GLM written out to record the AR order of each iteration.
    Returns the orders of iterations 1..n_iter, whether bic_arfit reached pmax in each, and the final iteration's
    betas, their covariance (RLM, whitened data) and AR coefficients (no intercept)."""
    yorg, xorg = pd.Series(y), pd.DataFrame(X)
    params = sm.RLM(yorg, xorg, M=irls_norm).fit().params
    resid = pd.Series(yorg - xorg @ params)
    orders, reached = [], []
    for _ in range(n_iter):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            arcoef = bic_arfit(resid, pmax=pmax)
        wf = np.hstack([1, -np.asarray(arcoef.params)[1:]])
        p = len(wf) - 1
        yf = pd.Series(scipy.signal.lfilter(wf, 1, yorg.values))
        xf = pd.DataFrame(scipy.signal.lfilter(wf, 1, xorg.values, axis=0))
        fit = sm.RLM(yf[p:], xf.iloc[p:], M=irls_norm).fit()
        params = fit.params
        resid = pd.Series(yorg.values - xorg.values @ params.values)
        orders.append(p)
        reached.append(any('pmax was reached' in str(x.message) for x in w))
    return orders, reached, np.asarray(params), np.asarray(fit.cov_params()), np.asarray(arcoef.params)[1:]


#%% sensitive parcels (same mask as the Bayes script; GSR is the mean over them)
Adot = cedalion.io.load_Adot('/projectnb/nphfnirs/s/datasets/gradCPT_NN24/derivatives/cedalion/fw/probe/Adot_v26.nc')
Adot_brain = Adot.sel(vertex=Adot.is_brain.values)
Adot_brain = Adot_brain.sel(vertex=~Adot_brain.parcel.isin([
    'Background+FreeSurfer_Defined_Medial_Wall_LH', 'Background+FreeSurfer_Defined_Medial_Wall_RH']))
sensitivity_mask = (np.log10(Adot_brain[:, :, 1].sum('channel')) > -2).drop_vars('wavelength')
sensitive_parcels = np.unique(Adot_brain.sel(vertex=sensitivity_mask.values).parcel.values)
if select_parcel not in sensitive_parcels:
    raise ValueError(f"{select_parcel} is not among the {len(sensitive_parcels)} sensitive parcels.")


def load_inputs(sim):
    """Stims and parcel time series of the real data (sim None) or of a simulation."""
    if sim is None:
        stim_path, ts_path = get_image_space_paths(subject)
    else:
        sim_dir = os.path.join(project_path, 'derivatives', 'eeg', subject, 'simulation', sim)
        stim_path = os.path.join(sim_dir, f'{subject}_sim_stims.pkl')
        ts_path = os.path.join(sim_dir, f'{subject}_sim_parcel_ts.pkl')
    with gzip.open(stim_path, 'rb') as f:
        stims = pickle.load(f)['stims']
    with open(ts_path, 'rb') as f:
        runs = pickle.load(f)['parcel_ts']
    if len(runs) != len(stims):
        raise ValueError(f"{len(runs)} parcel runs but {len(stims)} stim tables ({ts_path}).")
    return stims, runs


def prepare(stims, raw_runs, is_hp):
    """Model inputs as in the Bayes script. The event regressors are always built on the full run and truncated
    with y, so the two variants differ only in the highpass (of y and of the regressors)."""
    run_idx = model.match_run_keys_to_image_runs(subject, run_keys, stims, project_path)
    all_runs, event_dms = [], []
    for run_key in run_keys:
        r_i = run_idx[run_key]
        stim, run = stims[r_i], raw_runs[r_i]
        run = run.sel(parcel=run.parcel.isin(sensitive_parcels)).sel(chromo=[select_chromo]).pint.to('micromolar')
        run.time.attrs['units'] = units.s
        fs = 1 / np.median(np.diff(run.time.values))
        sos = butter(4, l_cutoff, btype='highpass', fs=fs, output='sos')
        if is_hp:
            u = run.pint.units
            run = xr.apply_ufunc(sosfiltfilt, sos, run.pint.dequantify(), input_core_dims=[[], ['time']],
                                 output_core_dims=[['time']], exclude_dims={'time'}
                                 ).transpose(*run.dims).pint.quantify(u).assign_coords(time=run.time)
            run.time.attrs['units'] = units.s

        mnt = stim[(stim['trial_type'] == 'mnt') & (stim['response_code'] == 0)].copy()
        mnt['trial_type'] = 'mnt-correct'
        t_start = max(stim['onset'].min() - cfg_HRF_basis['t_pre'].magnitude, run.time.values[0])
        t_stop = min(stim['onset'].max() + cfg_HRF_basis['t_post'].magnitude, run.time.values[-1])
        mnt = mnt[(mnt['onset'] >= t_start) & (mnt['onset'] <= t_stop)]

        ev_dm = glm.design_matrix.hrf_regressors(run, mnt, gauss_kernels)
        common = ev_dm.common.fillna(0)
        if is_hp:
            common = common.copy(data=sosfiltfilt(sos, np.asarray(common.values), axis=common.dims.index('time')))
        ev_dm.common = common.sel(time=slice(t_start, t_stop))
        run = run.sel(time=slice(t_start, t_stop))
        if ev_dm.common.sizes['time'] != run.sizes['time']:
            raise ValueError(f"run {r_i}: event regressors and data differ in length.")
        t0 = run.time.values[0]
        run = run.assign_coords(time=run.time.values - t0)
        run.time.attrs['units'] = units.s
        ev_dm.common = ev_dm.common.assign_coords(time=run.time.values)
        all_runs.append(run)
        event_dms.append(ev_dm)
        print(f"  {run_key} (run {r_i}): {run.sizes['time']} samples, {len(mnt)} mnt-correct trials")

    basis = gauss_kernels(all_runs[0]).transpose('time', 'component')
    Y_all, dm_all, runs_updated = model.concatenate_runs_dms(all_runs, event_dms)
    event_names = list(dm_all.common.regressor.values)
    dm_all &= model.reduce(model.operator.and_, model.get_drift_legendre_regressors(runs_updated, cfg_GLM))
    dm_all &= model.reduce(model.operator.and_, model.get_global_mean_regressor(runs_updated))
    dm_all.common = dm_all.common.fillna(0).sel(chromo=[select_chromo])
    nuis_names = [r for r in dm_all.common.regressor.values if r not in event_names]
    for r in nuis_names:   # GSR columns to unit SD within their run
        if r.startswith('GS run'):
            col = dm_all.common.sel(regressor=r)
            dm_all.common.loc[dict(regressor=r)] = col / col.where(col != 0).std()
    X_dm = dm_all.common.sel(chromo=select_chromo).transpose('time', 'regressor')
    y = Y_all.sel(parcel=select_parcel, chromo=select_chromo).pint.dequantify().values   # micromolar
    return dict(X_ev=X_dm.sel(regressor=event_names).values, N=X_dm.sel(regressor=nuis_names).values,
                y_mean=y.mean(), y_scale=y.std(), y_s=(y - y.mean()) / y.std(),
                B=basis.values, hrf_t=basis.time.values, fs=fs,
                run_starts=np.r_[0, np.cumsum([r.sizes['time'] for r in runs_updated])[:-1]],
                run_idx=np.array([run_idx[k] for k in run_keys]))


#%% fit every dataset x variant
fits, order_rows = {}, []
for ds, sim in datasets.items():
    stims, raw_runs = load_inputs(sim)
    for var, is_hp in variants.items():
        print(f"\n=== {ds} / {var} ===")
        d = prepare(stims, raw_runs, is_hp)
        X_full = np.column_stack([d['X_ev'], d['N']])
        orders, reached, ai_beta, ai_cov, ai_phi = ar_irls(d['y_s'], X_full)
        P = orders[-1]
        order_rows += [dict(dataset=ds, variant=var, iteration=i + 1, order=o, pmax_reached=r)
                       for i, (o, r) in enumerate(zip(orders, reached))]
        print(f"  AR-IRLS orders by iteration: {orders} -> P = {P}" + ('  (pmax reached)' if reached[-1] else ''))
        if P == 0:
            raise ValueError(f"{ds}/{var}: AR-IRLS selected AR(0); the model needs P >= 1.")

        idata_path = os.path.join(out_dir, f'{ds}_{var}_idata.nc')
        if os.path.exists(idata_path) and not is_overwrite:
            idata = az.from_netcdf(idata_path)
            if int(idata.constant_data.attrs['ar_order']) != P or int(idata.constant_data.attrs['draws']) != n_draws:
                raise ValueError(f"{idata_path} was fit with P = {idata.constant_data.attrs['ar_order']}, "
                                 f"{idata.constant_data.attrs['draws']} draws; rerun with BAYES_CMP_OVERWRITE=1.")
            print(f"  loaded {idata_path}")
        else:
            m = build_model(d['y_s'], d['X_ev'], d['N'], d['B'], P, d['run_starts'], h_sd=h_flat_sd)
            t0 = time.time()
            with m:
                idata = pm.sample(draws=n_draws, tune=n_draws, chains=4, cores=4, target_accept=target_accept,
                                  nuts_sampler='pymc', random_seed=1, progressbar=False)
            print(f"  sampling time {time.time() - t0:.0f} s")
            idata.add_groups(constant_data=xr.Dataset(
                {'hrf_t': ('lag', d['hrf_t']), 'run_idx': ('run', d['run_idx']), 'y_scale': d['y_scale'],
                 'y_mean': d['y_mean'], 'B': (('lag', 'kernel'), d['B']), 'X_ev': (('time', 'kernel'), d['X_ev']),
                 'N': (('time', 'nuisance'), d['N']), 'y_s': ('time', d['y_s']),
                 'run_starts': ('run', d['run_starts']), 'P': P},
                attrs={'subject': subject, 'parcel': select_parcel, 'chromo': select_chromo,
                       'run_keys': ','.join(run_keys), 'sim_name': sim or '', 'unit': 'micromolar',
                       'hp': int(is_hp), 'hp_design': int(is_hp), 'l_cutoff': l_cutoff if is_hp else 0.0,
                       'ridge': 0, 'h_flat_sd': h_flat_sd, 'ar_order': P,
                       'ar_select': f'ar_irls_iter{n_ar_irls_iter}', 'draws': n_draws,
                       'target_accept': target_accept}))
            idata.to_netcdf(idata_path)
            print(f"  saved {idata_path}")
        L = d['X_ev'].shape[1]
        fits[(ds, var)] = dict(idata=idata, P=P, ai_beta=ai_beta[:L], ai_cov=ai_cov[:L, :L], ai_phi=ai_phi, **d)

pd.DataFrame(order_rows).to_csv(os.path.join(out_dir, 'ar_irls_orders.csv'), index=False)


#%% summaries
def hrf_draws(f):
    """Posterior draws of the HRF B h in micromolar: (draws, lag)."""
    return f['idata'].posterior['hrf'].stack(s=('chain', 'draw')).values.T * f['y_scale']


def peak(x, hrf_t):
    """Peak amplitude and latency of HRF(s) x (..., lag) within peak_win."""
    sel = (hrf_t >= peak_win[0]) & (hrf_t <= peak_win[1])
    xs = x[..., sel]
    return xs.max(-1), hrf_t[sel][xs.argmax(-1)]


def ar_irls_hrf(f, n=4000, seed=0):
    """AR-IRLS HRF in micromolar: estimate, 95% band (+-1.96 SE) and draws of N(beta, Cov) (n, lag)."""
    B, sc = f['B'], f['y_scale']
    est = B @ f['ai_beta'] * sc
    se = np.sqrt(np.einsum('lk,km,lm->l', B, f['ai_cov'], B)) * sc
    draws = np.random.default_rng(seed).multivariate_normal(f['ai_beta'], f['ai_cov'], n) @ B.T * sc
    return est, est - 1.96 * se, est + 1.96 * se, draws


def fit_summary(f, truth=None, method='Bayes'):
    """Metrics of the Bayes posterior or (method 'AR-IRLS') of the AR-IRLS fit."""
    idata, hrf_t = f['idata'], f['hrf_t']
    if method == 'Bayes':
        hd = hrf_draws(f)
        mean, (lo, hi) = hd.mean(0), np.percentile(hd, [2.5, 97.5], 0)
        rhat = az.rhat(idata, var_names=['h', 'phi', 'sigma', 'nu'])
        ess = az.ess(idata, var_names=['h', 'phi', 'sigma', 'nu'])
        s = {'P (AR-IRLS last iteration)': f['P'],
             'divergences': int(idata.sample_stats['diverging'].sum()),
             'max R-hat': float(max(rhat[v].max() for v in rhat.data_vars)),
             'min bulk ESS': float(min(ess[v].min() for v in ess.data_vars)),
             'sigma (uM)': float(idata.posterior['sigma'].mean()) * f['y_scale'],
             'nu': float(idata.posterior['nu'].mean()),
             'sum phi': float(idata.posterior['phi'].sum('phi_dim_0').mean())}
    else:
        mean, lo, hi, hd = ar_irls_hrf(f)
        s = {'P (AR-IRLS last iteration)': f['P'], 'sum phi': float(f['ai_phi'].sum())}
    amp, lat = peak(hd, hrf_t)
    s.update({'peak mean (uM)': amp.mean(), 'peak at estimate (uM)': peak(mean, hrf_t)[0],
         'peak 95% lo': np.percentile(amp, 2.5),
         'peak 95% hi': np.percentile(amp, 97.5),
         'latency median (s)': np.median(lat),
         'mean 95% band width (uM)': np.mean(hi - lo)})
    if truth is not None:
        t_amp, t_lat = peak(truth, hrf_t)
        s.update({'corr(post mean, truth)': np.corrcoef(mean, truth)[0, 1],
                  'RMSE (uM)': np.sqrt(np.mean((mean - truth) ** 2)),
                  'RMSE / true peak': np.sqrt(np.mean((mean - truth) ** 2)) / t_amp,
                  'coverage: truth in 95% CrI': np.mean((truth >= lo) & (truth <= hi)),
                  'true peak (uM)': t_amp, 'true latency (s)': t_lat})
    return pd.Series(s), mean, lo, hi, amp, lat


def style(ax):
    ax.axhline(0, color='#cccccc', lw=0.8, zorder=0)
    ax.axvline(0, color='#cccccc', lw=0.8, zorder=0)
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)


def ar_spectrum(phi, fs, nfreq=512):
    f, h = scipy.signal.freqz([1.0], np.hstack([1, -phi]), worN=nfreq, fs=fs)
    return f, 10 * np.log10(np.abs(h) ** 2)


run_lab = '-'.join(run_keys)
methods = {'Bayes': '-', 'AR-IRLS': '--'}   # method -> line style (color = variant)
combos = [(m, v) for m in methods for v in variants]


def lab(m, v, ds):
    return f"{m} {v} (P = {fits[(ds, v)]['P']})"

#%% simulation: both variants vs ground truth
sim_dir = os.path.join(project_path, 'derivatives', 'eeg', subject, 'simulation', sim_name)
truth_tab = pd.read_csv(os.path.join(sim_dir, f'{subject}_sim_ground_truth.csv'))
f0 = fits[('sim', 'Hp')]
truth_tab = truth_tab[truth_tab['run_idx'].isin(f0['run_idx'])]
true_hrfs = true_trial_hrfs(truth_tab, f0['hrf_t'])              # (trials, lag), uM, unfiltered
n_tr = len(true_hrfs)
true_mean = true_hrfs.mean(0)
true_ci = t_dist.ppf(0.975, n_tr - 1) * true_hrfs.std(0, ddof=1) / np.sqrt(n_tr)

sim_sum, sim_res = {}, {}
for m, var in combos:
    sim_sum[f'{m} {var}'], *sim_res[(m, var)] = fit_summary(fits[('sim', var)], truth=true_mean, method=m)
sim_tab = pd.DataFrame(sim_sum).reindex(index=list(dict.fromkeys(k for v in sim_sum.values() for k in v.index)))
sim_tab.to_csv(os.path.join(out_dir, 'sim_cmp_truth.csv'))
print(f"\nsimulation ({sim_name}, {n_tr} trials):\n{sim_tab.round(4).to_string()}")

hrf_t = f0['hrf_t']
fig, axs = plt.subplots(1, 4, figsize=(20, 5.4), constrained_layout=True,
                        gridspec_kw={'width_ratios': [2, 1.5, 1, 1]})
a = axs[0]
a.fill_between(hrf_t, true_mean - true_ci, true_mean + true_ci, color=colors['truth'], alpha=0.15, lw=0)
a.plot(hrf_t, true_mean, color=colors['truth'], lw=2, label=f'ground truth (trial mean, 95% CI, n = {n_tr})')
for m, var in combos:
    mean, lo, hi, amp, lat = sim_res[(m, var)]
    if m == 'Bayes':
        a.fill_between(hrf_t, lo, hi, color=colors[var], alpha=0.15, lw=0)
    else:
        a.plot(hrf_t, lo, ':', color=colors[var], lw=1)
        a.plot(hrf_t, hi, ':', color=colors[var], lw=1)
    a.plot(hrf_t, mean, methods[m], color=colors[var], lw=2,
           label=lab(m, var, 'sim') + (': posterior mean, 95% CrI' if m == 'Bayes' else ': estimate, ±1.96 SE (dotted)'))
a.set(xlabel='Lag (s)', ylabel='HbO (µM)', title='HRF vs ground truth')
a.legend(frameon=False, fontsize=8, loc='upper right')
b = axs[1]
for m, var in combos:
    mean, lo, hi, _, _ = sim_res[(m, var)]
    if m == 'Bayes':
        b.fill_between(hrf_t, lo - true_mean, hi - true_mean, color=colors[var], alpha=0.15, lw=0)
    b.plot(hrf_t, mean - true_mean, methods[m], color=colors[var], lw=2, label=f'{m} {var}')
b.set(xlabel='Lag (s)', ylabel='µM', title='Estimate − truth (band: Bayes 95% CrI)')
b.legend(frameon=False, fontsize=8)
c, e = axs[2], axs[3]
t_amp, t_lat = peak(true_mean, hrf_t)
amp_bins = np.linspace(min(np.percentile(r[3], 0.5) for r in sim_res.values()),
                       max(np.percentile(r[3], 99.5) for r in sim_res.values()), 50)
lat_bins = np.arange(peak_win[0], peak_win[1] + 0.5, 0.5)
for m, var in combos:
    _, _, _, amp, lat = sim_res[(m, var)]
    kw = dict(alpha=0.45, histtype='stepfilled') if m == 'Bayes' else dict(histtype='step', ls='--', lw=1.8)
    c.hist(amp, bins=amp_bins, color=colors[var], density=True, label=f'{m} {var}', **kw)
    e.hist(lat, bins=lat_bins, color=colors[var], density=True, label=f'{m} {var}', **kw)
c.axvline(t_amp, color=colors['truth'], lw=2, label='truth')
e.axvline(t_lat, color=colors['truth'], lw=2, label='truth')
c.set(xlabel='Peak amplitude (µM)', ylabel='Density', title='Peak amplitude (draws)')
e.set(xlabel='Peak latency (s)', ylabel='Density', title='Peak latency (draws)')
for ax in (c, e):
    ax.legend(frameon=False, fontsize=8)
for ax in axs:
    style(ax)
fig.suptitle(f"{subject} {select_parcel} HbO, {run_lab}, simulation: no highpass vs highpass (y + design); "
             f"Bayes (flat prior on h) vs Cedalion AR-IRLS\n{sim_name}\n"
             + "   ".join(f"{c}: r = {sim_tab.loc['corr(post mean, truth)', c]:.2f}, "
                          f"RMSE/peak = {sim_tab.loc['RMSE / true peak', c]:.2f}, "
                          f"cov. = {sim_tab.loc['coverage: truth in 95% CrI', c]:.0%}" for c in sim_tab.columns))
fig.savefig(os.path.join(out_dir, 'sim_cmp_truth.png'), dpi=150)
print(f"saved {os.path.join(out_dir, 'sim_cmp_truth.png')}")

#%% real data: both variants
real_sum, real_res = {}, {}
for m, var in combos:
    real_sum[f'{m} {var}'], *real_res[(m, var)] = fit_summary(fits[('real', var)], method=m)
real_tab = pd.DataFrame(real_sum).reindex(index=list(dict.fromkeys(k for v in real_sum.values() for k in v.index)))
real_tab.to_csv(os.path.join(out_dir, 'real_cmp.csv'))
print(f"\nreal data:\n{real_tab.round(4).to_string()}")

fig, axs = plt.subplots(1, 4, figsize=(20, 5.2), constrained_layout=True,
                        gridspec_kw={'width_ratios': [2, 1.3, 1.3, 1]})
a, b, c, e = axs
amp_bins = np.linspace(min(np.percentile(r[3], 0.5) for r in real_res.values()),
                       max(np.percentile(r[3], 99.5) for r in real_res.values()), 50)
for m, var in combos:
    f = fits[('real', var)]
    mean, lo, hi, amp, lat = real_res[(m, var)]
    if m == 'Bayes':
        a.fill_between(f['hrf_t'], lo, hi, color=colors[var], alpha=0.15, lw=0)
    else:
        a.plot(f['hrf_t'], lo, ':', color=colors[var], lw=1)
        a.plot(f['hrf_t'], hi, ':', color=colors[var], lw=1)
    a.plot(f['hrf_t'], mean, methods[m], color=colors[var], lw=2,
           label=lab(m, var, 'real') + (': posterior mean, 95% CrI' if m == 'Bayes' else ': estimate, ±1.96 SE (dotted)'))
    off = {('Bayes', 'noHp'): -0.27, ('Bayes', 'Hp'): -0.09, ('AR-IRLS', 'noHp'): 0.09, ('AR-IRLS', 'Hp'): 0.27}[(m, var)]
    if m == 'Bayes':
        phi = f['idata'].posterior['phi'].stack(s=('chain', 'draw')).values.T
        plo, phi_hi = np.percentile(phi, [2.5, 97.5], 0)
        phi_m = phi.mean(0)
        b.errorbar(np.arange(1, f['P'] + 1) + off, phi_m, yerr=[phi_m - plo, phi_hi - phi_m], fmt='o', ms=4,
                   capsize=3, color=colors[var], label=f'{m} {var}')
    else:
        phi_m = f['ai_phi']
        b.plot(np.arange(1, len(phi_m) + 1) + off, phi_m, 'x', ms=7, mew=2, color=colors[var], label=f'{m} {var}')
    fr, sp = ar_spectrum(phi_m, f['fs'])
    c.plot(fr, sp, methods[m], color=colors[var], lw=1.8, label=f'{m} {var}')
    kw = dict(alpha=0.45, histtype='stepfilled') if m == 'Bayes' else dict(histtype='step', ls='--', lw=1.8)
    e.hist(amp, bins=amp_bins, color=colors[var], density=True, label=f'{m} {var}', **kw)
a.set(xlabel='Lag (s)', ylabel='HbO (µM)', title='HRF (B h)')
b.set(xlabel='Lag', ylabel='φ', title='AR coefficients (Bayes: mean, 95% CrI; AR-IRLS: ×)',
      xticks=np.arange(1, max(fits[('real', v)]['P'] for v in variants) + 1))
c.set(xlabel='Frequency (Hz)', ylabel='dB', title='AR spectrum 1/|A(f)|² (Bayes: posterior-mean φ; AR-IRLS: final φ)', xscale='log')
e.set(xlabel='Peak amplitude (µM)', ylabel='Density', title=f'Peak amplitude ({peak_win[0]:.0f}–{peak_win[1]:.0f} s)')
for ax in axs:
    style(ax)
    ax.legend(frameon=False, fontsize=8)
fig.suptitle(f"{subject} {select_parcel} HbO, {run_lab}, mnt-correct: no highpass vs highpass (y + design), "
             f"Bayes (flat prior on h) vs Cedalion AR-IRLS; P from AR-IRLS iteration {n_ar_irls_iter}")
fig.savefig(os.path.join(out_dir, 'real_cmp.png'), dpi=150)
print(f"saved {os.path.join(out_dir, 'real_cmp.png')}")
plt.show()
