# %% [markdown]
# # EEG theta (band-pass + Hilbert) vs behaviour
#
# **Signal.** Preprocessed gradCPT EEG (`<subject>/preprocessed_EEG_and_events/*_preproc_eeg.fif`, channels fz, cz,
# pz, oz). Each continuous run is band-pass filtered to theta (`THETA_BAND`, default 4-7 Hz; zero-phase FIR,
# `TRANS_BW` Hz transition bands) and Hilbert transformed: instantaneous power = |analytic|² (µV²), phase =
# angle(analytic) (0 rad = theta peak, ±π = trough). Filtering and the Hilbert transform are done on the whole run
# and epochs are cut afterwards, so epoch edges carry no filter / Hilbert edge artifacts.
#
# **Epochs.** `EPOCH_WIN` = -0.8 to 0.8 s around the event (0 = onset). A trial is dropped on a channel when the
# broadband (preprocessed) EEG exceeds `REJECT_PTP_UV` peak-to-peak in that window. Trials are pooled over runs within
# a subject; a subject enters a condition only with >= `MIN_TRIALS` clean trials.
#
# | Event | Trials | Time 0 |
# |---|---|---|
# | city_correct | city, button press | stimulus onset |
# | mnt_correct | mountain, no press (correct withhold) | stimulus onset |
# | mnt_incorrect | mountain, press (commission error) | stimulus onset |
# | resp_city_correct | city, press | button press (onset + RT) |
# | resp_mnt_incorrect | mountain, press | button press (onset + RT) |
#
# **Analyses**
# 1. *Phase locking.* Pairwise phase consistency (PPC; Vinck et al. 2010), the unbiased estimate of ITC², so
#    conditions with few trials (mnt_incorrect) are not inflated. Per subject and time point; group test of PPC > 0
#    (one-sided cluster permutation over time) and of condition differences (two-sided). Also the phase at time 0:
#    each subject's mean phase, Rayleigh test across subjects (do subjects share a preferred phase?).
# 2. *Power by event type.* Mean instantaneous power per subject and condition (dB = 10·log10 µV²), not baseline
#    corrected (with the 0.8 s trial rhythm the pre-stimulus window is the previous trial). Paired cluster
#    permutation over time on condition differences, plus a paired t-test of the mean in `STAT_WIN`.
# 3. *Whole-run theta power vs commission error rate.* Mean instantaneous power over the task period
#    [first onset, last onset + 0.8 s], skipping `ART_SEG` s segments above `REJECT_PTP_UV`; log10 µV². Pooled
#    Spearman, repeated-measures correlation (within subject) and Spearman of subject means (between subject), as
#    in `theta_run_vs_commission.py` (which uses Welch 4-8 Hz power).
# 4. *Zone, city_correct trials.* Zone = `VTC_smoothed` above (out) / at or below (in) the run median over all
#    trials (Esterman et al. 2013, as `EEG_zone_table_comparison.py`). Power time course in vs out; paired cluster
#    permutation on out - in and a paired t-test of the `STAT_WIN` mean.
# 5. *Single-trial images.* Per subject, run and event (city_correct, mnt_correct, mnt_incorrect; city_correct and
#    mnt_incorrect also response-locked),
#    theta power and phase of every clean trial stacked as rows, sorted by `VTC_smoothed` and smoothed across rows
#    with the VTC Gaussian, one panel per channel (`fig5_trial_images/<event>/`; details in section 10).
# 6. *Phase locking in vs out of the zone.* PPC per subject from in-zone, out-of-zone and all trials of each image
#    event (trials pooled over runs, zone as in analysis 4); group cluster test of out - in (section 11).
# 7. *Group-level VTC images.* Analysis 5 at group level: trials binned by VTC_smoothed quantile within each run,
#    per-subject bin × time images of power, PPC and phase averaged across subjects, and a per-time Spearman trend
#    across bins tested across subjects (section 13).
# 8. *Evoked removed.* Each subject's average evoked theta (per event and channel) subtracted from every trial before
#    power is taken (induced power); is the event-related theta more than the evoked wave? (section 14).
# 9. *Theta vs the P300.* Broadband ERP, band-passed ERP and theta power of mnt_correct vs city_correct, and tests of
#    whether the mountain theta increase can be explained by the P300 (section 15).
#
# **Caveats.** Stimuli come every 0.8 s, so the ±0.8 s window spans the previous and next trial; phase locking
# before 0 is expected from the stimulus rhythm alone. mnt_incorrect and the response-locked events contain a
# button press and mnt_correct does not, so stimulus-locked mountain contrasts mix error and motor activity.
# Clusters are corrected over time within one test, not across channels, conditions or analyses.
#
# Outputs: `<data_save_path>/xSubj_results/cmp_EEG_theta_vs_behavior/`.

# %% [markdown]
# ## 1. Setup

# %%
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import mne
from mne.stats import permutation_cluster_1samp_test
from scipy import stats
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter1d
from scipy.fft import next_fast_len
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

code_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
sys.path.insert(0, code_dir)
from utils import data_save_path, get_eeg_preproc_dir
import matplotlib.patheffects as pe

# ---- parameters ----
THETA_BAND = (4.0, 7.0)        # Hz, band-pass edges
TRANS_BW = 1.0                 # Hz, FIR transition bandwidth on each side
EPOCH_WIN = (-0.8, 0.8)        # s, 0 = event onset
STAT_WIN = {'stim': (0.0, 0.8), 'resp': (-0.4, 0.4)}   # s, window for scalar summaries
REJECT_PTP_UV = 100.0          # broadband peak-to-peak rejection per channel and epoch
ART_SEG = 1.0                  # s, segment length for artifact masking in the whole-run analysis
MIN_GOOD_FRAC = 0.5            # whole run: minimum clean fraction of the task period
MIN_TRIALS = 10                # clean trials per subject x condition (x zone)
MIN_MNT = 10                   # mountain trials per run for an error rate
SOA = 0.8                      # s
CH_NAMES = ['fz', 'cz', 'pz', 'oz']
N_PERM = 5000
CLUSTER_ALPHA = 0.05           # cluster-forming threshold (t-test p)
SEED = 0
FORCE = False                  # True: recompute the subject-level cache
SORT_BY = 'VTC_smoothed'       # analysis 5: events.tsv column the trials are sorted by (or 'VTC')
IMG_EVENTS = ['city_correct', 'mnt_correct', 'resp_city_correct', 'mnt_incorrect', 'resp_mnt_incorrect']
                               # analysis 5-7: events (keys of EVENTS) to image
SMOOTH_L = 20                  # analysis 5: Gaussian window (trials) over sorted rows, the same window that makes
                               # VTC_smoothed (utils.smoothing_VTC_gaussian_array, L=20 -> sigma 3.8, radius 10);
                               # 0 = no smoothing
SMOOTH_L_EVENT = {'mnt_correct': 5, 'mnt_incorrect': 5, 'resp_mnt_incorrect': 5}  # analysis 5: per-event override
                               # (only ~32 mnt_correct and ~12 mnt_incorrect trials per run)
MIN_IMG_TRIALS = 10            # analysis 5: clean trials a panel needs
N_VTC_BINS = {'mnt_correct': 5, 'mnt_incorrect': 3, 'resp_mnt_incorrect': 3}  # analysis 7: VTC_smoothed quantile
                               # bins per run (default N_VTC_BINS_DEFAULT; ~35 commission errors per subject)
N_VTC_BINS_DEFAULT = 10
MIN_BIN_TRIALS = 5             # analysis 7: clean trials per subject and bin (pooled over runs)
IMG_REFS = ['median', 'abs']   # analysis 5 power kinds: 'median' = dB re the median power of the run's clean epochs
                               # of that event (all trials and time points); 'run_theta' = dB re the run's mean theta
                               # power over the whole task period (analysis 3); 'time_mean' = dB re the mean over the
                               # run's trials at each time point; 'abs' = dB re 1 µV²
PHASE_IMGS = ['phase', 'ppc']  # analysis 5 phase kinds: 'phase' = circular mean phase over the smoothing window;
                               # 'ppc' = local pairwise phase consistency over the same Gaussian window (0 = chance)
RT_OVERLAY = [('city_correct', 'phase'), ('mnt_incorrect', 'phase')]  # analysis 5: (event, kind) images also saved with each trial's RT drawn
                               # on its row (+ RT smoothed with the same Gaussian), as <...>_<kind>_RT.png
MAKE_TRIAL_IMAGES = True       # analysis 5: False skips the per-subject PNGs (most of the run time)
ALLRUN_IMGS = True             # analysis 5: also save each image with all runs pooled into one panel per channel
                               # (trials of all runs sorted together by SORT_BY), as <...>_allruns.png
COMPARE_IMGS = [('resp_city_correct', 'resp_mnt_incorrect')]  # analysis 5: event pairs drawn as rows of one
                               # figure per subject (all runs pooled; kinds `PHASE_IMGS`), in fig5_trial_images/compare/
IMG_DECIM = 5                  # analysis 5: keep every n-th sample (500 -> 100 Hz; the envelope is < 7 Hz)

EVENTS = {  # name: (condition, lock)
    'city_correct': ('city_correct', 'stim'),
    'mnt_correct': ('mnt_correct', 'stim'),
    'mnt_incorrect': ('mnt_incorrect', 'stim'),
    'resp_city_correct': ('city_correct', 'resp'),
    'resp_mnt_incorrect': ('mnt_incorrect', 'resp'),
}
CONTRASTS = [('city_correct', 'mnt_correct'), ('mnt_incorrect', 'mnt_correct'),
             ('mnt_incorrect', 'city_correct'), ('resp_mnt_incorrect', 'resp_city_correct')]

band_tag = f'{THETA_BAND[0]:g}-{THETA_BAND[1]:g}Hz'
OUT_DIR = os.path.join(data_save_path, 'xSubj_results', 'cmp_EEG_theta_vs_behavior')
os.makedirs(OUT_DIR, exist_ok=True)
mne.set_log_level('ERROR')
PARAMS = dict(THETA_BAND=THETA_BAND, TRANS_BW=TRANS_BW, EPOCH_WIN=EPOCH_WIN, REJECT_PTP_UV=REJECT_PTP_UV,
              ART_SEG=ART_SEG, MIN_GOOD_FRAC=MIN_GOOD_FRAC, CH_NAMES=CH_NAMES, ACC_VERSION=2)

# colours: categorical slots in fixed order (condition identity), text inks, grid
COL = {'city_correct': '#257de0', 'mnt_correct': '#f47230', 'mnt_incorrect': '#00b894'}
COL.update({'resp_city_correct': COL['city_correct'], 'resp_mnt_incorrect': COL['mnt_incorrect']})
C_IN, C_OUT = '#257de0', '#f47230'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'lines.linewidth': 2})


# %% [markdown]
# ## 2. Band-pass + Hilbert per run; accumulate per subject
# Per subject, event and channel: sum of unit phase vectors S(t), sum of analytic values Z(t), sum of power P(t),
# trial count n (PPC = (|S|² - n) / (n(n - 1)), mean power = P / n, evoked theta = Z / n; analysis 8). Zone sums for city_correct. One row per run for analysis 3.

# %%
def label_trials(ev):
    is_city, is_mnt = ev.trial_type == 'city', ev.trial_type == 'mnt'
    pressed = ev.response_code.isin([1, -2]) & (ev.reaction_time > 0)
    cond = np.select([is_city & pressed, is_mnt & ~pressed, is_mnt & pressed], ['city_correct', 'mnt_correct',
                     'mnt_incorrect'], 'other')
    zone = np.where(ev.VTC_smoothed > ev.VTC_smoothed.median(), 'out', 'in')
    return cond, zone, pressed.values


def theta_analytic(data, sfreq):
    x = mne.filter.filter_data(data, sfreq, THETA_BAND[0], THETA_BAND[1], method='fir', phase='zero',
                               l_trans_bandwidth=TRANS_BW, h_trans_bandwidth=TRANS_BW, verbose=False)
    n = x.shape[-1]
    return hilbert(x, N=next_fast_len(n), axis=-1)[:, :n]


def new_acc(nt):
    return dict(S=np.zeros((len(CH_NAMES), nt), complex), Z=np.zeros((len(CH_NAMES), nt), complex),
                P=np.zeros((len(CH_NAMES), nt)), n=np.zeros(len(CH_NAMES), int))


def accumulate(acc, Z, ok, chs):
    """Z: (n_ch, n_ep, n_t) analytic epochs; ok: (n_ch, n_ep) clean mask."""
    for ci, ch in enumerate(chs):
        k = CH_NAMES.index(ch)
        z = Z[ci, ok[ci]]
        if len(z) == 0:
            continue
        acc['S'][k] += (z / np.abs(z)).sum(0)
        acc['Z'][k] += z.sum(0)
        acc['P'][k] += (np.abs(z) ** 2).sum(0)
        acc['n'][k] += len(z)


def process_run(fif, acc_subj):
    subject = os.path.basename(fif).split('_')[0]
    run_id = int(os.path.basename(fif).split('run-')[1][:2])
    ev_path = fif.replace('_preproc_eeg.fif', '_events.tsv')
    if not os.path.exists(ev_path):
        return None
    ev = pd.read_csv(ev_path, sep='\t')
    raw = mne.io.read_raw_fif(fif, preload=True)
    sfreq = raw.info['sfreq']
    chs = [c for c in CH_NAMES if c in raw.ch_names]
    data = raw.get_data(picks=chs) * 1e6
    A = theta_analytic(data, sfreq)
    offs = np.arange(int(round(EPOCH_WIN[0] * sfreq)), int(round(EPOCH_WIN[1] * sfreq)) + 1)
    cond, zone, pressed = label_trials(ev)
    onset = ev.onset.values.astype(float)
    t_resp = onset + np.where(pressed, ev.reaction_time.values, np.nan)

    def epochs(t_event, rows):
        rows = rows[np.isfinite(t_event[rows])]
        c = np.round(t_event[rows] * sfreq).astype(int)
        keep = (c + offs[0] >= 0) & (c + offs[-1] < data.shape[1])
        idx = c[keep, None] + offs[None, :]
        X = data[:, idx]
        ok = (X.max(-1) - X.min(-1)) <= REJECT_PTP_UV
        return A[:, idx], ok, rows[keep]

    for name, (c_name, lock) in EVENTS.items():
        rows = np.where(cond == c_name)[0]
        Z, ok, _ = epochs(onset if lock == 'stim' else t_resp, rows)
        accumulate(acc_subj.setdefault(name, new_acc(len(offs))), Z, ok, chs)
    Z, ok, kept = epochs(onset, np.where(cond == 'city_correct')[0])
    for zn in ['in', 'out']:
        m = zone[kept] == zn
        accumulate(acc_subj.setdefault(f'zone_{zn}', new_acc(len(offs))), Z[:, m], ok[:, m], chs)

    # --- whole-run theta power (analysis 3) ---
    mnt = ev.trial_type == 'mnt'
    row = dict(subject=subject, run=run_id, n_mnt=int(mnt.sum()),
               n_commission=int((cond == 'mnt_incorrect').sum()))
    row['commission_rate'] = row['n_commission'] / row['n_mnt'] if row['n_mnt'] >= MIN_MNT else np.nan
    s0 = max(int(round(onset.min() * sfreq)), 0)
    s1 = min(int(round((onset.max() + SOA) * sfreq)), data.shape[1])
    seg = int(round(ART_SEG * sfreq))
    nseg = (s1 - s0) // seg
    pw = np.abs(A[:, s0:s0 + nseg * seg]) ** 2
    X = data[:, s0:s0 + nseg * seg].reshape(len(chs), nseg, seg)
    good = (X.max(-1) - X.min(-1)) <= REJECT_PTP_UV
    for ci, ch in enumerate(chs):
        g = np.repeat(good[ci], seg)
        row[f'{ch}_good_frac'] = g.mean()
        row[f'{ch}_theta_run'] = np.log10(pw[ci, g].mean()) if g.mean() >= MIN_GOOD_FRAC else np.nan
    return row, offs / sfreq


cache = os.path.join(OUT_DIR, 'subject_level_cache.npz')
if os.path.exists(cache) and not FORCE and json.loads(str(np.load(cache)['params'])) == json.loads(json.dumps(PARAMS)):
    npz = np.load(cache, allow_pickle=True)
    ACC, TIMES = npz['acc'].item(), npz['times']
    runs = pd.read_csv(os.path.join(OUT_DIR, 'run_table.csv'))
    print('loaded cache', cache)
else:
    fifs = sorted(glob.glob(os.path.join(data_save_path, 'sub-*', 'preprocessed_EEG_and_events',
                                         'sub-*_task-gradCPT_run-*_preproc_eeg.fif')))
    ACC, rows = {}, []
    for f in fifs:
        subject = os.path.basename(f).split('_')[0]
        out = process_run(f, ACC.setdefault(subject, {}))
        if out is not None:
            rows.append(out[0]); TIMES = out[1]
            print(f'{subject} run {out[0]["run"]} done')
    runs = pd.DataFrame(rows).sort_values(['subject', 'run']).reset_index(drop=True)
    for ch in CH_NAMES:
        if f'{ch}_theta_run' not in runs:
            runs[f'{ch}_theta_run'] = np.nan
    runs.to_csv(os.path.join(OUT_DIR, 'run_table.csv'), index=False)
    np.savez(cache, acc=np.array(ACC, dtype=object), times=TIMES, params=json.dumps(PARAMS))

SUBJECTS = sorted(ACC)
T_MS = TIMES * 1e3
print(f'{len(SUBJECTS)} subjects, {len(runs)} runs; theta band {band_tag}')


# %% [markdown]
# ## 3. Subject-level measures

# %%
def subj_measure(key, kind):
    """(n_subj, n_ch, n_t); NaN where a subject has < MIN_TRIALS clean trials."""
    out = np.full((len(SUBJECTS), len(CH_NAMES), len(TIMES)), np.nan)
    for i, s in enumerate(SUBJECTS):
        a = ACC[s].get(key)
        if a is None:
            continue
        for k in range(len(CH_NAMES)):
            n = a['n'][k]
            if n < MIN_TRIALS:
                continue
            if kind == 'ppc':
                out[i, k] = (np.abs(a['S'][k]) ** 2 - n) / (n * (n - 1))
            elif kind == 'induced':   # mean |z - mean z|², x n/(n-1): power left after removing the evoked wave
                out[i, k] = 10 * np.log10((n * a['P'][k] - np.abs(a['Z'][k]) ** 2) / (n * (n - 1)))
            elif kind == 'evoked_frac':   # unbiased evoked power (|mean z|² minus its noise floor) / total, %
                out[i, k] = 100 * (np.abs(a['Z'][k]) ** 2 - a['P'][k]) / ((n - 1) * a['P'][k])
            else:
                out[i, k] = 10 * np.log10(a['P'][k] / n)
    return out


def trial_counts(key):
    return pd.DataFrame([ACC[s][key]['n'] if key in ACC[s] else [0] * len(CH_NAMES) for s in SUBJECTS],
                        index=SUBJECTS, columns=CH_NAMES)


PPC = {e: subj_measure(e, 'ppc') for e in EVENTS}
POW = {e: subj_measure(e, 'pow') for e in EVENTS}
ZPOW = {z: subj_measure(f'zone_{z}', 'pow') for z in ['in', 'out']}
counts = pd.concat({e: trial_counts(e) for e in list(EVENTS) + ['zone_in', 'zone_out']}, axis=1)
counts.to_csv(os.path.join(OUT_DIR, 'clean_trial_counts.csv'))
print(counts.xs('fz', axis=1, level=1).describe().loc[['min', '50%', 'max']].round(0).to_string())


# %% [markdown]
# ## 4. Statistics helpers

# %%
def cluster_test(X, tail):
    """X: (n_subj, n_t), one-sample cluster permutation vs 0. Returns (n, T, [(mask, p), ...])."""
    X = X[np.all(np.isfinite(X), 1)]
    n = len(X)
    if n < 5:
        return n, None, []
    thr = stats.t.ppf(1 - CLUSTER_ALPHA / (1 if tail else 2), n - 1)
    T, clusters, pv, _ = permutation_cluster_1samp_test(X, threshold=thr, tail=tail, n_permutations=N_PERM,
                                                        out_type='mask', seed=SEED, verbose=False)
    masks = []
    for c in clusters:  # 1-D clusters can come back as slice tuples: make boolean masks
        m = np.zeros(X.shape[1], bool)
        m[c] = True
        masks.append(m)
    return n, T, list(zip(masks, pv))


def cluster_rows(res, times_ms=None, **info):
    n, T, cl = res
    rows = []
    for mask, p in cl:
        t = (T_MS if times_ms is None else times_ms)[mask]
        rows.append(dict(**info, n_subj=n, t_start_ms=t.min(), t_end_ms=t.max(),
                         t_peak_ms=t[np.argmax(np.abs(T[mask]))], sign=int(np.sign(T[mask].mean())), p_cluster=p))
    if not cl:
        rows.append(dict(**info, n_subj=n, p_cluster=np.nan))
    return rows


def win_mean(X, lock):
    w = (TIMES >= STAT_WIN[lock][0]) & (TIMES <= STAT_WIN[lock][1])
    return X[..., w].mean(-1)


def paired(d):
    d = d[np.isfinite(d)]
    t, p = stats.ttest_1samp(d, 0)
    return dict(n_subj=len(d), mean=d.mean(), sd=d.std(ddof=1), dz=d.mean() / d.std(ddof=1), t=t, p=p)


def rayleigh(theta):
    """Rayleigh test for non-uniform circular data (Zar 1999 approximation)."""
    n = len(theta)
    R = np.abs(np.exp(1j * theta).sum())
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - R ** 2)) - (1 + 2 * n))
    return R / n, np.angle(np.exp(1j * theta).sum()), min(p, 1.0)


def sig_masks(res):
    return [m for m, p in res[2] if p < 0.05]


# %% [markdown]
# ## 5. Analysis 1: phase locking to event types

# %%
clu, win = [], []
ppc_vs0 = {}
for e, (_, lock) in EVENTS.items():
    for k, ch in enumerate(CH_NAMES):
        r = cluster_test(PPC[e][:, k], tail=1)
        ppc_vs0[e, ch] = r
        clu += cluster_rows(r, analysis='1_phase_locking', measure='PPC', test=f'{e} > 0', channel=ch)
        win.append(dict(analysis='1_phase_locking', measure='PPC', test=f'{e} vs 0', channel=ch,
                        window_s=STAT_WIN[lock], **paired(win_mean(PPC[e][:, k], lock))))
ppc_con = {}
for a, b in CONTRASTS:
    lock = EVENTS[a][1]
    for k, ch in enumerate(CH_NAMES):
        D = PPC[a][:, k] - PPC[b][:, k]
        r = cluster_test(D, tail=0)
        ppc_con[a, b, ch] = r
        clu += cluster_rows(r, analysis='1_phase_locking', measure='PPC', test=f'{a} - {b}', channel=ch)
        win.append(dict(analysis='1_phase_locking', measure='PPC', test=f'{a} - {b}', channel=ch,
                        window_s=STAT_WIN[lock], **paired(win_mean(D, lock))))

# phase at time 0: subject mean phase (first order), Rayleigh across subjects (second order)
i0 = np.argmin(np.abs(TIMES))
phase_rows, PHASE0 = [], {}
for e in EVENTS:
    for k, ch in enumerate(CH_NAMES):
        ang, rlen, p1 = [], [], []
        for s in SUBJECTS:
            a = ACC[s].get(e)
            if a is None or a['n'][k] < MIN_TRIALS:
                continue
            n = a['n'][k]; S0 = a['S'][k, i0]
            ang.append(np.angle(S0)); rlen.append(np.abs(S0) / n)
            p1.append(min(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - np.abs(S0) ** 2)) - (1 + 2 * n)), 1.0))
        ang, rlen = np.array(ang), np.array(rlen)
        PHASE0[e, ch] = (ang, rlen)
        R2, mu, p2 = rayleigh(ang) if len(ang) >= 3 else (np.nan, np.nan, np.nan)
        phase_rows.append(dict(event=e, channel=ch, n_subj=len(ang), mean_itc_t0=rlen.mean(),
                               n_subj_rayleigh_p05=int((np.array(p1) < 0.05).sum()),
                               group_mean_phase_rad=mu, group_R=R2, group_rayleigh_p=p2))
phase_df = pd.DataFrame(phase_rows)
phase_df.to_csv(os.path.join(OUT_DIR, 'a1_phase_at_t0.csv'), index=False)
print(phase_df.round(3).to_string(index=False))


# %% [markdown]
# ## 6. Analysis 2: power by event type

# %%
pow_con = {}
for a, b in CONTRASTS:
    lock = EVENTS[a][1]
    for k, ch in enumerate(CH_NAMES):
        D = POW[a][:, k] - POW[b][:, k]
        r = cluster_test(D, tail=0)
        pow_con[a, b, ch] = r
        clu += cluster_rows(r, analysis='2_power', measure='power_dB', test=f'{a} - {b}', channel=ch)
        win.append(dict(analysis='2_power', measure='power_dB', test=f'{a} - {b}', channel=ch,
                        window_s=STAT_WIN[lock], **paired(win_mean(D, lock))))


# %% [markdown]
# ## 7. Analysis 4: in vs out of the zone, city_correct

# %%
zone_clu = {}
for k, ch in enumerate(CH_NAMES):
    D = ZPOW['out'][:, k] - ZPOW['in'][:, k]
    r = cluster_test(D, tail=0)
    zone_clu[ch] = r
    clu += cluster_rows(r, analysis='4_zone', measure='power_dB', test='out - in (city_correct)', channel=ch)
    win.append(dict(analysis='4_zone', measure='power_dB', test='out - in (city_correct)', channel=ch,
                    window_s=STAT_WIN['stim'], **paired(win_mean(D, 'stim'))))

clu_df, win_df = pd.DataFrame(clu), pd.DataFrame(win)
clu_df.to_csv(os.path.join(OUT_DIR, 'cluster_tests.csv'), index=False)
win_df.to_csv(os.path.join(OUT_DIR, 'window_tests.csv'), index=False)
print(clu_df[clu_df.p_cluster < 0.05].round(3).to_string(index=False))
print(win_df.round(3).to_string(index=False))


# %% [markdown]
# ## 8. Analysis 3: whole-run theta power vs commission error rate

# %%
def rmcorr(d, x, y):
    """Repeated-measures correlation (subject-centred Pearson), subjects with >= 2 runs."""
    d = d.dropna(subset=[x, y])
    d = d[d.groupby('subject')[x].transform('count') >= 2]
    xc = d[x] - d.groupby('subject')[x].transform('mean')
    yc = d[y] - d.groupby('subject')[y].transform('mean')
    r = np.corrcoef(xc, yc)[0, 1]
    dof = len(d) - d.subject.nunique() - 1
    t = r * np.sqrt(dof / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), dof), dof, d.subject.nunique()


subj_runs = runs.groupby('subject')[[f'{c}_theta_run' for c in CH_NAMES] + ['commission_rate']].mean()
run_res = []
for ch in CH_NAMES:
    x = f'{ch}_theta_run'
    r_p, p_p = stats.spearmanr(runs[x], runs.commission_rate, nan_policy='omit')
    r_w, p_w, dof, n_w = rmcorr(runs, x, 'commission_rate')
    ok = subj_runs[[x, 'commission_rate']].dropna()
    r_b, p_b = stats.spearmanr(ok[x], ok.commission_rate)
    run_res.append(dict(channel=ch, pooled_r=r_p, pooled_p=p_p,
                        n_runs=int(runs[[x, 'commission_rate']].dropna().shape[0]),
                        within_r=r_w, within_p=p_w, within_df=dof, within_n_subj=n_w,
                        between_r=r_b, between_p=p_b, n_subj=len(ok)))
run_res = pd.DataFrame(run_res)
run_res.to_csv(os.path.join(OUT_DIR, 'a3_run_theta_vs_commission.csv'), index=False)
print(run_res.round(3).to_string(index=False))


# %% [markdown]
# ## 9. Figures

# %%
def mean_sem(X):
    n = np.isfinite(X).all(-1).sum()
    return np.nanmean(X, 0), np.nanstd(X, 0, ddof=1) / np.sqrt(max(n, 1)), n


def add_cluster_bars(ax, bars, times_ms=None):
    """bars: list of (label, color, masks). Drawn as thick lines in a band below the data."""
    if not bars:
        return
    lo, hi = ax.get_ylim()
    step = 0.07 * (hi - lo)
    ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= hi])  # no tick labels in the bar band
    ax.set_ylim(lo - step * (len(bars) + 0.5), hi)
    for j, (label, color, masks) in enumerate(bars):
        y = lo - step * (j + 0.6)
        tt = T_MS if times_ms is None else times_ms
        ax.text(tt[0], y, label + ' ', ha='right', va='center', fontsize=7, color=INK2)
        for m in masks:
            ax.plot(tt[m], np.full(m.sum(), y), color=color, lw=4, solid_capstyle='butt')


def short(e):
    return e.replace('resp_', '').replace('city_correct', 'city').replace('mnt_correct', 'mnt_cor') \
            .replace('mnt_incorrect', 'mnt_inc')


def timecourse_figure(DATA, ylabel, title, fname, bars_fn):
    fig, axes = plt.subplots(len(CH_NAMES), 2, figsize=(12, 3.1 * len(CH_NAMES)), sharex=False)
    for k, ch in enumerate(CH_NAMES):
        for j, lock in enumerate(['stim', 'resp']):
            ax = axes[k, j]
            evs = [e for e in EVENTS if EVENTS[e][1] == lock]
            for e in evs:
                m, se, n = mean_sem(DATA[e][:, k])
                ax.fill_between(T_MS, m - se, m + se, color=COL[e], alpha=0.2, lw=0)
                ax.plot(T_MS, m, color=COL[e], label=f'{EVENTS[e][0]} (n = {n})')
            ax.axvline(0, color=INK2, lw=0.8)
            for s in (-SOA * 1e3, SOA * 1e3):
                if lock == 'stim':
                    ax.axvline(s, color=INK2, lw=0.6, ls=':')
            add_cluster_bars(ax, bars_fn(evs, ch))
            ax.set_title(f"{ch.upper()} · {'stimulus' if lock == 'stim' else 'response'}-locked")
            ax.set_ylabel(ylabel)
            if k == len(CH_NAMES) - 1:
                ax.set_xlabel(f"time from {'onset' if lock == 'stim' else 'button press'} (ms)")
            if k == 0:
                ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle(title, x=0.06, ha='left', fontsize=12, fontweight='bold', color=INK)
    fig.text(0.06, 0.005, 'Shading: ±1 SEM across subjects. Bars below: significant clusters (cluster permutation, '
             f'p < 0.05, {N_PERM} permutations; corrected over time only). Dotted: neighbouring trial onsets.',
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0.03, 0.015, 1, 0.97))
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def ppc_bars(evs, ch):
    bars = [(f'{short(e)} > 0', COL[e], sig_masks(ppc_vs0[e, ch])) for e in evs]
    bars += [(f'{short(a)} − {short(b)}', INK2, sig_masks(ppc_con[a, b, ch])) for a, b in CONTRASTS if a in evs]
    return bars


def pow_bars(evs, ch):
    return [(f'{short(a)} − {short(b)}', INK2, sig_masks(pow_con[a, b, ch])) for a, b in CONTRASTS if a in evs]


timecourse_figure(PPC, 'PPC', f'Theta ({band_tag}) phase locking: pairwise phase consistency by event type',
                  'fig1_phase_locking_PPC.png', ppc_bars)
timecourse_figure(POW, 'power (dB re 1 µV²)', f'Theta ({band_tag}) instantaneous power by event type',
                  'fig2_power_by_event.png', pow_bars)

# phase at time 0
fig, axes = plt.subplots(len(CH_NAMES), len(EVENTS), figsize=(2.6 * len(EVENTS), 3.3 * len(CH_NAMES)),
                         subplot_kw=dict(projection='polar'))
for k, ch in enumerate(CH_NAMES):
    for j, e in enumerate(EVENTS):
        ax = axes[k, j]
        ang, rlen = PHASE0[e, ch]
        row = phase_df[(phase_df.event == e) & (phase_df.channel == ch)].iloc[0]
        ax.scatter(ang, rlen, s=22, color=COL[e], edgecolor='white', linewidth=0.8, zorder=3)
        if np.isfinite(row.group_mean_phase_rad):
            ax.annotate('', xy=(row.group_mean_phase_rad, row.group_R * max(rlen.max(), 1e-3)), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color=INK, lw=1.5))
        ax.set_yticklabels([]); ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(['0', 'π/2', 'π', '−π/2'], fontsize=7)
        ax.set_title(f'{ch.upper()} · {short(e)}' + (' (resp)' if e.startswith('resp') else ''), fontsize=8.5,
                     loc='center', pad=12)
        ax.text(0.5, -0.18, f'Rayleigh p = {row.group_rayleigh_p:.3f}', transform=ax.transAxes, ha='center',
                fontsize=7.5, color=INK2)
fig.suptitle(f'Theta ({band_tag}) phase at time 0: dot = one subject (angle = mean phase, radius = ITC); '
             'arrow = group mean direction × R', x=0.02, ha='left', fontsize=11, fontweight='bold', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3.0)
fig.savefig(os.path.join(OUT_DIR, 'fig1b_phase_at_t0.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig)

# whole-run power vs commission rate
fig, axes = plt.subplots(len(CH_NAMES), 3, figsize=(13, 3.4 * len(CH_NAMES)))
for k, ch in enumerate(CH_NAMES):
    x = f'{ch}_theta_run'
    r = run_res.iloc[k]
    d = runs.dropna(subset=[x, 'commission_rate'])
    ax = axes[k, 0]
    for _, g in d.groupby('subject'):
        g = g.sort_values(x)
        ax.plot(g[x], g.commission_rate, color='#bdbdbd', lw=0.8, zorder=1)
    ax.scatter(d[x], d.commission_rate, s=30, color=COL['city_correct'], edgecolor='white', linewidth=1, zorder=3)
    ax.set_title(f'{ch.upper()} · all runs (n = {r.n_runs})')
    ax.text(0.98, 0.97, f'Spearman r = {r.pooled_r:.2f}\np = {r.pooled_p:.3f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=8.5)
    ax.set_ylabel('commission error rate')
    ax = axes[k, 1]
    dd = d[d.groupby('subject')[x].transform('count') >= 2]
    xc = dd[x] - dd.groupby('subject')[x].transform('mean')
    yc = dd.commission_rate - dd.groupby('subject').commission_rate.transform('mean')
    for s in dd.subject.unique():
        m = (dd.subject == s).values
        o = np.argsort(xc.values[m])
        ax.plot(xc.values[m][o], yc.values[m][o], color='#bdbdbd', lw=0.8, zorder=1)
    ax.scatter(xc, yc, s=30, color=COL['city_correct'], edgecolor='white', linewidth=1, zorder=3)
    ax.set_title(f'{ch.upper()} · within subject ({r.within_n_subj} subj.)')
    ax.text(0.98, 0.97, f'rmcorr r = {r.within_r:.2f}\np = {r.within_p:.3f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=8.5)
    ax.set_ylabel('error rate − subject mean')
    ax = axes[k, 2]
    sm = subj_runs[[x, 'commission_rate']].dropna()
    ax.scatter(sm[x], sm.commission_rate, s=40, color=COL['city_correct'], edgecolor='white', linewidth=1)
    ax.set_title(f'{ch.upper()} · subject means (n = {r.n_subj})')
    ax.text(0.98, 0.97, f'Spearman r = {r.between_r:.2f}\np = {r.between_p:.3f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=8.5)
    ax.set_ylabel('commission error rate')
    for j, ax in enumerate(axes[k]):
        ax.set_xlabel(f'{ch.upper()} theta power, log10 µV²' + (' − subject mean' if j == 1 else ''))
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.25 * (hi - lo))
fig.suptitle(f'Whole-run theta ({band_tag}, Hilbert) power vs commission error rate', x=0.06, ha='left',
             fontsize=12, fontweight='bold', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(OUT_DIR, 'fig3_run_theta_vs_commission.png'), dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close(fig)

# zone
fig, axes = plt.subplots(len(CH_NAMES), 3, figsize=(13, 3.1 * len(CH_NAMES)),
                         gridspec_kw=dict(width_ratios=[1, 1, 0.45]))
for k, ch in enumerate(CH_NAMES):
    ax = axes[k, 0]
    for z, c in [('in', C_IN), ('out', C_OUT)]:
        m, se, n = mean_sem(ZPOW[z][:, k])
        ax.fill_between(T_MS, m - se, m + se, color=c, alpha=0.2, lw=0)
        ax.plot(T_MS, m, color=c, label=f'{z} of the zone (n = {n})')
    ax.set_title(f'{ch.upper()} · city_correct, power'); ax.set_ylabel('power (dB re 1 µV²)')
    ax = axes[k, 1]
    D = ZPOW['out'][:, k] - ZPOW['in'][:, k]
    m, se, n = mean_sem(D)
    ax.fill_between(T_MS, m - se, m + se, color=INK2, alpha=0.2, lw=0)
    ax.plot(T_MS, m, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    add_cluster_bars(ax, [('out − in', INK, sig_masks(zone_clu[ch]))])
    ax.set_title(f'{ch.upper()} · out − in'); ax.set_ylabel('Δ power (dB)')
    for ax in axes[k, :2]:
        ax.axvline(0, color=INK2, lw=0.8)
        for s in (-SOA * 1e3, SOA * 1e3):
            ax.axvline(s, color=INK2, lw=0.6, ls=':')
    ax = axes[k, 2]
    wi, wo = win_mean(ZPOW['in'][:, k], 'stim'), win_mean(ZPOW['out'][:, k], 'stim')
    ok = np.isfinite(wi) & np.isfinite(wo)
    for a_, b_ in zip(wi[ok], wo[ok]):
        ax.plot([0, 1], [a_, b_], color='#bdbdbd', lw=0.8)
    ax.scatter(np.zeros(ok.sum()), wi[ok], s=26, color=C_IN, zorder=3)
    ax.scatter(np.ones(ok.sum()), wo[ok], s=26, color=C_OUT, zorder=3)
    r = win_df[(win_df.analysis == '4_zone') & (win_df.channel == ch)].iloc[0]
    ax.set_xticks([0, 1]); ax.set_xticklabels(['in', 'out']); ax.set_xlim(-0.4, 1.4)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.15 * (hi - lo))  # headroom for the stats text
    ax.set_title(f'{STAT_WIN["stim"][0]:g}-{STAT_WIN["stim"][1]:g} s mean', fontsize=9)
    ax.text(0.5, 0.98, f'dz = {r.dz:.2f}, p = {r.p:.3f}', transform=ax.transAxes, ha='center', va='top',
            fontsize=8)
    if k == 0:
        axes[k, 0].legend(frameon=False, fontsize=8, loc='upper right')
for ax in axes[-1, :2]:
    ax.set_xlabel('time from onset (ms)')
fig.suptitle(f'Theta ({band_tag}) power in vs out of the zone, city_correct trials', x=0.06, ha='left',
             fontsize=12, fontweight='bold', color=INK)
fig.text(0.06, 0.005, 'Zone = VTC_smoothed above / below the run median. ±1 SEM across subjects. Bar: significant '
         'cluster (p < 0.05). Right: one line per subject.', fontsize=8, color=INK2)
fig.tight_layout(rect=(0.03, 0.015, 1, 0.97))
fig.savefig(os.path.join(OUT_DIR, 'fig4_zone_city_correct.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved to', OUT_DIR)


# %% [markdown]
# ## 10. Analysis 5: single-trial theta power and phase, sorted by VTC
# One figure per subject, event (`IMG_EVENTS`) and image kind; rows = runs, columns = channels. Each image row is one
# clean trial (rejected per channel as above), rows sorted by `SORT_BY` with the lowest value at the bottom, then
# smoothed across sorted rows with the Gaussian kernel that smooths the VTC (utils.smoothing_VTC_gaussian_array:
# window L trials, sigma = (L - 1) / 5, radius = ceil((L - 1) / 2)). L = `SMOOTH_L` (20, as VTC_smoothed) unless
# `SMOOTH_L_EVENT` overrides it: mnt_correct has only ~32 trials per run (17-48), and 20 trials of the VTC window
# span ~2 mountain trials of task time, so mountains (and mnt_incorrect, ~12 per run) use L = 5. Panels with fewer than max(L, `MIN_IMG_TRIALS`) clean
# trials are left empty.
# Events: city_correct, mnt_correct and mnt_incorrect are locked to stimulus onset; resp_city_correct and
# resp_mnt_incorrect are the same trials locked to the button press (onset + RT).
#
# Power kinds (`IMG_REFS`):
# * 'median' (default): 10·log10(P(trial, t) / P_med), P_med = median instantaneous power over all clean epochs of
#   that event in the run (every trial and time point, i.e. the panel's pixels before smoothing). 0 dB = the typical
#   sample, red = more theta, blue = less. Symmetric colour scale per subject and channel (98th percentile of |value|).
# * 'run_theta': reference = the run's mean power over the whole task period (`<ch>_theta_run`, analysis 3). Power is
#   right-skewed, so the mean sits above the typical sample and most pixels are negative.
# * 'time_mean': subtracts the mean dB over the run's trials at each time point (also removes the event-locked course).
# * 'abs': dB re 1 µV², sequential blue scale (2nd-98th percentile).
# Phase kinds (`PHASE_IMGS`): each trial's phase (0 = peak, ±π = trough) as a unit vector; the same Gaussian is applied
# to cos φ and sin φ across sorted rows. 'phase' = angle of the smoothed vector (cyclic colour scale).
# 'ppc' = local pairwise phase consistency of the neighbouring sorted trials: with Gaussian weights w (sum 1, the VTC
# kernel truncated at its radius and renormalised at the panel edges, no mirroring),
#     PPC_w = (|Σ w_j e^{iφ_j}|² − Σ w_j²) / (1 − Σ w_j²),
# the weighted form of (|Σ e^{iφ}|² − N) / (N(N − 1)): the weighted mean of cos(φ_j − φ_k) over all pairs j ≠ k. Its
# expected value is the squared population ITC, 0 for random phases whatever the window, so red = phase-locked, blue =
# below chance (noise), symmetric scale. Where 'ppc' is near 0 the 'phase' colour is close to arbitrary.
# Dashed line = median of `SORT_BY` among the trials shown. Right column: the sorted `SORT_BY` values.
# RT overlay (`RT_OVERLAY`): the same image with each trial's button press drawn on its own row (white dots; at +RT
# for onset-locked images, the stimulus onset at −RT for response-locked ones) and the RT smoothed across the sorted
# rows with the same Gaussian (black line), saved as `..._<kind>_RT.png`. The x-axis is extended to the slowest RT;
# the image (epoch) ends at ±800 ms, marked by a dotted line.
# Files: `fig5_trial_images/<event>/<subject>_<event>_theta_by_<SORT_BY>_<kind>.png`.

# %%
def event_trial_data(fif, events):
    """Per-trial theta power (dB) and phase for each event in `events`: {event: dict(P, PH (n_ch, n_tr, n_t), NaN
    rows for rejected trials; sort values; trial_idx)}."""
    ev = pd.read_csv(fif.replace('_preproc_eeg.fif', '_events.tsv'), sep='\t')
    raw = mne.io.read_raw_fif(fif, preload=True)
    sfreq = raw.info['sfreq']
    chs = [c for c in CH_NAMES if c in raw.ch_names]
    data = raw.get_data(picks=chs) * 1e6
    A = theta_analytic(data, sfreq)
    offs = np.arange(int(round(EPOCH_WIN[0] * sfreq)), int(round(EPOCH_WIN[1] * sfreq)) + 1)
    cond, zone, pressed = label_trials(ev)
    t_lock = {'stim': ev.onset.values.astype(float),
              'resp': ev.onset.values + np.where(pressed, ev.reaction_time.values, np.nan)}
    out = {}
    for name in events:
        c_name, lock = EVENTS[name]
        rows = np.where((cond == c_name) & np.isfinite(ev[SORT_BY].values) & np.isfinite(t_lock[lock]))[0]
        c = np.round(t_lock[lock][rows] * sfreq).astype(int)
        keep = (c + offs[0] >= 0) & (c + offs[-1] < data.shape[1])
        rows, idx = rows[keep], c[keep, None] + offs[None, :]
        X = data[:, idx]
        ok = (X.max(-1) - X.min(-1)) <= REJECT_PTP_UV
        P = np.full((len(CH_NAMES), len(rows), len(offs[::IMG_DECIM])), np.nan, np.float32)
        PH = P.copy()
        for ci, ch in enumerate(chs):
            z = A[ci][idx[:, ::IMG_DECIM]]
            pw, ph = 10 * np.log10(np.abs(z) ** 2), np.angle(z)
            pw[~ok[ci]] = np.nan
            ph[~ok[ci]] = np.nan
            P[CH_NAMES.index(ch)], PH[CH_NAMES.index(ch)] = pw, ph
        out[name] = dict(P=P, PH=PH, sort=ev[SORT_BY].values[rows], trial_idx=rows, zone=zone[rows])
    return out


img_params = dict(PARAMS, SORT_BY=SORT_BY, IMG_DECIM=IMG_DECIM, IMG_EVENTS=IMG_EVENTS, with_zone=True)
img_cache = os.path.join(OUT_DIR, 'trial_image_cache.npz')
if os.path.exists(img_cache) and not FORCE and \
        json.loads(str(np.load(img_cache)['params'])) == json.loads(json.dumps(img_params)):
    TRIALS = np.load(img_cache, allow_pickle=True)['trials'].item()
else:
    TRIALS = {e: {} for e in IMG_EVENTS}
    for f in sorted(glob.glob(os.path.join(data_save_path, 'sub-*', 'preprocessed_EEG_and_events',
                                           'sub-*_task-gradCPT_run-*_preproc_eeg.fif'))):
        if not os.path.exists(f.replace('_preproc_eeg.fif', '_events.tsv')):
            continue
        subject = os.path.basename(f).split('_')[0]
        run_id = int(os.path.basename(f).split('run-')[1][:2])
        for e, v in event_trial_data(f, IMG_EVENTS).items():
            TRIALS[e][subject, run_id] = v
    np.savez(img_cache, trials=np.array(TRIALS, dtype=object), params=json.dumps(img_params))

T_IMG = T_MS[::IMG_DECIM]
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list(
    'blue_seq', ['#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])  # one hue, light -> dark
SEQ.set_bad('white')
DIV = matplotlib.colors.LinearSegmentedColormap.from_list(  # blue <-> red, neutral grey midpoint
    'blue_red', ['#0e3d7e', '#2370cd', '#84b9f3', '#efefef', '#f4a09a', '#e0403e', '#8c1416'])
TWILIGHT = plt.get_cmap('twilight_shifted')  # cyclic and perceptually uniform: -π and π share a colour
IMG_DIR = os.path.join(OUT_DIR, 'fig5_trial_images')


def smooth_rows(P, L, alpha=2.5):
    """Gaussian smoothing across rows with the VTC kernel (utils.smoothing_VTC_gaussian_array: sigma = (L-1)/(2·alpha),
    radius = ceil((L-1)/2), reflect at the edges)."""
    if L <= 1:
        return P
    return gaussian_filter1d(P, sigma=(L - 1) / (2 * alpha), radius=int(np.ceil((L - 1) / 2)), axis=0)


def smooth_phase(PH, L):
    """Gaussian-smoothed unit vectors across rows: complex mean resultant (angle = mean phase, |.| = consistency)."""
    return smooth_rows(np.cos(PH), L) + 1j * smooth_rows(np.sin(PH), L)


def gauss_weights(n, L, alpha=2.5):
    """(n, n) row-normalised VTC Gaussian weights across sorted trials, truncated at the kernel radius."""
    d = np.subtract.outer(np.arange(n), np.arange(n))
    sigma, radius = (L - 1) / (2 * alpha), int(np.ceil((L - 1) / 2))
    W = np.exp(-d ** 2 / (2 * sigma ** 2)) * (np.abs(d) <= radius)
    return W / W.sum(1, keepdims=True)


def local_ppc(PH, L):
    """Weighted pairwise phase consistency of each trial's Gaussian neighbourhood (rows), unbiased: E = ITC²."""
    W = gauss_weights(len(PH), max(L, 2))
    S = W @ np.exp(1j * PH)
    s2 = (W ** 2).sum(1, keepdims=True)
    return (np.abs(S) ** 2 - s2) / (1 - s2)


def make_image(P, kind, subject, run, ch, L):
    """P: clean trials sorted by SORT_BY (dB power or phase). Returns the smoothed image or None."""
    if kind in PHASE_IMGS:
        return np.angle(smooth_phase(P, L)) if kind == 'phase' else local_ppc(P, L)
    if kind == 'median':
        P = P - np.median(P)  # median of dB = dB of the median power
    elif kind == 'run_theta':
        p_run = runs.loc[(runs.subject == subject) & (runs.run == run), f'{ch}_theta_run']
        if p_run.empty or not np.isfinite(p_run.iloc[0]):
            return None
        P = P - 10 * p_run.iloc[0]  # theta_run is log10 µV²
    elif kind == 'time_mean':
        P = P - P.mean(0, keepdims=True)
    return smooth_rows(P, L)


def run_rt(subject, run, trial_idx):
    """Reaction time (s) of the given events.tsv rows."""
    ev = pd.read_csv(os.path.join(get_eeg_preproc_dir(subject),
                                  f'{subject}_task-gradCPT_run-{run:02d}_events.tsv'), sep='\t')
    return ev.reaction_time.values[trial_idx]


def concat_runs(data):
    """Pool each subject's runs into one pseudo-run 'all' (trials keep their own RT and run number)."""
    out = {}
    for s in sorted({s for s, _ in data}):
        parts = [(r, data[s, r]) for r in sorted(r for ss, r in data if ss == s)]
        out[s, 'all'] = {k: np.concatenate([d[k] for _, d in parts], axis=1 if k in ('P', 'PH') else 0)
                         for k in ('P', 'PH', 'sort', 'zone')}
        out[s, 'all']['rt'] = np.concatenate([run_rt(s, r, d['trial_idx']) for r, d in parts])
        out[s, 'all']['run'] = np.concatenate([np.full(len(d['sort']), r) for r, d in parts])
    return out


def plot_trial_images(event, kind, rt=False, allruns=False):
    lock = EVENTS[event][1]
    L = SMOOTH_L_EVENT.get(event, SMOOTH_L)
    key = 'PH' if kind in PHASE_IMGS else 'P'
    label = {'median': f'power, dB re run median ({event})', 'run_theta': 'power, dB re whole-run mean',
             'time_mean': 'power, dB re run mean at each time', 'abs': 'power (dB re 1 µV²)',
             'phase': 'phase (rad, 0 = peak)', 'ppc': 'local PPC (0 = chance)'}[kind]
    what = {'phase': 'phase (circular mean)', 'ppc': 'local phase consistency (PPC)'}.get(kind, 'power')
    out_dir = os.path.join(IMG_DIR, event)
    os.makedirs(out_dir, exist_ok=True)
    data = concat_runs(TRIALS[event]) if allruns else TRIALS[event]
    run_lab = lambda r: 'all runs' if r == 'all' else f'run {r}'
    for subject in sorted({s for s, _ in data}):
        run_ids = sorted(r for s, r in data if s == subject)
        n_r = len(run_ids)
        H = 3.2 * n_r + 1.2
        fig = plt.figure(figsize=(3.2 * len(CH_NAMES) + 1.6, H))
        gs = fig.add_gridspec(n_r + 1, len(CH_NAMES) + 1, height_ratios=[1] * n_r + [0.05],
                              top=1 - (1.05 if rt else 0.75) / H,
                              width_ratios=[1] * len(CH_NAMES) + [0.35], hspace=0.35, wspace=0.25)
        axes = np.array([[fig.add_subplot(gs[i, k]) for k in range(len(CH_NAMES) + 1)] for i in range(n_r)])
        for k, ch in enumerate(CH_NAMES):
            imgs, n_ok, rts = {}, {}, {}
            for r in run_ids:
                d = data[subject, r]
                good = np.isfinite(d[key][k]).all(1)
                n_ok[r] = int(good.sum())
                if n_ok[r] >= max(L, MIN_IMG_TRIALS):
                    o = np.argsort(d['sort'][good], kind='stable')
                    img = make_image(d[key][k][good][o], kind, subject, r, ch, L)
                    if img is not None:
                        imgs[r] = img
                        if rt:
                            rt_r = d['rt'][good][o] if 'rt' in d else run_rt(subject, r, d['trial_idx'][good][o])
                            rts[r] = rt_r * 1e3 * (1 if lock == 'stim' else -1)
            allp = np.concatenate([v.ravel() for v in imgs.values()]) if imgs else np.array([0., 1.])
            if kind == 'phase':
                vmin, vmax, cmap = -np.pi, np.pi, TWILIGHT
            elif kind == 'abs':
                (vmin, vmax), cmap = np.percentile(allp, [2, 98]), SEQ
            else:  # scale of the images as shown (after smoothing)
                vmax = np.percentile(np.abs(allp), 98); vmin = -vmax; cmap = DIV
            im = None
            for i, r in enumerate(run_ids):
                ax = axes[i, k]
                ax.grid(False)
                if r not in imgs:
                    ax.text(0.5, 0.5, 'no trials of this event\nin this run' if len(data[subject, r]['sort']) == 0 else
                            'channel removed\nin this run' if n_ok[r] == 0 else
                            f'too few clean trials\n(n = {n_ok[r]})' if n_ok[r] < max(L, MIN_IMG_TRIALS) else
                            'no whole-run reference\n(< 50 % clean)', transform=ax.transAxes, ha='center',
                            va='center', color=INK2)
                    ax.set_title(f'{run_lab(r)} · {ch.upper()}'); ax.set_xticks([]); ax.set_yticks([])
                    ax.spines[['left', 'bottom']].set_visible(False)
                    continue
                P = imgs[r]
                im = ax.imshow(P, aspect='auto', origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                               extent=(T_IMG[0], T_IMG[-1], 0.5, len(P) + 0.5), interpolation='nearest')
                ax.axvline(0, color=INK, lw=0.8)
                ax.axhline(len(P) / 2 + 0.5, color=INK, lw=0.8, ls='--')
                if rt:
                    y = np.arange(1, len(P) + 1)
                    ax.scatter(rts[r], y, s=3, color='white', edgecolor=INK, linewidth=0.3, zorder=3)
                    ax.plot(smooth_rows(rts[r], L), y, color=INK, lw=1.8, zorder=4,
                            path_effects=[pe.Stroke(linewidth=3.2, foreground='white'), pe.Normal()])
                    all_rt = np.concatenate([v for v in rts.values()])  # same x range in every panel
                    ax.set_xlim(min(T_IMG[0], all_rt.min() - 20), max(T_IMG[-1], all_rt.max() + 20))
                    ax.axvline(T_IMG[-1] if lock == 'stim' else T_IMG[0], color=INK2, lw=0.6, ls=':')
                ax.set_title(f'{run_lab(r)} · {ch.upper()} (n = {len(P)})')
                if k == 0:
                    ax.set_ylabel(f'trials, {SORT_BY} low → high')
                if i == n_r - 1:
                    ax.set_xlabel('time from onset (ms)' if lock == 'stim' else 'time from button press (ms)')
            cax = fig.add_subplot(gs[n_r, k])
            if im is None:
                cax.axis('off')
                continue
            cb = fig.colorbar(im, cax=cax, orientation='horizontal')
            cb.set_label(f'{ch.upper()} {label}', fontsize=8)
            cb.outline.set_visible(False)
            if kind == 'phase':
                cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
                cb.set_ticklabels(['−π', '−π/2', '0', 'π/2', 'π'])
        for i, r in enumerate(run_ids):
            ax = axes[i, -1]
            v = np.sort(data[subject, r]['sort'])
            ax.plot(v, np.arange(1, len(v) + 1), color=INK, lw=1.5)
            ax.set_ylim(0.5, len(v) + 0.5)
            ax.set_title(SORT_BY, fontsize=9)
            ax.set_yticklabels([])
            if i == n_r - 1:
                ax.set_xlabel(SORT_BY)
        ev_txt = {'resp_city_correct': 'city_correct trials, response-locked',
                  'resp_mnt_incorrect': 'mnt_incorrect trials, response-locked'}.get(event, f'{event} trials')
        fig.suptitle(f'{subject} · theta ({band_tag}) {what}, {ev_txt}, sorted by {SORT_BY}'
                     + (f' (Gaussian, {L}-trial window)' if L > 1 else '') + (', all runs pooled' if allruns else '')
                     + ('\nwhite dots = each trial\'s ' + ('button press (RT)' if lock == 'stim' else 'stimulus onset (−RT)')
                        + '; black line = the same, smoothed like the rows' if rt else ''),
                     x=0.1, ha='left', y=1 - 0.2 / H, fontsize=12, fontweight='bold', color=INK)
        fig.savefig(os.path.join(out_dir, f'{subject}_{event}_theta_by_{SORT_BY}_{kind}{"_RT" if rt else ""}{"_allruns" if allruns else ""}.png'),
                    dpi=120,
                    bbox_inches='tight', facecolor='white')
        plt.close(fig)


def plot_event_comparison(events, kind):
    """One figure per subject: rows = `events` (all runs pooled, each smoothed with its own L), columns = channels."""
    lock = EVENTS[events[0]][1]
    datas = {e: concat_runs(TRIALS[e]) for e in events}
    out_dir = os.path.join(IMG_DIR, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    ev_lab = lambda e: e.replace('resp_', '') + (', press-locked' if EVENTS[e][1] == 'resp' else ', onset-locked')
    for subject in sorted(set.intersection(*[{s for s, _ in datas[e]} for e in events])):
        n_e = len(events)
        H = 4.6 * n_e + 1.0
        fig = plt.figure(figsize=(3.2 * len(CH_NAMES) + 2.2, H))
        gs = fig.add_gridspec(2 * n_e, len(CH_NAMES) + 2, width_ratios=[1] * len(CH_NAMES) + [0.35, 0.05],
                              height_ratios=[1, 0.32] * n_e, top=1 - 1.0 / H, hspace=0.5, wspace=0.25)
        for i, e in enumerate(events):
            d, L = datas[e][subject, 'all'], SMOOTH_L_EVENT.get(e, SMOOTH_L)
            imgs, ppc_all = {}, {}
            for k, ch in enumerate(CH_NAMES):
                good = np.isfinite(d['PH'][k]).all(1)
                for g, m in (('all', good), ('in', good & (d['zone'] == 'in')), ('out', good & (d['zone'] == 'out'))):
                    n = int(m.sum())  # PPC over the subject's clean trials of this event (unbiased), by zone
                    if n >= 2:
                        ppc_all.setdefault(k, {})[g] = (np.abs(np.exp(1j * d['PH'][k][m]).sum(0)) ** 2 - n) \
                            / (n * (n - 1)), n
                if good.sum() >= max(L, MIN_IMG_TRIALS):
                    o = np.argsort(d['sort'][good], kind='stable')
                    imgs[k] = make_image(d['PH'][k][good][o], kind, subject, 'all', ch, L)
            if kind == 'phase':
                vmin, vmax, cmap = -np.pi, np.pi, TWILIGHT
            else:
                vmax = np.percentile(np.abs(np.concatenate([v.ravel() for v in imgs.values()])), 98) if imgs else 1
                vmin, cmap = -vmax, DIV
            im = None
            for k, ch in enumerate(CH_NAMES):
                ax = fig.add_subplot(gs[2 * i, k])
                ax.grid(False)
                if k in ppc_all:
                    axr = fig.add_subplot(gs[2 * i + 1, k])
                    for g, (col, lw, ls) in {'in': (C_IN, 1.4, '-'), 'out': (C_OUT, 1.4, '-'),
                                             'all': (INK, 1.1, '--')}.items():
                        if g in ppc_all[k]:
                            v, n = ppc_all[k][g]
                            axr.plot(T_IMG, v, color=col, lw=lw, ls=ls,
                                     label={'in': 'in the zone', 'out': 'out of the zone', 'all': 'all'}[g]
                                     + f' (n = {n})')
                    axr.legend(frameon=False, fontsize=6, loc='upper left', handlelength=1.2, borderaxespad=0.1)
                    axr.axhline(0, color=INK2, lw=0.8); axr.axvline(0, color=INK2, lw=0.8)
                    axr.set_xlim(T_IMG[0], T_IMG[-1]); axr.tick_params(labelsize=7)
                    axr.set_xlabel('time from onset (ms)' if lock == 'stim' else 'time from button press (ms)',
                                   fontsize=8)
                    if k == 0:
                        axr.set_ylabel('PPC', fontsize=8)
                if k not in imgs:
                    ax.text(0.5, 0.5, 'too few clean trials', transform=ax.transAxes, ha='center', va='center',
                            color=INK2)
                    ax.set_xticks([]); ax.set_yticks([]); ax.spines[['left', 'bottom']].set_visible(False)
                    ax.set_title(ch.upper(), fontsize=9.5)
                    continue
                P = imgs[k]
                im = ax.imshow(P, aspect='auto', origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                               extent=(T_IMG[0], T_IMG[-1], 0.5, len(P) + 0.5), interpolation='nearest')
                ax.axvline(0, color=INK, lw=0.8)
                ax.axhline(len(P) / 2 + 0.5, color=INK, lw=0.8, ls='--')
                ax.set_title(f'{ch.upper()} (n = {len(P)}, L = {L})', fontsize=9.5)
                ax.set_xticklabels([])
                if k == 0:
                    ax.set_ylabel(f'{ev_lab(e)}\ntrials, {SORT_BY} low → high', fontsize=9)
            ax = fig.add_subplot(gs[2 * i, len(CH_NAMES)])
            v = np.sort(d['sort'])
            ax.plot(v, np.arange(1, len(v) + 1), color=INK, lw=1.5)
            ax.set_ylim(0.5, len(v) + 0.5); ax.set_yticklabels([]); ax.set_title(SORT_BY, fontsize=9)
            cax = fig.add_subplot(gs[2 * i, -1])
            if im is None:
                cax.axis('off')
                continue
            cb = fig.colorbar(im, cax=cax)
            cb.outline.set_visible(False)
            cb.set_label('phase (rad)' if kind == 'phase' else 'local PPC', fontsize=8)
            if kind == 'phase':
                cb.set_ticks([-np.pi, 0, np.pi]); cb.set_ticklabels(['−π', '0', 'π'])
        what = {'phase': 'phase (circular mean)', 'ppc': 'local phase consistency (PPC)'}[kind]
        fig.suptitle(f'{subject} · theta ({band_tag}) {what}, sorted by {SORT_BY}, all runs pooled '
                     f'(Gaussian window of L trials per event)\ntraces = PPC over the event\'s trials in the zone, out of the zone '
                     f'and all (0 = chance; y scales differ by row)', x=0.08, ha='left', y=1 - 0.2 / H, fontsize=12,
                     fontweight='bold', color=INK)
        fig.savefig(os.path.join(out_dir, f'{subject}_{"_vs_".join(events)}_theta_by_{SORT_BY}_{kind}_allruns.png'),
                    dpi=120, bbox_inches='tight', facecolor='white')
        plt.close(fig)


for allruns in ([False, True] if ALLRUN_IMGS else [False]) if MAKE_TRIAL_IMAGES else []:
    for event in IMG_EVENTS:
        for kind in IMG_REFS + PHASE_IMGS:
            plot_trial_images(event, kind, allruns=allruns)
    for event, kind in RT_OVERLAY:
        plot_trial_images(event, kind, rt=True, allruns=allruns)
for events in COMPARE_IMGS if MAKE_TRIAL_IMAGES else []:
    for kind in PHASE_IMGS:
        plot_event_comparison(list(events), kind)
print('saved trial images to', IMG_DIR)



# %% [markdown]
# ## 11. Analysis 6: theta phase locking (PPC) in vs out of the zone
# For each image event (`IMG_EVENTS`: onset-locked city_correct, mnt_correct and mnt_incorrect, response-locked
# city_correct and mnt_incorrect),
# per subject and channel, PPC(t) = (|Σ e^{iφ}|² − N) / (N(N − 1)) over the clean trials (pooled over runs) of
# * in: trials in the zone (`VTC_smoothed` ≤ run median over all trials, as analysis 4),
# * out: trials out of the zone,
# * all: both zones together (not the average of in and out: it also counts in-out trial pairs).
# PPC is unbiased (0 for random phases) whatever N, so in and out can be compared although their trial counts differ.
# A subject enters a group with >= `MIN_TRIALS` clean trials. Statistics across subjects: cluster permutation over
# time of out − in (two-sided) and a paired t-test of the `STAT_WIN` mean (stim 0-0.8 s, resp -0.4-0.4 s).
# Time base: 100 Hz (the image cache). Outputs: `a6_ppc_zone_clusters.csv`, `a6_ppc_zone_window_tests.csv`,
# `a6_ppc_zone_counts.csv`, `fig6_ppc_zone.png`.

# %%
ZONE_GROUPS = ['in', 'out', 'all']
SUBJ6 = sorted({s for e in IMG_EVENTS for s, _ in TRIALS[e]})
ZPPC, zcount = {}, []
for e in IMG_EVENTS:
    ZPPC[e] = {g: np.full((len(SUBJ6), len(CH_NAMES), len(T_IMG)), np.nan) for g in ZONE_GROUPS}
    for i, s in enumerate(SUBJ6):
        parts = [TRIALS[e][key] for key in sorted(TRIALS[e]) if key[0] == s]
        if not parts:
            continue
        zone = np.concatenate([d['zone'] for d in parts])
        for k, ch in enumerate(CH_NAMES):
            PH = np.concatenate([d['PH'][k] for d in parts])
            good = np.isfinite(PH).all(1)
            for g in ZONE_GROUPS:
                m = good & ((zone == g) if g != 'all' else True)
                zcount.append(dict(event=e, subject=s, channel=ch, zone=g, n=int(m.sum())))
                n = m.sum()
                if n >= MIN_TRIALS:
                    ZPPC[e][g][i, k] = (np.abs(np.exp(1j * PH[m]).sum(0)) ** 2 - n) / (n * (n - 1))
pd.DataFrame(zcount).to_csv(os.path.join(OUT_DIR, 'a6_ppc_zone_counts.csv'), index=False)

clu6, win6, zclu = [], [], {}
for e in IMG_EVENTS:
    lock = EVENTS[e][1]
    w = (T_IMG / 1e3 >= STAT_WIN[lock][0]) & (T_IMG / 1e3 <= STAT_WIN[lock][1])
    for k, ch in enumerate(CH_NAMES):
        D = ZPPC[e]['out'][:, k] - ZPPC[e]['in'][:, k]
        r = cluster_test(D, tail=0)
        zclu[e, ch] = r
        clu6 += cluster_rows(r, times_ms=T_IMG, event=e, channel=ch, test='PPC out - in')
        win6.append(dict(event=e, channel=ch, test='PPC out - in', window_s=STAT_WIN[lock], **paired(D[:, w].mean(1))))
        for g in ZONE_GROUPS:
            win6.append(dict(event=e, channel=ch, test=f'PPC {g} vs 0', window_s=STAT_WIN[lock],
                             **paired(ZPPC[e][g][:, k][:, w].mean(1))))
clu6, win6 = pd.DataFrame(clu6), pd.DataFrame(win6)
clu6.to_csv(os.path.join(OUT_DIR, 'a6_ppc_zone_clusters.csv'), index=False)
win6.to_csv(os.path.join(OUT_DIR, 'a6_ppc_zone_window_tests.csv'), index=False)
print(clu6[clu6.p_cluster < 0.05].round(3).to_string(index=False))
print(win6.round(4).to_string(index=False))

# %%
ZCOL = {'in': C_IN, 'out': C_OUT, 'all': INK2}
fig, axes = plt.subplots(len(CH_NAMES), len(IMG_EVENTS), figsize=(5.2 * len(IMG_EVENTS), 3.1 * len(CH_NAMES)),
                         squeeze=False)
for j, e in enumerate(IMG_EVENTS):
    lock = EVENTS[e][1]
    for k, ch in enumerate(CH_NAMES):
        ax = axes[k, j]
        for g in ZONE_GROUPS:
            m, se, n = mean_sem(ZPPC[e][g][:, k])
            if g != 'all':
                ax.fill_between(T_IMG, m - se, m + se, color=ZCOL[g], alpha=0.2, lw=0)
            ax.plot(T_IMG, m, color=ZCOL[g], lw=2 if g != 'all' else 1.2, ls='-' if g != 'all' else '--',
                    label=f"{ {'all': 'both zones', 'in': 'in the zone', 'out': 'out of the zone'}[g] } (n = {n})")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        if lock == 'stim':
            for t_ in (-SOA * 1e3, SOA * 1e3):
                ax.axvline(t_, color=INK2, lw=0.6, ls=':')
        add_cluster_bars(ax, [('out − in', INK, sig_masks(zclu[e, ch]))], times_ms=T_IMG)
        ev_txt = {'resp_city_correct': 'city_correct, response-locked',
                  'resp_mnt_incorrect': 'mnt_incorrect, response-locked'}.get(e, e)
        ax.set_title(f'{ch.upper()} · {ev_txt}')
        if j == 0:
            ax.set_ylabel('PPC')
        if k == len(CH_NAMES) - 1:
            ax.set_xlabel('time from onset (ms)' if lock == 'stim' else 'time from button press (ms)')
        if k == 0:
            ax.legend(frameon=False, fontsize=7.5, loc='upper left')
fig.suptitle(f'Theta ({band_tag}) phase locking (PPC) in vs out of the zone', x=0.06, ha='left', fontsize=12,
             fontweight='bold', color=INK)
fig.text(0.06, 0.005, 'Zone = VTC_smoothed above / below the run median; trials pooled over runs. ±1 SEM across '
         'subjects. Bar: significant out − in cluster (p < 0.05, corrected over time only). PPC = 0: no phase locking.',
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0.03, 0.015, 1, 0.97))
fig.savefig(os.path.join(OUT_DIR, 'fig6_ppc_zone.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved fig6_ppc_zone.png')


# %% [markdown]
# ## 12. The theta filter: how much time each sample mixes
# The band-pass is a one-pass, zero-phase (symmetric, non-causal) FIR from mne.filter.filter_data: Hamming window,
# passband `THETA_BAND`, `TRANS_BW` transition bands (-6 dB at 3.5 and 7.5 Hz), length 3.3 / TRANS_BW s
# (1651 taps at 500 Hz). Each filtered sample, and so each Hilbert power / phase value, is a weighted sum of the raw
# EEG under this kernel centred on it. The kernel is non-zero over ±(length / 2), but most of its weight is near the
# centre: `fig0_theta_filter.png` and `filter_properties.csv` give the half-widths holding 50/90/95/99 % of its
# energy (the weights that set power; the envelope of the kernel, from its Hilbert transform).

# %%
FS_REF = 500.0
h = mne.filter.create_filter(None, FS_REF, THETA_BAND[0], THETA_BAND[1], method='fir', phase='zero',
                             l_trans_bandwidth=TRANS_BW, h_trans_bandwidth=TRANS_BW, verbose=False)
t_h = (np.arange(len(h)) - len(h) // 2) / FS_REF
env = np.abs(hilbert(h))
cum = np.cumsum(env ** 2) / (env ** 2).sum()
filt_rows = [dict(quantity='taps', value=len(h)), dict(quantity='kernel half-length_s', value=(len(h) // 2) / FS_REF)]
half_w = {}
for q in (0.5, 0.9, 0.95, 0.99):
    half_w[q] = t_h[np.searchsorted(cum, 1 - (1 - q) / 2)]
    filt_rows.append(dict(quantity=f'energy {int(q * 100)}% half-width_s', value=half_w[q]))
fr = np.fft.rfftfreq(2 ** 16, 1 / FS_REF)
gain = np.abs(np.fft.rfft(h, 2 ** 16))
for f in (THETA_BAND[0] - TRANS_BW / 2, THETA_BAND[1] + TRANS_BW / 2):
    filt_rows.append(dict(quantity=f'gain at {f:g} Hz', value=float(np.interp(f, fr, gain))))
pd.DataFrame(filt_rows).to_csv(os.path.join(OUT_DIR, 'filter_properties.csv'), index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
ax = axes[0]
for q, a, yl in ((0.99, 0.10, 1.02), (0.95, 0.16, 1.02), (0.9, 0.24, 1.02)):
    ax.axvspan(-half_w[q] * 1e3, half_w[q] * 1e3, color=C_IN, alpha=a, lw=0)
    ax.text(half_w[q] * 1e3 + 8, env.max() * yl, f'{int(q * 100)}%: ±{half_w[q] * 1e3:.0f} ms', ha='left',
            va='bottom', fontsize=8, color=INK2, rotation=90)
ax.plot(t_h * 1e3, h, color=INK, lw=1)
ax.plot(t_h * 1e3, env, color=C_OUT, lw=1.5, label='envelope')
ax.plot(t_h * 1e3, -env, color=C_OUT, lw=1.5)
ax.set_xlim(t_h[0] * 1e3, t_h[-1] * 1e3); ax.set_ylim(-env.max() * 1.1, env.max() * 2.3)
ax.set_xlabel('time from the filtered sample (ms)'); ax.set_ylabel('kernel weight')
ax.set_title('Impulse response (shaded: share of the kernel energy)')
ax.legend(frameon=False, fontsize=8, loc='lower right')
ax = axes[1]
ax.axvspan(*THETA_BAND, color=C_IN, alpha=0.15, lw=0)
ax.plot(fr, gain, color=INK, lw=1.8)
ax.set_xlim(0, 12); ax.set_xlabel('frequency (Hz)'); ax.set_ylabel('gain')
ax.set_title(f'Frequency response (pass {THETA_BAND[0]:g}-{THETA_BAND[1]:g} Hz)')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig0_theta_filter.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(pd.DataFrame(filt_rows).to_string(index=False))



# %% [markdown]
# ## 13. Analysis 7: group-level images of theta power, PPC and phase by VTC_smoothed bin
# Analysis 5 sorted single trials within one subject and run; here the same question at group level. Single trials
# cannot be stacked across subjects, so within each run the clean trials of an event (per channel) are split into
# `VTC_smoothed` quantile bins (`N_VTC_BINS`: 10; 5 for mnt_correct with ~32 trials per run; 3 for mnt_incorrect
# with ~12 per run), bin 1 = lowest VTC
# (in the zone). Per subject, trials of a bin are pooled over runs and summarised per time point:
# * power: mean of 10·log10 power minus the run's median over that event's clean epochs (as analysis 5 'median'),
# * PPC: unbiased pairwise phase consistency of the bin's trials,
# * phase: the bin's mean unit vector; the group image shows the angle of the across-subject mean of these vectors,
# * RT: mean reaction time of the bin (drawn on the phase images; at −RT for the press-locked event).
# A subject enters with >= `MIN_BIN_TRIALS` clean trials in every bin. Group image = mean across subjects; for power
# each subject's bin x time image is first centred on its own grand mean (red = above that subject's average).
# Trend test: per subject and time point, Spearman r between bin number and the bin values (power or PPC), Fisher z,
# one-sample cluster permutation over time across subjects (two-sided; corrected over time only). The trace under
# each image is the across-subject mean r ± SEM with significant clusters.
# Outputs: `fig7_group_vtc_<power|ppc|phase>[_mnt_incorrect].png` (events split by `FIG7_GROUPS`), `a7_group_vtc_clusters.csv`, `a7_group_vtc_window_tests.csv`.

# %%
def vtc_bins(v, nb):
    """Quantile bin (0 .. nb-1) of each value within its run."""
    return (np.argsort(np.argsort(v, kind='stable'), kind='stable') * nb) // len(v)


def rank_rows(X):
    """Ranks along axis 0 (ties broken by order; fine for continuous values)."""
    return np.argsort(np.argsort(X, axis=0), axis=0).astype(float)


GROUP = {}   # event -> dict(power, ppc, vec (n_subj, n_ch, nb, n_t); rt (n_subj, nb); subjects)
for e in IMG_EVENTS:
    nb = N_VTC_BINS.get(e, N_VTC_BINS_DEFAULT)
    subs = sorted({s for s, _ in TRIALS[e]})
    shape = (len(subs), len(CH_NAMES), nb, len(T_IMG))
    G = dict(power=np.full(shape, np.nan), ppc=np.full(shape, np.nan), vec=np.full(shape, np.nan, complex),
             rt=np.full((len(subs), nb), np.nan), nb=nb, subjects=subs)
    for i, s in enumerate(subs):
        runs_s = sorted(r for ss, r in TRIALS[e] if ss == s)
        rt_bins = [[] for _ in range(nb)]
        for k in range(len(CH_NAMES)):
            pw_b, ph_b = [[] for _ in range(nb)], [[] for _ in range(nb)]
            for r in runs_s:
                d = TRIALS[e][s, r]
                good = np.isfinite(d['P'][k]).all(1) & np.isfinite(d['PH'][k]).all(1)
                if good.sum() < nb:
                    continue
                b = vtc_bins(d['sort'][good], nb)
                P = d['P'][k][good]
                P = P - np.median(P)
                PH = d['PH'][k][good]
                rt = run_rt(s, r, d['trial_idx'][good]) if k == 0 else None
                for j in range(nb):
                    pw_b[j].append(P[b == j]); ph_b[j].append(PH[b == j])
                    if rt is not None:
                        rt_bins[j].append(rt[b == j])
            n_b = [sum(len(x) for x in pw_b[j]) for j in range(nb)]
            if min(n_b) < MIN_BIN_TRIALS:
                continue
            for j in range(nb):
                Z = np.exp(1j * np.concatenate(ph_b[j]))
                n = len(Z)
                G['power'][i, k, j] = np.concatenate(pw_b[j]).mean(0)
                G['ppc'][i, k, j] = (np.abs(Z.sum(0)) ** 2 - n) / (n * (n - 1))
                G['vec'][i, k, j] = Z.mean(0)
        for j in range(nb):
            if rt_bins[j]:
                G['rt'][i, j] = np.concatenate(rt_bins[j]).mean()
    GROUP[e] = G

clu7, win7, trend = [], [], {}
for e in IMG_EVENTS:
    G, lock = GROUP[e], EVENTS[e][1]
    w = (T_IMG / 1e3 >= STAT_WIN[lock][0]) & (T_IMG / 1e3 <= STAT_WIN[lock][1])
    bin_rank = rank_rows(np.arange(G['nb'])[:, None])[:, 0]
    for meas in ['power', 'ppc']:
        for k, ch in enumerate(CH_NAMES):
            X = G[meas][:, k]                                   # (n_subj, nb, n_t)
            ok = np.isfinite(X).all((1, 2))
            R = np.full((len(X), len(T_IMG)), np.nan)
            for i in np.where(ok)[0]:
                rv = rank_rows(X[i])
                rv -= rv.mean(0); bb = bin_rank - bin_rank.mean()
                R[i] = (bb[:, None] * rv).sum(0) / np.sqrt((bb ** 2).sum() * (rv ** 2).sum(0))
            Zr = np.arctanh(np.clip(R, -0.999, 0.999))
            res = cluster_test(Zr, tail=0)
            trend[e, meas, ch] = (R, res)
            clu7 += cluster_rows(res, times_ms=T_IMG, event=e, measure=meas, channel=ch, test='Spearman r(bin) vs 0')
            win7.append(dict(event=e, measure=meas, channel=ch, test='mean z(r) in window', window_s=STAT_WIN[lock],
                             **paired(Zr[:, w].mean(1))))
clu7, win7 = pd.DataFrame(clu7), pd.DataFrame(win7)
clu7.to_csv(os.path.join(OUT_DIR, 'a7_group_vtc_clusters.csv'), index=False)
win7.to_csv(os.path.join(OUT_DIR, 'a7_group_vtc_window_tests.csv'), index=False)
print(clu7[clu7.p_cluster < 0.05].round(3).to_string(index=False))
print(win7.round(3).to_string(index=False))


# %%
FIG7_GROUPS = {'': ['city_correct', 'mnt_correct', 'resp_city_correct'],  # file suffix -> events (rows)
               '_mnt_incorrect': ['mnt_incorrect', 'resp_mnt_incorrect']}


def group_vtc_figure(meas, events, suffix=''):
    ev_txt = {'resp_city_correct': 'city_correct, press-locked', 'city_correct': 'city_correct, onset-locked',
              'mnt_correct': 'mnt_correct, onset-locked', 'mnt_incorrect': 'mnt_incorrect, onset-locked',
              'resp_mnt_incorrect': 'mnt_incorrect, press-locked'}
    with_trend = meas in ('power', 'ppc')
    hr = len(events) * (1.38 if with_trend else 1)
    n_rows = len(events) * (2 if with_trend else 1)
    fig = plt.figure(figsize=(17, 3.0 * hr + 1.0))
    gs = fig.add_gridspec(n_rows, len(CH_NAMES) + 1, height_ratios=([1, 0.38] if with_trend else [1]) * len(events),
                          width_ratios=[1] * len(CH_NAMES) + [0.05], hspace=0.55, wspace=0.22,
                          top=1 - 0.9 / (3.0 * hr + 1.0), bottom=0.7 / (3.0 * hr + 1.0))
    for ei, e in enumerate(events):
        G, lock = GROUP[e], EVENTS[e][1]
        nb = G['nb']
        row = ei * (2 if with_trend else 1)
        if meas == 'phase':
            imgs = [np.angle(np.nanmean(G['vec'][:, k], 0)) for k in range(len(CH_NAMES))]
            vmin, vmax, cmap = -np.pi, np.pi, TWILIGHT
        else:
            X = G[meas]
            if meas == 'power':  # centre each subject's bin x time image on its own grand mean
                X = X - np.nanmean(X, axis=(2, 3), keepdims=True)
            imgs = [np.nanmean(X[:, k], 0) for k in range(len(CH_NAMES))]
            vmax = np.nanpercentile(np.abs(np.concatenate([im.ravel() for im in imgs])), 99)
            vmin, cmap = -vmax, DIV
        rt_ms = np.nanmean(G['rt'], 0) * 1e3 * (1 if lock == 'stim' else -1)
        for k, ch in enumerate(CH_NAMES):
            ax = fig.add_subplot(gs[row, k])
            n_s = int(np.isfinite(G['power'][:, k]).all((1, 2)).sum())
            im = ax.imshow(imgs[k], aspect='auto', origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                           extent=(T_IMG[0], T_IMG[-1], 0.5, nb + 0.5), interpolation='nearest')
            ax.grid(False)
            ax.axvline(0, color=INK, lw=0.8)
            if meas == 'phase' and EVENTS[e][0] != 'mnt_correct':  # mnt_correct has no press
                ax.plot(rt_ms, np.arange(1, nb + 1), color=INK, lw=1.8, marker='o', ms=4, mfc='white',
                        path_effects=[pe.Stroke(linewidth=3.2, foreground='white'), pe.Normal()])
                ax.set_xlim(T_IMG[0], T_IMG[-1])
            ax.set_yticks([1, nb]); ax.set_yticklabels(['low', 'high'])
            ax.set_title(f'{ch.upper()} · {ev_txt[e]} (n = {n_s})', fontsize=9.5)
            if k == 0:
                ax.set_ylabel(f'VTC_smoothed bin\n(1-{nb})')
            if not with_trend:
                ax.set_xlabel('time from onset (ms)' if lock == 'stim' else 'time from press (ms)')
            if with_trend:
                ax.set_xticklabels([])
                axr = fig.add_subplot(gs[row + 1, k])
                R, res = trend[e, meas, ch]
                m, se, _ = mean_sem(R)
                axr.fill_between(T_IMG, m - se, m + se, color=INK2, alpha=0.2, lw=0)
                axr.plot(T_IMG, m, color=INK, lw=1.5)
                axr.axhline(0, color=INK2, lw=0.8); axr.axvline(0, color=INK2, lw=0.8)
                axr.set_xlim(T_IMG[0], T_IMG[-1])
                lo_ = min(-0.3, np.nanmin(m - se)); hi_ = max(0.3, np.nanmax(m + se))
                axr.set_ylim(lo_ - 0.25 * (hi_ - lo_), hi_)
                for mask in sig_masks(res):
                    axr.plot(T_IMG[mask], np.full(mask.sum(), lo_ - 0.15 * (hi_ - lo_)), color=INK, lw=4,
                             solid_capstyle='butt')
                if k == 0:
                    axr.set_ylabel('r (bin)', fontsize=8)
                axr.tick_params(labelsize=8)
                axr.set_xlabel('time from onset (ms)' if lock == 'stim' else 'time from press (ms)', fontsize=8)
        cax = fig.add_subplot(gs[row, -1])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_visible(False)
        cb.set_label({'power': 'dB re subject mean', 'ppc': 'PPC', 'phase': 'phase (rad)'}[meas], fontsize=8)
        if meas == 'phase':
            cb.set_ticks([-np.pi, 0, np.pi]); cb.set_ticklabels(['−π', '0', 'π'])
    title = {'power': 'theta power', 'ppc': 'theta phase locking (PPC)', 'phase': 'theta phase (mean across subjects)'}
    fig.suptitle(f'Group level: {title[meas]} ({band_tag}) by VTC_smoothed bin', x=0.06, ha='left', fontsize=13,
                 fontweight='bold', color=INK, y=0.995)
    note = ('Bins = VTC_smoothed quantiles within each run (low = in the zone); mean across subjects. '
            + ('Trace: Spearman r between bin and value at each time, mean ± SEM across subjects; bar = significant '
               'cluster (p < 0.05, corrected over time only).' if with_trend else
               'Line = mean RT of each bin (at −RT for press-locked events; none for mnt_correct).'))
    fig.text(0.06, 0.003, note, fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT_DIR, f'fig7_group_vtc_{meas}{suffix}.png'), dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)


for meas in ['power', 'ppc', 'phase']:
    for suffix, evs in FIG7_GROUPS.items():
        group_vtc_figure(meas, [e for e in evs if e in IMG_EVENTS], suffix)
print('saved fig7_group_vtc_*.png')



# %% [markdown]
# ## 14. Analysis 8: theta power with the evoked response removed
# Phase locking (PPC) cannot tell whether an event resets ongoing theta or adds an evoked wave (ERP: CRN / ERN /
# motor potential) on top of it (Yeung et al. 2007). Check: per subject, event and channel, subtract the average
# evoked response from every trial, then take power. Filtering and the Hilbert transform are linear, so this is the
# trial's analytic theta z_j(t) minus the subject's mean analytic theta m(t) = mean_j z_j(t) (all clean trials of the
# event, pooled over runs; zone analyses subtract each zone's own mean). Because z comes from the filtered continuous
# run, m is the evoked response over the filter's whole span, not just the epoch.
# * induced power = mean_j |z_j − m|² · n / (n − 1) (the factor removes the 1/n shrinkage from subtracting a mean
#   that includes the trial itself), in dB re 1 µV²;
# * evoked fraction = unbiased evoked power / total power, % (|m|² minus its noise floor mean|z|²/n; 0 = no evoked
#   theta, can dip below 0 by chance).
# Tests across subjects (cluster permutation over time, corrected over time only, plus a `STAT_WIN` t-test):
# * *time-locked modulation*: power minus its own mean over the epoch, vs 0 (two-sided), for total and induced power.
#   A modulation that survives in induced power is not only the evoked wave;
# * *event contrasts* (`CONTRASTS`) and *zone* out − in (city_correct) on induced power, as analyses 2 and 4.
# Caveat: in gradCPT a new image starts every 0.8 s, so an epoch's mean includes the neighbouring trials; the
# modulation test asks whether power is higher at some times than others, not against a resting baseline.
# Outputs: `fig8_induced_power.png`, `fig8b_evoked_fraction.png`, `a8_induced_clusters.csv`,
# `a8_induced_window_tests.csv`.

# %%
IND = {e: subj_measure(e, 'induced') for e in EVENTS}
EVF = {e: subj_measure(e, 'evoked_frac') for e in EVENTS}
ZIND = {z: subj_measure(f'zone_{z}', 'induced') for z in ['in', 'out']}

clu8, win8, mod8, con8 = [], [], {}, {}
for e, (_, lock) in EVENTS.items():
    for k, ch in enumerate(CH_NAMES):
        for meas, X in [('total', POW[e][:, k]), ('induced', IND[e][:, k])]:
            M = X - X.mean(-1, keepdims=True)
            r = cluster_test(M, tail=0)
            mod8[e, meas, ch] = r
            clu8 += cluster_rows(r, measure=f'{meas}_dB', test=f'{e}: modulation (minus epoch mean)', channel=ch)
            win8.append(dict(measure=f'{meas}_dB', test=f'{e}: window minus epoch mean', channel=ch,
                             window_s=STAT_WIN[lock], **paired(win_mean(M, lock))))
        win8.append(dict(measure='evoked_%', test=f'{e}: evoked fraction', channel=ch, window_s=STAT_WIN[lock],
                         **paired(win_mean(EVF[e][:, k], lock))))
for a, b in CONTRASTS:
    lock = EVENTS[a][1]
    for k, ch in enumerate(CH_NAMES):
        D = IND[a][:, k] - IND[b][:, k]
        r = cluster_test(D, tail=0)
        con8[a, b, ch] = r
        clu8 += cluster_rows(r, measure='induced_dB', test=f'{a} - {b}', channel=ch)
        win8.append(dict(measure='induced_dB', test=f'{a} - {b}', channel=ch, window_s=STAT_WIN[lock],
                         **paired(win_mean(D, lock))))
for k, ch in enumerate(CH_NAMES):
    D = ZIND['out'][:, k] - ZIND['in'][:, k]
    r = cluster_test(D, tail=0)
    clu8 += cluster_rows(r, measure='induced_dB', test='out - in (city_correct)', channel=ch)
    win8.append(dict(measure='induced_dB', test='out - in (city_correct)', channel=ch, window_s=STAT_WIN['stim'],
                     **paired(win_mean(D, 'stim'))))
clu8, win8 = pd.DataFrame(clu8), pd.DataFrame(win8)
clu8.to_csv(os.path.join(OUT_DIR, 'a8_induced_clusters.csv'), index=False)
win8.to_csv(os.path.join(OUT_DIR, 'a8_induced_window_tests.csv'), index=False)
print(clu8[clu8.p_cluster < 0.05].round(3).to_string(index=False))
print(win8.round(3).to_string(index=False))


# %%
def induced_figure():
    fig, axes = plt.subplots(len(CH_NAMES), 2, figsize=(12, 3.4 * len(CH_NAMES)))
    for k, ch in enumerate(CH_NAMES):
        for j, lock in enumerate(['stim', 'resp']):
            ax = axes[k, j]
            evs = [e for e in EVENTS if EVENTS[e][1] == lock]
            for e in evs:
                m, se, n = mean_sem(IND[e][:, k])
                ax.fill_between(T_MS, m - se, m + se, color=COL[e], alpha=0.2, lw=0)
                ax.plot(T_MS, m, color=COL[e], label=f'{EVENTS[e][0]}, evoked removed (n = {n})')
                ax.plot(T_MS, np.nanmean(POW[e][:, k], 0), color=COL[e], lw=1, ls='--')
            ax.axvline(0, color=INK2, lw=0.8)
            if lock == 'stim':
                for s in (-SOA * 1e3, SOA * 1e3):
                    ax.axvline(s, color=INK2, lw=0.6, ls=':')
            bars = [(f'{short(e)} mod.', COL[e], sig_masks(mod8[e, 'induced', ch])) for e in evs]
            bars += [(f'{short(a)} − {short(b)}', INK2, sig_masks(con8[a, b, ch])) for a, b in CONTRASTS
                     if a in evs]
            add_cluster_bars(ax, bars)
            ax.set_title(f"{ch.upper()} · {'stimulus' if lock == 'stim' else 'response'}-locked")
            ax.set_ylabel('power (dB re 1 µV²)')
            if k == len(CH_NAMES) - 1:
                ax.set_xlabel(f"time from {'onset' if lock == 'stim' else 'button press'} (ms)")
            if k == 0:
                ax.legend(frameon=False, fontsize=7.5, loc='upper right')
    fig.suptitle(f'Theta ({band_tag}) power with each subject’s evoked response removed (solid) vs total (dashed)',
                 x=0.06, ha='left', fontsize=12, fontweight='bold', color=INK)
    fig.text(0.06, 0.005, 'Solid: induced power ±1 SEM across subjects; dashed: total power (analysis 2). Bars: '
             '"mod." = induced power differs from its own epoch mean (time-locked modulation); "a − b" = event '
             f'contrast on induced power. Cluster permutation p < 0.05, {N_PERM} permutations, corrected over time '
             'only.', fontsize=8, color=INK2, wrap=True)
    fig.tight_layout(rect=(0.03, 0.02, 1, 0.97))
    fig.savefig(os.path.join(OUT_DIR, 'fig8_induced_power.png'), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(len(CH_NAMES), 2, figsize=(12, 2.6 * len(CH_NAMES)), sharey=True)
    for k, ch in enumerate(CH_NAMES):
        for j, lock in enumerate(['stim', 'resp']):
            ax = axes[k, j]
            for e in [e for e in EVENTS if EVENTS[e][1] == lock]:
                m, se, n = mean_sem(EVF[e][:, k])
                ax.fill_between(T_MS, m - se, m + se, color=COL[e], alpha=0.2, lw=0)
                ax.plot(T_MS, m, color=COL[e], label=f'{EVENTS[e][0]} (n = {n})')
            ax.axvline(0, color=INK2, lw=0.8); ax.axhline(0, color=INK2, lw=0.8)
            ax.set_title(f"{ch.upper()} · {'stimulus' if lock == 'stim' else 'response'}-locked")
            ax.set_ylabel('evoked / total (%)')
            if k == len(CH_NAMES) - 1:
                ax.set_xlabel(f"time from {'onset' if lock == 'stim' else 'button press'} (ms)")
            if k == 0:
                ax.legend(frameon=False, fontsize=7.5, loc='upper right')
    fig.suptitle(f'Share of theta ({band_tag}) power that is the evoked response', x=0.06, ha='left', fontsize=12,
                 fontweight='bold', color=INK)
    fig.text(0.06, 0.005, 'Unbiased evoked power (|mean analytic signal|² minus its noise floor) / total power, per '
             'subject; mean ±1 SEM across subjects. 0 = no evoked theta.', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0.03, 0.015, 1, 0.97))
    fig.savefig(os.path.join(OUT_DIR, 'fig8b_evoked_fraction.png'), dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)


induced_figure()
print('saved fig8_induced_power.png, fig8b_evoked_fraction.png')


# %%
def bandpassed_average_figure():
    """Trial average of the theta band-passed EEG (real part of the mean analytic signal), mean ± SEM across subjects."""
    BP = {e: np.full((len(SUBJECTS), len(CH_NAMES), len(TIMES)), np.nan) for e in EVENTS}
    for e in EVENTS:
        for i, s in enumerate(SUBJECTS):
            a = ACC[s].get(e)
            for k in range(len(CH_NAMES)):
                if a is not None and a['n'][k] >= MIN_TRIALS:
                    BP[e][i, k] = (a['Z'][k] / a['n'][k]).real
    with plt.rc_context({'font.size': 12, 'axes.titlesize': 13}):
        fig, axes = plt.subplots(len(CH_NAMES), 2, figsize=(13, 11), sharex=True, sharey=True)
        for k, ch in enumerate(CH_NAMES):
            for j, lock in enumerate(['stim', 'resp']):
                ax = axes[k, j]
                for e in [e for e in EVENTS if EVENTS[e][1] == lock]:
                    m, se, n = mean_sem(BP[e][:, k])
                    ax.fill_between(T_MS, m - se, m + se, color=COL[e], alpha=0.2, lw=0)
                    ax.plot(T_MS, m, color=COL[e], label=EVENTS[e][0])
                    print(f'{ch} {e}: n = {n}, largest |average| {np.abs(m).max():.2f} µV at '
                          f'{T_MS[np.abs(m).argmax()]:.0f} ms')
                ax.axvline(0, color=INK2, lw=0.8); ax.axhline(0, color=INK2, lw=0.8)
                ax.set_title(f"{ch.upper()} · {'image onset' if lock == 'stim' else 'button press'}")
                if j == 0:
                    ax.set_ylabel('µV')
                if k == len(CH_NAMES) - 1:
                    ax.set_xlabel(f"time from {'image onset' if lock == 'stim' else 'button press'} (ms)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, ncol=3, loc='upper left',
                   bbox_to_anchor=(0.06, 0.965))
        fig.suptitle(f'Trial average of the band-passed ({band_tag}) EEG', x=0.07, y=0.99, ha='left', fontsize=15,
                     fontweight='bold', color=INK)
        fig.text(0.07, 0.008, 'Line: trials averaged within each subject, then across subjects. Shading: ±1 SEM across '
                 'subjects.', fontsize=11, color=INK2)
        fig.tight_layout(rect=(0.02, 0.03, 1, 0.94))
        fig.savefig(os.path.join(OUT_DIR, 'fig8c_bandpassed_average.png'), dpi=150, facecolor='white')
        plt.close(fig)


bandpassed_average_figure()


# %% [markdown]
# ## 15. Analysis 9: is the mountain theta increase the P300?
# mnt_correct vs city_correct, onset-locked, epochs −0.8 to 1.2 s (the P300 peaks late because images fade in over
# 0.8 s; from 0.8 s on the next image is fading in). Trial rejection as elsewhere (±0.8 s window).
# * ERP: broadband average, baseline `P3_BASE`. Band-passed ERP: the same average after the theta filter.
# * *Share of the increase*: evoked (bias-corrected) mnt − city theta power / total mnt − city theta power, µV², in
#   `P3_THETA_WIN`: how much of the increase a wave with fixed timing explains.
# * *Latency*: per subject, peak time of the mnt − city ERP and of the mnt − city theta power.
# * *Single trials*: P300 amplitude from the < 2.5 Hz EEG (stop band from 3 Hz, so no overlap with theta) vs theta
#   power, Spearman within subject and condition.
# * *Jitter*: subtracting an average (analysis 8) misses a wave whose latency varies over trials. Trials are re-aligned
#   to their own slow-wave peak, and the evoked share of theta power is compared with onset alignment and with shuffled
#   latencies. Single-trial latencies are noisy, so this is a lower bound.
# Outputs: `fig9_theta_vs_P300.png`, `a9_theta_vs_P300.csv`.

# %%
P3_EVENTS = ['city_correct', 'mnt_correct']
P3_OFFS = np.arange(-400, 601)                     # samples at FS_REF: -0.8 to 1.2 s
P3_T = P3_OFFS / FS_REF * 1e3
P3_BASE, P3_AMP_WIN, P3_THETA_WIN, P3_LAT_WIN = (-100, 0), (600, 1000), (400, 800), (500, 1000)   # ms


def p3_w(win):
    return (P3_T >= win[0]) & (P3_T <= win[1])


def p3_trials():
    """{(subject, event, channel): [broadband, analytic theta, slow (< 2.5 Hz)]}, clean trials pooled over runs."""
    D = {}
    for f in sorted(glob.glob(os.path.join(data_save_path, 'sub-*', 'preprocessed_EEG_and_events',
                                           'sub-*_task-gradCPT_run-*_preproc_eeg.fif'))):
        ev_path = f.replace('_preproc_eeg.fif', '_events.tsv')
        if not os.path.exists(ev_path):
            continue
        ev = pd.read_csv(ev_path, sep='\t')
        raw = mne.io.read_raw_fif(f, preload=True)
        assert raw.info['sfreq'] == FS_REF
        chs = [c for c in CH_NAMES if c in raw.ch_names]
        x = raw.get_data(picks=chs) * 1e6
        A = theta_analytic(x, FS_REF)
        slow = mne.filter.filter_data(x, FS_REF, None, 2.5, h_trans_bandwidth=0.5, verbose=False)
        cond = label_trials(ev)[0]
        for e in P3_EVENTS:
            c = np.round(ev.onset.values[cond == e] * FS_REF).astype(int)
            c = c[(c + P3_OFFS[0] >= 0) & (c + P3_OFFS[-1] < x.shape[1])]
            idx = c[:, None] + P3_OFFS
            for k, ch in enumerate(chs):
                X = x[k][idx]
                ok = np.ptp(X[:, P3_T <= 800], axis=1) <= REJECT_PTP_UV
                D.setdefault((os.path.basename(f).split('_')[0], e, ch), []).append(
                    (X[ok].astype(np.float32), A[k][idx][ok].astype(np.complex64), slow[k][idx][ok].astype(np.float32)))
    return {k: [np.concatenate(z) for z in zip(*v)] for k, v in D.items()}


def evoked_power(Z):
    """Bias-corrected power of the mean of analytic trials Z (n_tr, n_t)."""
    n = len(Z)
    return (np.abs(Z.sum(0)) ** 2 - (np.abs(Z) ** 2).sum(0)) / (n * (n - 1))


P3D = p3_trials()
P3, p3_rows, rng9 = {}, [], np.random.default_rng(SEED)
for ch in CH_NAMES:
    ss = [s for s in SUBJECTS if all(len(P3D.get((s, e, ch), [[]])[0]) >= MIN_TRIALS for e in P3_EVENTS)]
    G = {}
    for e in P3_EVENTS:
        erp = np.array([P3D[s, e, ch][0].mean(0) for s in ss])
        G[e] = dict(erp=erp - erp[:, p3_w(P3_BASE)].mean(1, keepdims=True),
                    bp=np.array([P3D[s, e, ch][1].real.mean(0) for s in ss]),
                    pow=np.array([(np.abs(P3D[s, e, ch][1]) ** 2).mean(0) for s in ss]),
                    evk=np.array([evoked_power(P3D[s, e, ch][1]) for s in ss]))
    m, c = G['mnt_correct'], G['city_correct']
    dB = 10 * np.log10(m['pow'] / c['pow'])
    P3[ch] = dict(G=G, n=len(ss), clu_erp=cluster_test((m['erp'] - c['erp'])[:, ::IMG_DECIM], 0),
                  clu_pow=cluster_test(dB[:, ::IMG_DECIM], 0))
    wt, wl = p3_w(P3_THETA_WIN), p3_w((300, 1100))
    tot, evk = (m['pow'] - c['pow'])[:, wt].mean(), (m['evk'] - c['evk'])[:, wt].mean()
    lat_p3 = P3_T[wl][(m['erp'] - c['erp'])[:, wl].argmax(1)]
    lat_th = P3_T[wl][dB[:, wl].argmax(1)]
    row = dict(channel=ch, n_subj=len(ss), P300_uV=m['erp'].mean(0).max(), P300_ms=P3_T[m['erp'].mean(0).argmax()],
               theta_peak_dB=dB.mean(0).max(), theta_peak_ms=P3_T[dB.mean(0).argmax()],
               bp_erp_peak_uV=np.abs(m['bp'].mean(0)).max(), increase_uV2=tot, evoked_share_of_increase_pct=100 * evk / tot,
               lat_P300_subj=lat_p3.mean(), lat_theta_subj=lat_th.mean(), lat_diff_p=stats.ttest_rel(lat_p3, lat_th).pvalue)
    row['lat_rho'], row['lat_rho_p'] = stats.spearmanr(lat_p3, lat_th)
    r, al = [], []
    for s in ss:
        _, A, S = P3D[s, 'mnt_correct', ch]
        if len(A) < 20:
            continue
        amp = S[:, p3_w(P3_AMP_WIN)].mean(1) - S[:, p3_w(P3_BASE)].mean(1)
        r.append(np.arctanh(stats.spearmanr(amp, np.log(np.abs(A[:, wt]) ** 2).mean(1))[0]))
        q = np.where(p3_w(P3_LAT_WIN))[0]
        j = S[:, q].argmax(1)
        inn = (j > 0) & (j < len(q) - 1)              # a real peak, not the window edge
        if inn.sum() < 15:
            continue
        L, B, d = q[j[inn]], A[inn], np.arange(-125, 51)   # -250 to +100 ms around the slow peak
        ix = np.arange(len(B))[:, None]

        def share(lat):
            Z = B[ix, lat[:, None] + d]
            return 100 * evoked_power(Z).mean() / (np.abs(Z) ** 2).mean()
        al.append((share(L), share(np.full(len(L), int(np.median(L)))),
                   np.mean([share(rng9.permutation(L)) for _ in range(200)])))
    r, al = np.array(r), np.array(al)
    row.update(trial_r=np.tanh(r.mean()), trial_r_p=stats.ttest_1samp(r, 0).pvalue, share_aligned_pct=al[:, 0].mean(),
               share_onset_pct=al[:, 1].mean(), share_shuffled_pct=al[:, 2].mean(),
               aligned_vs_onset_p=stats.ttest_rel(al[:, 0], al[:, 1]).pvalue)
    p3_rows.append(row)
p3_df = pd.DataFrame(p3_rows)
p3_df.to_csv(os.path.join(OUT_DIR, 'a9_theta_vs_P300.csv'), index=False)
print(p3_df.round(3).T.to_string())


# %%
def p300_figure(chs=('cz', 'pz')):
    v = (P3_T >= -200) & (P3_T <= 1000)
    with plt.rc_context({'font.size': 12, 'axes.titlesize': 13}):
        fig, axes = plt.subplots(3, len(chs), figsize=(10, 6.6), sharex=True, sharey='row')
        for j, ch in enumerate(chs):
            G, row = P3[ch]['G'], p3_df[p3_df.channel == ch].iloc[0]
            for i, (key, yl) in enumerate([('erp', 'ERP (µV)'), ('bp', f'{band_tag}\nERP (µV)'),
                                           ('pow', 'theta power\n(dB)')]):
                ax = axes[i, j]
                for e, lab in zip(P3_EVENTS, ['city, press', 'mountain, withhold']):
                    X = G[e][key] if key != 'pow' else 10 * np.log10(G[e][key])
                    m, se, n = mean_sem(X)
                    ax.fill_between(P3_T[v], (m - se)[v], (m + se)[v], color=COL[e], alpha=0.2, lw=0)
                    ax.plot(P3_T[v], m[v], color=COL[e], label=lab)
                ax.axvline(0, color=INK2, lw=0.8)
                ax.axvline(row.theta_peak_ms, color=INK, lw=1.2, ls='--')
                ax.axvline(row.P300_ms, color=INK, lw=1.2, ls=':')
                if j == 0:
                    ax.set_ylabel(yl)
            axes[0, j].set_title(f'{ch.upper()} (n = {P3[ch]["n"]})')
            axes[-1, j].set_xlabel('time from image onset (ms)')
            axes[0, j].set_ylim(-5, 10.5)
            axes[1, j].set_ylim(-5, 5)
            axes[0, j].text(row.theta_peak_ms - 10, 10, 'theta\npeak', ha='right', va='top', fontsize=11, color=INK)
            axes[0, j].text(row.P300_ms + 10, 10, 'P300\npeak', ha='left', va='top', fontsize=11, color=INK)
        axes[0, 0].legend(frameon=False, fontsize=11, loc='upper left', borderaxespad=0)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, 'fig9_theta_vs_P300.png'), dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)


p300_figure()
print('saved fig9_theta_vs_P300.png')
