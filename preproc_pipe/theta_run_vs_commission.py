# %% [markdown]
# # Whole-run theta power vs commission error rate
#
# One value per run, no trial-level information: theta power of the whole task period vs the run's
# commission error rate.
#
# **Theta.** Preprocessed gradCPT EEG (`<subject>/preprocessed_EEG_and_events/*_preproc_eeg.fif`, the same files as
# `extract_EEG_trial_features.py`), cropped to the task period [first onset, last onset + 0.8 s]. Welch PSD
# (2 s Hann segments, 50 % overlap, median average so short artifacts do not dominate), 0.5 Hz bins.
# * `theta_abs`: log10 absolute 4-8 Hz power (bins 4.0-7.5 Hz, sum x df), µV²
# Channels marked bad in preprocessing are missing (NaN) in that run and skipped.
# * `theta_rel`: theta / total 1-30 Hz power (log10), checks whether an effect is theta-specific or broadband
#
# **Commission error rate.** Mountain trials with a button press (`response_code != 0`) / all mountain trials.
#
# **Statistics** (runs are nested in subjects, so three views):
# 1. *Pooled*: Spearman r over all runs (mixes between- and within-subject variation).
# 2. *Within subject*: repeated-measures correlation (Bakdash & Marusich 2017): both variables centred per subject,
#    Pearson r on the residuals, df = n_runs - n_subjects - 1. Asks: in a subject's run with more theta, are there more errors?
# 3. *Between subject*: Spearman r of subject means. Asks: do people with more theta make more errors?
#
# Outputs: `<data_save_path>/xSubj_results/theta_run_vs_commission/`.

# %%
import os
import sys
import glob
import numpy as np
import pandas as pd
import mne
from scipy import stats
from scipy.signal import welch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

code_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
sys.path.insert(0, code_dir)
from utils import data_save_path

OUT_DIR = os.path.join(data_save_path, 'xSubj_results', 'theta_run_vs_commission')
CH_NAMES = ['fz', 'cz', 'pz', 'oz']
THETA = (4.0, 8.0)
TOTAL = (1.0, 30.0)
WELCH_SEG = 2.0          # s
SOA = 0.8                # s, last trial length
MIN_MNT = 10             # mountain trials needed to compute an error rate

os.makedirs(OUT_DIR, exist_ok=True)
mne.set_log_level('ERROR')


# %%
def run_row(fif):
    subject = os.path.basename(fif).split('_')[0]
    run_id = int(os.path.basename(fif).split('run-')[1][:2])
    ev_path = fif.replace('_preproc_eeg.fif', '_events.tsv')
    if not os.path.exists(ev_path):
        return None
    ev = pd.read_csv(ev_path, sep='\t')
    mnt = ev[ev.trial_type == 'mnt']
    if len(mnt) < MIN_MNT:
        return None

    raw = mne.io.read_raw_fif(fif, preload=True)
    sfreq = raw.info['sfreq']
    chs = [c for c in CH_NAMES if c in raw.ch_names]
    t0, t1 = ev.onset.min(), ev.onset.max() + SOA
    s0, s1 = max(int(round(t0 * sfreq)), 0), min(int(round(t1 * sfreq)), raw.n_times)
    data = raw.get_data(picks=chs, start=s0, stop=s1) * 1e6
    nper = int(round(WELCH_SEG * sfreq))
    f, P = welch(data, fs=sfreq, nperseg=nper, noverlap=nper // 2, nfft=nper, window='hann',
                 average='median', axis=-1)
    df_ = f[1] - f[0]
    th = P[:, (f >= THETA[0]) & (f < THETA[1])].sum(1) * df_
    tot = P[:, (f >= TOTAL[0]) & (f < TOTAL[1])].sum(1) * df_

    row = dict(subject=subject, run=run_id, task_s=(s1 - s0) / sfreq,
               n_mnt=len(mnt), n_commission=int((mnt.response_code != 0).sum()),
               n_city=int((ev.trial_type == 'city').sum()),
               n_omission=int(((ev.trial_type == 'city') & (ev.response_code != 1)).sum()))  # city: 1 = press, -1 = omission
    row['commission_rate'] = row['n_commission'] / row['n_mnt']
    for c_i, ch in enumerate(chs):
        row[f'{ch}_theta_abs'] = np.log10(th[c_i])
        row[f'{ch}_theta_rel'] = np.log10(th[c_i] / tot[c_i])
    return row


fifs = sorted(glob.glob(os.path.join(data_save_path, 'sub-*', 'preprocessed_EEG_and_events',
                                     'sub-*_task-gradCPT_run-*_preproc_eeg.fif')))
rows = [r for r in (run_row(f) for f in fifs) if r is not None]
runs = pd.DataFrame(rows).sort_values(['subject', 'run']).reset_index(drop=True)
runs.to_csv(os.path.join(OUT_DIR, 'run_table.csv'), index=False)
print(f"{runs.subject.nunique()} subjects, {len(runs)} runs; commission rate median "
      f"{runs.commission_rate.median():.2f} (range {runs.commission_rate.min():.2f}-{runs.commission_rate.max():.2f})")


# %%
def rmcorr(d, x, y):
    """Repeated-measures correlation (subject-centred Pearson), only subjects with >= 2 runs."""
    d = d.dropna(subset=[x, y])
    d = d[d.groupby('subject')[x].transform('count') >= 2]
    xc = d[x] - d.groupby('subject')[x].transform('mean')
    yc = d[y] - d.groupby('subject')[y].transform('mean')
    r = np.corrcoef(xc, yc)[0, 1]
    dof = len(d) - d.subject.nunique() - 1
    t = r * np.sqrt(dof / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), dof), dof, d.subject.nunique()


feats = [c for c in runs.columns if c.endswith(('_theta_abs', '_theta_rel'))]
subj = runs.groupby('subject')[feats + ['commission_rate']].mean()
res = []
for x in feats:
    r_p, p_p = stats.spearmanr(runs[x], runs.commission_rate, nan_policy='omit')
    r_w, p_w, dof, n_w = rmcorr(runs, x, 'commission_rate')
    r_b, p_b = stats.spearmanr(subj[x], subj.commission_rate, nan_policy='omit')
    res.append(dict(feature=x, pooled_r=r_p, pooled_p=p_p, n_runs=int(runs[x].notna().sum()),
                    within_r=r_w, within_p=p_w, within_df=dof, within_n_subj=n_w,
                    between_r=r_b, between_p=p_b, n_subj=len(subj)))
res = pd.DataFrame(res)
res.to_csv(os.path.join(OUT_DIR, 'stats.csv'), index=False)
print(res.round(3).to_string(index=False))


# %%
def plot(feature, fname):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    subs = runs.subject.unique()
    cmap = plt.get_cmap('tab20')
    col = {s: cmap(i % 20) for i, s in enumerate(subs)}
    row = res.set_index('feature').loc[feature]
    ax = axes[0]
    for s in subs:
        d = runs[runs.subject == s]
        ax.scatter(d[feature], d.commission_rate, color=col[s], s=22)
    ax.set_title(f"pooled runs: Spearman r = {row.pooled_r:.2f}, p = {row.pooled_p:.3f}")
    ax = axes[1]
    for s in subs:
        d = runs[runs.subject == s]
        if len(d) < 2:
            continue
        ax.plot(d[feature] - d[feature].mean(), d.commission_rate - d.commission_rate.mean(),
                '-o', color=col[s], ms=4, lw=0.8)
    ax.axhline(0, color='0.7', lw=0.5); ax.axvline(0, color='0.7', lw=0.5)
    ax.set_title(f"within subject (centred): rmcorr r = {row.within_r:.2f}, p = {row.within_p:.3f}")
    ax = axes[2]
    ax.scatter(subj[feature], subj.commission_rate, color=[col[s] for s in subj.index], s=30)
    ax.set_title(f"subject means: Spearman r = {row.between_r:.2f}, p = {row.between_p:.3f}")
    for a in axes:
        a.set_xlabel(feature + (' (log10 µV²)' if feature.endswith('abs') else ' (log10 theta / 1-30 Hz)'))
        a.set_ylabel('commission error rate')
    axes[1].set_ylabel('commission error rate (centred)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)


for x in feats:
    plot(x, f'{x}_vs_commission.png')
print('saved to', OUT_DIR)


# %% [markdown]
# ## Summary figure
# Rows 1-2: Fz and Cz absolute theta in the three views; runs of one subject are joined by grey lines (pooled) or
# drawn centred on the subject mean (within). sub-747 (one run; bad tp9h, re-referenced to tp10h only on 2026-12-07) is flagged.
# Row 3: r with approximate 95 % CI (Fisher z; Spearman se = 1.06 / sqrt(n - 3), rmcorr se = 1 / sqrt(df - 1))
# for every channel and measure.

# %%
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
OUTLIER = 'sub-747'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})


def ci(r, n, se_scale=1.0, k=3):
    z, se = np.arctanh(r), se_scale / np.sqrt(n - k)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def fit_line(ax, x, y, color):
    ok = np.isfinite(x) & np.isfinite(y)
    b = np.polyfit(x[ok], y[ok], 1)
    xx = np.linspace(x[ok].min(), x[ok].max(), 50)
    ax.plot(xx, np.polyval(b, xx), color=color, lw=2, zorder=1)


fig = plt.figure(figsize=(13, 11.5))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.55, wspace=0.28)
st = res.set_index('feature')
for i, ch in enumerate(['fz', 'cz']):
    x = f'{ch}_theta_abs'
    row = st.loc[x]
    d = runs.dropna(subset=[x])
    is_out = d.subject == OUTLIER
    # pooled
    ax = fig.add_subplot(gs[i, 0])
    for s, g in d.groupby('subject'):
        g = g.sort_values(x)
        ax.plot(g[x], g.commission_rate, color='#bdbdbd', lw=0.8, zorder=1)
    ax.scatter(d.loc[~is_out, x], d.loc[~is_out, 'commission_rate'], s=36, color=BLUE,
               edgecolor='white', linewidth=1, zorder=3)
    ax.scatter(d.loc[is_out, x], d.loc[is_out, 'commission_rate'], s=48, color=ORANGE,
               edgecolor='white', linewidth=1, zorder=4)
    for _, o in d[is_out].iterrows():
        ax.annotate(OUTLIER, (o[x], o.commission_rate), xytext=(8, -3),
                    textcoords='offset points', ha='left', fontsize=8, color=INK2)
    ax.set_title(f'{ch.upper()} · all runs (n = {int(row.n_runs)})')
    ax.text(0.98, 0.97, f'Spearman r = {row.pooled_r:.2f}\np = {row.pooled_p:.3f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=8.5, color=INK)
    ax.set_ylabel('commission error rate')
    # within
    ax = fig.add_subplot(gs[i, 1])
    dd = d[d.groupby('subject')[x].transform('count') >= 2]
    xc = dd[x] - dd.groupby('subject')[x].transform('mean')
    yc = dd.commission_rate - dd.groupby('subject').commission_rate.transform('mean')
    for s in dd.subject.unique():
        m = (dd.subject == s).values
        o = np.argsort(xc.values[m])
        ax.plot(xc.values[m][o], yc.values[m][o], color='#bdbdbd', lw=0.8, zorder=1)
    ax.scatter(xc, yc, s=30, color=BLUE, edgecolor='white', linewidth=1, zorder=3)
    fit_line(ax, xc.values, yc.values, INK2)
    ax.axhline(0, color=GRID, lw=1, zorder=0); ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.set_title(f'{ch.upper()} · within subject ({int(row.within_n_subj)} subj.)')
    ax.text(0.98, 0.97, f'rmcorr r = {row.within_r:.2f}\np = {row.within_p:.3f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=8.5, color=INK)
    ax.set_ylabel('error rate − subject mean')
    # between
    ax = fig.add_subplot(gs[i, 2])
    sm = subj.dropna(subset=[x])
    o_m = sm.index == OUTLIER
    ax.scatter(sm.loc[~o_m, x], sm.loc[~o_m, 'commission_rate'], s=48, color=BLUE, edgecolor='white',
               linewidth=1, zorder=3)
    ax.scatter(sm.loc[o_m, x], sm.loc[o_m, 'commission_rate'], s=56, color=ORANGE, edgecolor='white',
               linewidth=1, zorder=4)
    for s, o in sm[o_m].iterrows():
        ax.annotate(s, (o[x], o.commission_rate), xytext=(8, -3), textcoords='offset points', ha='left',
                    fontsize=8, color=INK2)
    fit_line(ax, sm.loc[~o_m, x].values, sm.loc[~o_m, 'commission_rate'].values, INK2)
    r_wo, p_wo = stats.spearmanr(sm.loc[~o_m, x], sm.loc[~o_m, 'commission_rate'])
    ax.set_title(f'{ch.upper()} · subject means (n = {len(sm)})')
    ax.text(0.98, 0.97, f'Spearman r = {row.between_r:.2f}, p = {row.between_p:.2f}\n'
                        f'without {OUTLIER}: r = {r_wo:.2f}, p = {p_wo:.2f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=8.5, color=INK)
    ax.set_ylabel('commission error rate')
    for ax in fig.axes[-3:]:
        ax.set_xlabel(f'{ch.upper()} theta, log10 µV²' + (' − subject mean' if ax is fig.axes[-2] else ''))
        ax.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
        lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + 0.28 * (hi_ - lo_))  # headroom for the stats text

# forest plots
order = [f'{c}_theta_{k}' for k in ('abs', 'rel') for c in CH_NAMES]
labels = [f"{f.split('_')[0].upper()} {'absolute' if f.endswith('abs') else 'relative'}" for f in order]
views = [('pooled', 'All runs pooled', lambda r: ci(r.pooled_r, r.n_runs, 1.06)),
         ('within', 'Within subject', lambda r: ci(r.within_r, r.within_df + 2, 1.0)),
         ('between', 'Between subjects', lambda r: ci(r.between_r, r.n_subj, 1.06))]
yy = np.arange(len(order))[::-1].astype(float)
yy[4:] -= 0.6  # gap between absolute and relative
for j, (key, title, cif) in enumerate(views):
    ax = fig.add_subplot(gs[2, j])
    for y, f in zip(yy, order):
        r = st.loc[f]
        lo, hi = cif(r)
        p = r[f'{key}_p']
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle='round')
        ax.scatter(r[f'{key}_r'], y, s=56, color=BLUE if p < 0.05 else 'white', edgecolor=BLUE,
                   linewidth=2, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-0.85, 0.85)
    ax.set_yticks(yy); ax.set_yticklabels(labels if j == 0 else [])
    ax.tick_params(axis='y', length=0)
    ax.grid(True, axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title); ax.set_xlabel('r (95% CI)')
fig.text(0.125, 0.045, 'Filled dot = p < 0.05 (uncorrected). Relative = theta / 1-30 Hz power. '
         'Orange = sub-747 (1 run; left mastoid bad, referenced to the right mastoid only).',
         ha='left', fontsize=8.5, color=INK2)
fig.suptitle('Whole-run theta power vs commission error rate '
             f'({runs.subject.nunique()} subjects, {len(runs)} runs)', x=0.125, ha='left', y=0.95,
             fontsize=13, fontweight='bold', color=INK)
fig.savefig(os.path.join(OUT_DIR, 'summary_theta_vs_commission.png'), dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close(fig)
print('saved summary_theta_vs_commission.png')
