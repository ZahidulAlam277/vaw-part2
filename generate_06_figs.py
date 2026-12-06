import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)
df = pd.read_csv('data/processed/model_table.csv')
fs = json.load(open('data/processed/feature_set.json'))
GROUPS = {}
for f, g in fs['groups'].items():
    if f in fs['pruned']:
        GROUPS.setdefault(g, []).append(f)
for g in GROUPS: GROUPS[g].sort()
FEATS = [c for g in ['E', 'R', 'P', 'J'] if g in GROUPS for c in GROUPS[g]]
df = pd.concat([df, pd.get_dummies(df['Region'], prefix='reg', drop_first=True)], axis=1)
REG = [c for c in df.columns if c.startswith('reg_')]
y = df['log_rape_rate'].values

FIXED_RF = {'n_estimators': 500, 'max_depth': 3, 'min_samples_leaf': 3, 'max_features': 0.5}
SEED = 42
N_REPEATS = 50

def make_model(kind, params=None):
    p = dict(params or {})
    if kind == 'rf':
        p = {**FIXED_RF, **p}
        m = RandomForestRegressor(random_state=SEED, n_jobs=1, **p)
    elif kind == 'ridge':
        from sklearn.linear_model import RidgeCV
        m = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
    elif kind == 'enet':
        from sklearn.linear_model import ElasticNetCV
        m = ElasticNetCV(alphas=[0.001, 0.01, 0.1, 1.0, 10.0], max_iter=20000, random_state=SEED)
    elif kind == 'dummy':
        from sklearn.dummy import DummyRegressor
        m = DummyRegressor(strategy='mean')
    return Pipeline([('sc', StandardScaler()), ('imp', KNNImputer(n_neighbors=5)), ('m', m)])

sets = {
    'E': GROUPS['E'], 'R': GROUPS['R'], 'P': GROUPS['P'], 'J': GROUPS['J'],
    'cultural': GROUPS['R'] + GROUPS['P'] + GROUPS['J'],
    'combined': FEATS,
    'E+Region': GROUPS['E'] + REG,
    'Region-only': REG,
    'cultural+Region': GROUPS['R'] + GROUPS['P'] + GROUPS['J'] + REG,
}

def repeated_oof_r2(kind, X, y, params=None, n_repeats=N_REPEATS, seed=SEED, n_splits=5):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    r2s, rmses, maes = [], [], []
    oof_sum = np.zeros_like(y)
    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.empty_like(y)
        for tr, te in kf.split(X):
            m = make_model(kind, params)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
        oof_sum += oof
        r2s.append(r2_score(y, oof))
        rmses.append(np.sqrt(mean_squared_error(y, oof)))
        maes.append(mean_absolute_error(y, oof))
    return {'r2': np.array(r2s), 'rmse': np.array(rmses), 'mae': np.array(maes), 'oof': oof_sum / n_repeats}

res_hyp = {}
for name, cols in sets.items():
    print(f'Processing {name}...', end=' ', flush=True)
    X = df[cols].values
    res = repeated_oof_r2('rf', X, y, FIXED_RF)
    res_hyp[name] = res
    print(f'mean R2 = {res["r2"].mean():.3f}')

# 06_hypothesis_test.png
names = [n for n in sets if n != 'Region-only']
means = [res_hyp[n]['r2'].mean() for n in names]
sds = [res_hyp[n]['r2'].std() for n in names]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(names, means, yerr=sds, capsize=4, color=plt.get_cmap('tab10')(np.linspace(0, 1, len(names))))
ax.axhline(0, color='k', lw=0.8)
ax.set_ylabel('out-of-fold R2'); ax.set_title('Economic vs cultural vs combined (FIXED_RF)')
plt.xticks(rotation=20, ha='right')
fig.savefig('figures/06_hypothesis_test.png', dpi=150, bbox_inches='tight')
plt.close()
print('Generated 06_hypothesis_test.png')

# 06_model_comparison.png
print('Computing model comparison...')
rows = []
oofs = {}
for kind, label, params in [
    ('dummy', 'dummy_mean', None),
    ('ridge', 'ridge_cv', None),
    ('enet', 'elasticnet_cv', None),
    ('ridge', 'region_only_ridge', None),
]:
    res = repeated_oof_r2(kind, df[FEATS].values if label != 'region_only_ridge' else df[REG].values, y, params)
    oofs[label] = res['oof']
    ybt, obt = np.expm1(y), np.expm1(res['oof'])
    rows.append({
        'model': label,
        'R2_mean': round(res['r2'].mean(), 3), 'R2_sd': round(res['r2'].std(), 3),
        'R2_p2.5': round(np.percentile(res['r2'], 2.5), 3),
        'R2_p97.5': round(np.percentile(res['r2'], 97.5), 3),
        'RMSE_log': round(res['rmse'].mean(), 3), 'MAE_log': round(res['mae'].mean(), 3),
        'MAE_bt': round(np.abs(ybt - obt).mean(), 1),
        'MedAE_bt': round(np.median(np.abs(ybt - obt)), 1),
        'n_repeats': len(res['r2']), 'params': json.dumps(params or {}),
    })
    print(f'{label}: R2 = {res["r2"].mean():.3f} +/- {res["r2"].std():.3f}')

# nested CV for RF and XGB
print('Computing nested CV...')
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor
RF_GRID = {'m__n_estimators': [100, 200, 500], 'm__max_depth': [2, 3, 4], 'm__min_samples_leaf': [1, 3, 5], 'm__max_features': [0.3, 0.5, 0.7]}
XGB_GRID = {'m__n_estimators': [100, 200], 'm__max_depth': [2, 3], 'm__learning_rate': [0.05, 0.2], 'm__reg_lambda': [1.0, 5.0], 'm__subsample': [0.8, 1.0]}

def make_nested(kind, params):
    p = dict(params or {})
    if kind == 'rf':
        p = {**FIXED_RF, **p}
        m = RandomForestRegressor(random_state=SEED, n_jobs=1, **p)
    elif kind == 'xgb':
        m = XGBRegressor(random_state=SEED, tree_method='hist', **p)
    return Pipeline([('sc', StandardScaler()), ('imp', KNNImputer(n_neighbors=5)), ('m', m)])

for kind, grid, label in [('rf', RF_GRID, 'rf_nested'), ('xgb', XGB_GRID, 'xgb_nested')]:
    n_repeats_nested = 10
    Xvals = df[FEATS].values
    scores, oof_sum = [], np.zeros_like(y)
    for r in range(n_repeats_nested):
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED + r)
        oof = np.empty_like(y)
        for tr, te in kf.split(Xvals):
            gs = GridSearchCV(make_nested(kind), grid, cv=3, scoring='r2', n_jobs=-1)
            gs.fit(Xvals[tr], y[tr])
            oof[te] = gs.best_estimator_.predict(Xvals[te])
        oof_sum += oof
        scores.append(r2_score(y, oof))
    res = {'r2': np.array(scores), 'oof': oof_sum / n_repeats_nested}
    oofs[label] = res['oof']
    ybt, obt = np.expm1(y), np.expm1(res['oof'])
    rows.append({
        'model': label,
        'R2_mean': round(res['r2'].mean(), 3), 'R2_sd': round(res['r2'].std(), 3),
        'R2_p2.5': round(np.percentile(res['r2'], 2.5), 3),
        'R2_p97.5': round(np.percentile(res['r2'], 97.5), 3),
        'RMSE_log': round(np.sqrt(((y - res['oof']) ** 2).mean()), 3),
        'MAE_log': round(np.abs(y - res['oof']).mean(), 3),
        'MAE_bt': round(np.abs(ybt - obt).mean(), 1),
        'MedAE_bt': round(np.median(np.abs(ybt - obt)), 1),
        'n_repeats': len(res['r2']), 'params': json.dumps({}),
    })
    print(f'{label}: R2 = {res["r2"].mean():.3f} +/- {res["r2"].std():.3f}')

cmp = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(9, 4.5))
colors = plt.get_cmap('tab10')(np.linspace(0, 1, len(cmp)))
ax.bar(cmp['model'], cmp['R2_mean'], yerr=cmp['R2_sd'], capsize=4, color=colors)
ax.axhline(0, color='k', lw=0.8)
ax.set_ylabel('out-of-fold R2 (log scale)')
ax.set_title(f'Model comparison ({N_REPEATS} repeats; nested models: {10} repeats)')
plt.xticks(rotation=20, ha='right')
fig.savefig('figures/06_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Generated 06_model_comparison.png')

# 06_permutation_test.png
print('Computing permutation test...')
obs = res_hyp['combined']['r2'].mean()
rng = np.random.default_rng(SEED)
perms = [rng.permutation(y) for _ in range(1000)]
Xall = df[FEATS].values

def perm_r2(perm):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.empty_like(perm)
    for tr, te in kf.split(Xall):
        m = make_model('rf', FIXED_RF)
        m.fit(Xall[tr], perm[tr])
        oof[te] = m.predict(Xall[te])
    return r2_score(perm, oof)

null_r2 = np.array(Parallel(n_jobs=-1)(delayed(perm_r2)(p) for p in perms))
k = int((null_r2 >= obs).sum())
p_perm = (k + 1) / (len(perms) + 1)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(null_r2, bins=30, color='#bbb')
ax.axvline(obs, color='#d65f5f', lw=2)
ax.set_title(f'Null R2 distribution, {len(perms)} permutations (p={p_perm:.4f})')
fig.savefig('figures/06_permutation_test.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'Generated 06_permutation_test.png, p={p_perm:.4f}')

print('All figures generated!')