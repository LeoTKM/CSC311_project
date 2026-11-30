#!/usr/bin/env python3
"""HISTORICAL EXPLORATION: STACKING SCORES ARE INVALID.

The stacker training features include predictions from base models that saw the
outer held-out respondents. Do not use these scores as independent evaluation.
Nested grouped cross-fitting is required before drawing stacking conclusions.

MLP vs random forest: do they make different mistakes, and does combining them help?

Everything is scored on out-of-fold (OOF) predictions over train.csv only:
GroupKFold(5, shuffle) by respondent, fold seeds 311/312/313 (the forest team's 15 folds).
Inside every fold, the team's SurveyPreprocessor is refitted on the fold's training rows.
val.csv / test.csv are not read here.

Models (exactly the selected configurations):
  MLP     MLP_training/config.yaml `final_model` (208 -> 128 ReLU -> 3, 75 epochs), scaled inputs
  Forest  forest_final_v1: 300 trees, max_depth 6, min_samples_leaf 3, max_features log2,
          random_state 311, unscaled inputs (as in train/random_forest/features.py)

Combiners, all evaluated without peeking at the fold they predict:
  average_w     w * P_mlp + (1 - w) * P_forest, w in 0, 0.1, ..., 1
  stack_probs   logistic regression on the 6 OOF probabilities
  stack_full    logistic regression on the 6 OOF probabilities + the 208 input features
                (the "outputs + inputs -> 3 classes" idea)
The stackers are trained on the other four folds' OOF rows and scored on the fifth.

Outputs: ensemble/out/oof_probs.csv, oof_summary.csv, error_overlap.csv, summary.json
Usage (repository root): python ensemble/compare_oof.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'MLP_training'))
import mlp_common as C  # noqa: E402  (team preprocessing + MLP)

CLASSES = ['Soccer', 'Baseball', 'Basketball']
FOLD_SEEDS = (311, 312, 313)
FOREST = dict(n_estimators=300, criterion='gini', bootstrap=True, class_weight=None,
              max_depth=6, min_samples_leaf=3, max_features='log2', n_jobs=1, random_state=311)
WEIGHTS = np.round(np.linspace(0, 1, 11), 1)
OUT = ROOT / 'ensemble' / 'out'


def forest_proba(model, X):
    """Labels are fitted as integers in CLASSES order (0=Soccer, 1=Baseball, 2=Basketball).
    Map columns by class value so the order never depends on sklearn's sorting."""
    order = [list(model.classes_).index(i) for i in range(len(CLASSES))]
    return model.predict_proba(X)[:, order]


def metrics(y, P):
    P = P / P.sum(1, keepdims=True)      # float32 rounding: make rows sum to exactly 1
    pred = P.argmax(1)
    return {'accuracy': accuracy_score(y, pred),
            'macro_f1': f1_score(y, pred, average='macro'),
            'log_loss': log_loss(y, np.clip(P, 1e-12, 1), labels=[0, 1, 2])}


def main():
    cfg = C.load_config(ROOT / 'MLP_training' / 'config.yaml')
    hp = {k: cfg['final_model'][k] for k in
          ['hidden_layers', 'dropout', 'learning_rate', 'batch_size', 'optimizer', 'weight_decay', 'epochs']}
    device = C.get_device('cpu')
    train = C.read_split('data/splits/train.csv')
    y = C.encode_labels(train.label, CLASSES)
    groups = train.id.to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)

    records, rows = [], []
    start = time.time()
    for fold_seed in FOLD_SEEDS:
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=fold_seed)
        P_mlp = np.zeros((len(y), 3)); P_rf = np.zeros((len(y), 3))
        fold_of = np.zeros(len(y), dtype=int)
        X_scaled_all = {}      # fold -> (train idx, held idx, scaled X for both) for stack_full
        for k, (tr, ho) in enumerate(gkf.split(train, y, groups)):
            assert set(groups[tr]).isdisjoint(groups[ho])
            fit_raw = train.iloc[tr].reset_index(drop=True)
            ho_raw = train.iloc[ho].reset_index(drop=True)
            pre = C.SurveyPreprocessor().fit(fit_raw)
            Xs_tr, Xs_ho = pre.transform(fit_raw).astype(np.float32), pre.transform(ho_raw).astype(np.float32)
            Xu_tr, Xu_ho = pre.transform(fit_raw, scaled=False), pre.transform(ho_raw, scaled=False)

            mlp, _ = C.train_model(Xs_tr, y[tr], hp, int(hp['epochs']), 311, device)
            import torch
            P_mlp[ho] = mlp.predict_proba(torch.as_tensor(Xs_ho)).numpy()
            rf = RandomForestClassifier(**FOREST).fit(Xu_tr, y[tr])
            P_rf[ho] = forest_proba(rf, Xu_ho)
            fold_of[ho] = k
            X_scaled_all[k] = (tr, ho, Xs_tr, Xs_ho)
        print(f'[fold seed {fold_seed}] done, {time.time() - start:.0f}s')

        # ---- fixed-weight averages
        for w in WEIGHTS:
            P = w * P_mlp + (1 - w) * P_rf
            records.append({'fold_seed': fold_seed, 'method': f'average_w{w:.1f}', **metrics(y, P)})

        # ---- stacking, trained on the other folds' OOF rows
        P_sp = np.zeros_like(P_mlp); P_sf = np.zeros_like(P_mlp)
        Z = np.hstack([P_mlp, P_rf])
        for k, (tr, ho, Xs_tr, Xs_ho) in X_scaled_all.items():
            lr = LogisticRegression(C=1.0, max_iter=5000).fit(Z[tr], y[tr])
            P_sp[ho] = lr.predict_proba(Z[ho])
            lr2 = LogisticRegression(C=1.0, max_iter=5000).fit(np.hstack([Z[tr], Xs_tr]), y[tr])
            P_sf[ho] = lr2.predict_proba(np.hstack([Z[ho], Xs_ho]))
        records.append({'fold_seed': fold_seed, 'method': 'stack_probs', **metrics(y, P_sp)})
        records.append({'fold_seed': fold_seed, 'method': 'stack_full', **metrics(y, P_sf)})

        for i in range(len(y)):
            rows.append({'fold_seed': fold_seed, 'row': i, 'id': groups[i], 'label': CLASSES[y[i]],
                         'fold': fold_of[i],
                         **{f'mlp_{c}': P_mlp[i, j] for j, c in enumerate(CLASSES)},
                         **{f'rf_{c}': P_rf[i, j] for j, c in enumerate(CLASSES)}})

    oof = pd.DataFrame(rows)
    oof.to_csv(OUT / 'oof_probs.csv', index=False)
    rec = pd.DataFrame(records)
    summary = (rec.groupby('method')[['accuracy', 'macro_f1', 'log_loss']]
               .agg(['mean', 'std']).round(4))
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.sort_values('accuracy_mean', ascending=False)
    summary.to_csv(OUT / 'oof_summary.csv')
    rec.to_csv(OUT / 'oof_records.csv', index=False)

    # ---- error overlap (pooled over the 3 fold seeds)
    yl = oof.label.map(CLASSES.index).to_numpy()
    pm = oof[[f'mlp_{c}' for c in CLASSES]].to_numpy().argmax(1)
    pr = oof[[f'rf_{c}' for c in CLASSES]].to_numpy().argmax(1)
    wm, wr = pm != yl, pr != yl
    overlap = {
        'rows_scored (606 x 3 seeds)': len(yl),
        'mlp_wrong': int(wm.sum()), 'forest_wrong': int(wr.sum()),
        'both_wrong': int((wm & wr).sum()),
        'only_mlp_wrong': int((wm & ~wr).sum()), 'only_forest_wrong': int((~wm & wr).sum()),
        'disagree': int((pm != pr).sum()),
        'oracle_accuracy (either right)': float(1 - (wm & wr).mean()),
        'jaccard_of_errors': float((wm & wr).sum() / max(1, (wm | wr).sum())),
    }
    for name, pred in [('mlp', pm), ('forest', pr)]:
        cm = pd.crosstab(pd.Series(yl).map(dict(enumerate(CLASSES))).rename('true'),
                         pd.Series(pred).map(dict(enumerate(CLASSES))).rename('pred'))
        cm.to_csv(OUT / f'oof_confusion_{name}.csv')
        print(f'\nOOF confusion, {name} (3 seeds pooled):\n{cm}')
    pd.Series(overlap).to_csv(OUT / 'error_overlap.csv', header=['value'])
    (OUT / 'summary.json').write_text(json.dumps(
        {'overlap': overlap, 'mlp_hyperparameters': hp, 'forest': FOREST,
         'fold_seeds': FOLD_SEEDS, 'methods': summary.reset_index().to_dict('records')}, indent=2, default=str))

    print('\nError overlap:'); print(pd.Series(overlap).to_string())
    print('\nOOF accuracy by method (mean +/- sd over 3 fold seeds):')
    print(summary.to_string())


if __name__ == '__main__':
    main()
