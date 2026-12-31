"""City-level inference for fixed stratified folds. No building is a statistical replicate."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

K = 7
SEEDS = (42, 43, 44)


def macro(y, pred):
    cm = np.bincount(K*y + pred, minlength=K*K).reshape(K, K)
    return (2*cm.diagonal()/np.maximum(1, cm.sum(0)+cm.sum(1))).mean()


def scores(y, pred, folds):
    return np.array([macro(y[folds == f], pred[folds == f]) for f in range(5)])


def folds_of(folds):
    for f in range(5):
        yield np.flatnonzero(folds != f), np.flatnonzero(folds == f)


def shuffle_within_folds(y, folds, repeat):
    # Condition on the split's class counts, including two folds with no North America.
    rng = np.random.default_rng([20261230, repeat])
    shuffled = y.copy()
    for _, te in folds_of(folds):
        shuffled[te] = rng.permutation(y[te])
    return shuffled


def random_controls(y, folds, n):
    rng = np.random.default_rng(531)
    draws = {}
    for method in ('uniform', 'train_prior'):
        pred = np.empty((n, len(y)), dtype=int)
        for tr, te in folds_of(folds):
            prior = np.bincount(y[tr], minlength=K)/len(tr)
            pred[:, te] = rng.choice(K, (n, len(te)), p=prior if method == 'train_prior' else None)
        draws[method] = [scores(y, row, folds).mean() for row in pred]
    return pd.DataFrame(draws)


def design(x, tr, te):
    scaler = StandardScaler().fit(x[tr])
    return scaler.transform(x[tr]), scaler.transform(x[te])


def classify(pair, train_y):
    model = LogisticRegression(C=1., class_weight="balanced", max_iter=5000, random_state=0)
    return model.fit(pair[0], train_y).predict(pair[1])


def null_batch(start, stop, y, folds, designs):
    # All learned transformations in designs are label-free and already training-fold only.
    result = []
    with threadpool_limits(limits=1):
        for i in range(start, stop):
            shuffled = shuffle_within_folds(y, folds, i)
            row = {'repeat': i}
            for method, seeds in designs.items():
                values = []
                for pairs in seeds:
                    for (tr, te), pair in zip(folds_of(folds), pairs, strict=True):
                        pred = classify(pair, shuffled[tr])
                        values.append(macro(shuffled[te], pred))
                row[method] = np.mean(values)
            result.append(row)
    return result


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return adjusted


def paired_intervals(predictions, labels, repeats):
    """Conditional on the fitted models, resample whole cities jointly across all seeds."""
    y = predictions.groupby("capital").true.first().sort_index()
    actual = pd.Index(labels).get_indexer(y)
    if (actual < 0).any():
        raise ValueError("Unknown region")
    rng = np.random.default_rng(5543)
    w = np.zeros((repeats, len(y)))
    for c in range(K):
        idx = np.flatnonzero(actual == c)
        w[:,idx] = rng.multinomial(len(idx), np.ones(len(idx))/len(idx), size=repeats)
    # The first row reproduces the unresampled, pooled OOF statistic.
    weights = np.vstack([np.ones(len(y)), w])
    truth = np.eye(K)[actual]
    estimates = {}
    for (method,seed), group in predictions.groupby(["method","seed"]):
        g = group.set_index("capital",verify_integrity=True).sort_index()
        if not g.true.equals(y) or not g.predicted.isin(labels).all():
            raise ValueError(f"Unpaired predictions for {method} {seed}")
        pred = np.eye(K)[pd.Index(labels).get_indexer(g.predicted)]
        tp = weights @ (pred * truth)
        f1 = (2*tp / (weights @ (truth + pred))).mean(axis=1)
        estimates.setdefault(method,[]).append(f1)
    return {m:np.mean(v,axis=0) for m,v in estimates.items()}


def summarize(predictions, y, folds, names, labels, out):
    from itertools import product
    rows, class_rows, city_rows, by_fold = [], [], [], {}
    for (method, seed), pred in predictions.items():
        fs = scores(y, pred, folds)
        by_fold[method, seed] = fs
        rows.append(dict(method=method, seed=seed, mean_f1=fs.mean(), fold_sd=fs.std(ddof=1),
                         pooled_f1=macro(y, pred), **{f'fold_{i}': v for i,v in enumerate(fs)}))
        city_rows.append(pd.DataFrame(dict(method=method, seed=seed, capital=names, fold=folds,
                                           true=labels[y], predicted=labels[pred])))
        cm = np.bincount(K*y+pred, minlength=K*K).reshape(K,K)
        for i,j in product(range(K), repeat=2):
            class_rows.append(dict(method=method, seed=seed, true=labels[i], predicted=labels[j],
                                   count=cm[i,j], proportion=cm[i,j]/cm[i].sum()))
    df = pd.DataFrame(rows)
    df.to_csv(out/'per_seed.csv', index=False)
    pd.concat(city_rows).to_csv(out/'predictions.csv', index=False)
    cm = pd.DataFrame(class_rows)
    cm.to_csv(out/'confusion.csv', index=False)
    cm[cm.true == cm.predicted].rename(columns={'proportion':'recall','count':'correct'}).to_csv(
        out/'recall.csv', index=False)
    summary = df.groupby('method').agg(mean_f1=('mean_f1','mean'), seed_sd=('mean_f1','std'),
                                        pooled_f1=('pooled_f1','mean'), n_runs=('seed','size'))
    summary['fold_sd'] = df.groupby('method')[[f'fold_{i}' for i in range(5)]].mean().std(axis=1)
    summary.to_csv(out/'summary.csv')
    comparisons = [('masked', 'unmasked'), ('joint','masked'), ('joint','unmasked')]
    contrasts = [(a+s,b+s) for a,b in comparisons for s in ('','_scale')]
    for model in ('unmasked','masked','joint'):
        contrasts.extend([(model+'_scale',model), (model+'_scale','scale_only'),
                          (model,'fourier'), (model+'_scale','fourier_scale')])
    results = []
    for a,b in contrasts:
        for seed in SEEDS:
            ref = (b,seed) if (b,seed) in predictions else (b,'baseline')
            diff = by_fold[a,seed] - by_fold[ref]
            results.append(dict(method=a, reference=b, seed=seed, delta=diff.mean(),
                                pooled_delta=macro(y,predictions[a,seed])-macro(y,predictions[ref]),
                                wins=int((diff>0).sum()), **{f'fold_{i}':v for i,v in enumerate(diff)}))
    effects = pd.DataFrame(results)
    effects.to_csv(out/'paired_effects.csv',index=False)
    effects.groupby(['method','reference']).agg(mean_delta=('delta','mean'), seed_sd=('delta','std'),
        positive_seeds=('delta',lambda x: (x>0).sum()), pooled_delta=('pooled_delta','mean')).to_csv(
            out/'contrasts.csv')
    return summary
