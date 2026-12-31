"""Check the resampling units and exclusions for the 196-city application."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from scripts.capitals import _plan_a_stats as stats
from scripts.capitals._plan_a_sampling import fit_bins, spatial_diagnostics, stratify


def test_null_keeps_fold_class_counts_and_rare_classes():
    folds = np.repeat(np.arange(5), 10)
    y = np.arange(len(folds)) % 6
    y[[1,31,41]] = 6
    perm = stats.shuffle_within_folds(y, folds, 1)
    assert not np.array_equal(perm, y)
    for _,te in stats.folds_of(folds):
        np.testing.assert_array_equal(np.sort(y[te]),np.sort(perm[te]))
        assert np.isclose(stats.macro(y[te],perm[te]),f1_score(
            y[te],perm[te],labels=range(7),average="macro",zero_division=0))
    np.testing.assert_allclose(stats.holm([.22,.01,.015]),[.22,.03,.03])


def test_paired_city_bootstrap_does_not_resample_each_method_separately():
    names = np.arange(35)
    labels = np.array(list("ABCDEFG"))
    frame = pd.DataFrame(dict(capital=names,true=labels[names%7],predicted=labels[(names//2)%7]))
    frames = [frame.assign(method=m,seed=s).sample(frac=1,random_state=s)
              for m,s in [("baseline",1),("ssl",42),("ssl",43),("ssl",44)]]
    dist = stats.paired_intervals(pd.concat(frames),labels,50)
    assert np.std(dist["ssl"]) > 0
    np.testing.assert_allclose(dist["ssl"],dist["baseline"])


def test_count_and_held_out_rows_cannot_move_vocabulary(tmp_path):
    rng = np.random.default_rng(14)
    values = rng.normal(size=(400,7))
    ids = np.arange(400).reshape(4,100)
    train = np.array([0,1,2])
    changed = values.copy()
    changed[ids[3]] += 10
    changed[ids[train,50:]] += 8
    with threadpool_limits(limits=1):
        for i,x in enumerate([values,changed]):
            fit_bins(x,ids,train,50,True,1,tmp_path/f"{i}.npz")
    with np.load(tmp_path/"0.npz") as a, np.load(tmp_path/"1.npz") as b:
        for key in ("centers","fit","mean","scale"):
            np.testing.assert_array_equal(a[key],b[key])
        assert not np.array_equal(a["bins"][3],b["bins"][3])


def test_quadrants_redistribute_without_replacement():
    q = np.repeat([0,1,3],[1,20,15])
    order = np.random.default_rng(10).permutation(len(q))
    ids = stratify(order,q)
    np.testing.assert_array_equal(np.sort(ids),np.arange(len(q)))
    np.testing.assert_array_equal(np.bincount(q[ids[:11]]),[1,5,0,5])


def test_spatial_comparisons_use_matched_cities_and_budget():
    x = np.arange(10)
    table = pd.DataFrame(dict(capital=x, outside_meta6=x==0, inferred5=10-(x==1), n=10,
                              nonpilot=x<9))
    frame = pd.DataFrame(dict(capital=x, true=x%7, fold=x%5, method="classic", seed="baseline",
                              repeat=0, budget=1500, predicted=x%7))
    frames = [frame.assign(scenario=s) for s in ["center_ref","width_ref","count"]]
    frames.append(frame.assign(scenario="count",budget=500,predicted=6))
    frames.extend(frame.assign(scenario=s,predicted=(x+1)%7) for s in ["center_meta","width_5"])
    frames.append(frame.iloc[:9].assign(scenario="nonpilot"))
    result = spatial_diagnostics(pd.concat(frames),table)
    assert result.n_cities.tolist()==[1,1,9]
    assert result.lost.tolist()==[1,1,0]
    assert result.mean_delta.iloc[-1]==0
