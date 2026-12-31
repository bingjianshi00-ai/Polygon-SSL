"""Paired city coverage and building-budget checks on the original cached sample."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from scripts.capitals import eval_capital_transfer as base
from scripts.capitals._plan_a_stats import K, folds_of, scores, macro

RAW = Path("data/capitals/capitals_buildings.parquet")
DOWNLOADER = Path("scripts/capitals/download_capitals_overture.py")
META = Path("data/capitals/capitals_meta.csv")
BUDGETS = (500, 1000, 1500, 2000)


def audit(data, out, smoke):
    tree = ast.parse(DOWNLOADER.read_text())
    pilot = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "CAPITALS")
    meta = pd.read_csv(META).set_index("capital")
    raw = pd.read_parquet(RAW, columns=["capital","geometry","region"])
    used = raw.iloc[data.buildings.source_index.values]
    np.testing.assert_array_equal(used.capital, data.buildings.capital)
    rows, checks = [], []
    for i, name in enumerate(data.cities.index):
        lo, hi = data.offsets[i:i+2]
        g = used.iloc[lo:hi]
        m = meta.loc[name]
        old = pilot.get(name)
        if g.region.nunique() != 1:
            raise ValueError(f"Mixed cache provenance: {name}")
        use_old = bool(old and g.region.iloc[0] == old[4] and old[4] != m.wb_region)
        x, y = old[2:4] if use_old else (m.lon, m.lat)
        b = shapely.bounds(shapely.from_wkb(g.geometry.to_numpy()))
        # The downloader requires the entire bounding box inside its rectangular window.
        def distance(lon, lat):
            dx = np.max(np.abs(b[:, [0,2]] - lon), axis=1)*111*max(.2,np.cos(np.deg2rad(lat)))
            dy = np.max(np.abs(b[:, [1,3]] - lat), axis=1)*111
            return np.maximum(dx, dy)
        inferred, current = distance(x,y), distance(m.lon,m.lat)
        if not (inferred <= 6).all():
            raise ValueError(f"Unresolved window for {name}, check raw cache")
        quadrant = (b[:,0]+b[:,2] >= 2*x).astype(int)*2 + (b[:,1]+b[:,3] >= 2*y)
        shift = 111*np.hypot((x-m.lon)*np.cos(np.deg2rad(m.lat)), y-m.lat)
        rows.append(dict(capital=name, region=m.wb_region, n=len(g), source_hint=g.region.iloc[0],
                         inferred_source="pilot" if use_old else "meta", inferred_lon=x, inferred_lat=y,
                         meta_lon=m.lon, meta_lat=m.lat, approx_shift_km=shift,
                         outside_meta6=int((current>6).sum()), quadrants=len(np.unique(quadrant)),
                         meta6=int((current<=6).sum()), inferred5=int((inferred<=5).sum()),
                         inferred4=int((inferred<=4).sum()), inferred3=int((inferred<=3).sum())))
        checks.append(np.column_stack([current<=6, inferred<=5, quadrant]))
    table = pd.DataFrame(rows)
    threshold = 4 if smoke else 1500
    table["center_pair"] = table.meta6 >= threshold
    table["width_pair"] = table.inferred5 >= threshold
    table["nonpilot"] = table.inferred_source == "meta"
    table.to_csv(out/"centers.csv",index=False)
    print("Coverage:", table.inferred_source.value_counts().to_dict(),
          "center pairs", table.center_pair.sum(), "width pairs",table.width_pair.sum(), flush=True)
    return table, checks


def stratify(order, quadrants):
    """Round-robin across occupied quadrants, redistributing unfillable quotas."""
    ranks = np.empty(len(order), dtype=int)
    for q in np.unique(quadrants):
        where = np.flatnonzero(quadrants[order] == q)
        ranks[where] = np.arange(len(where))
    return order[np.argsort(ranks, kind="stable")]


def samples(data, table, checks, repeat, smoke):
    sizes = (4,8,12,16) if smoke else BUDGETS
    groups = {key: [] for key in ("count","balanced","center_ref","center_meta","width_ref","width_5","nonpilot")}
    for i, block in enumerate(checks):
        order = np.random.default_rng([719,repeat,i]).permutation(len(block))
        lo = data.offsets[i]
        groups["count"].append(lo+order[:sizes[-1]])
        if table.loc[i,"nonpilot"]:
            groups["nonpilot"].append(lo+order[:sizes[2]])
        groups["balanced"].append(lo+stratify(order,block[:,2])[:sizes[2]])
        for j,(prefix,alt) in enumerate([("center","center_meta"),("width","width_5")]):
            if table.loc[i,prefix+"_pair"]:
                n = sizes[0] if smoke else sizes[2]
                groups[prefix+"_ref"].append(lo+order[:n])
                groups[alt].append(lo+order[block[order,j].astype(bool)][:n])
    for name, selected in groups.items():
        ids = np.stack(selected)
        mask = name.split("_")[0]+"_pair"
        if name=="nonpilot":
            mask = name
        cities = np.flatnonzero(table[mask]) if mask in table else np.arange(len(table))
        if (len(cities)!=len(ids) or (ids < data.offsets[cities,None]).any()
                or (ids >= data.offsets[cities+1,None]).any()):
            raise ValueError(f"Misaligned city draw: {name}")
        yield name, cities, ids, sizes if name=="count" else (ids.shape[1],)


def fit_bins(values, ids, train, n_pool, classic, n_init, path):
    # The smallest budget is the common vocabulary budget. Larger samples change only aggregation.
    fit = ids[train,:n_pool].ravel()
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["fit"], fit)
            bins = z["bins"]
            if bins.shape != ids.shape or bins.max() >= base.K:
                raise ValueError(f"Bad assignments in {path}")
            return bins
    x = values[fit]
    scaler = StandardScaler().fit(x) if classic else None
    if scaler is not None:
        x = scaler.transform(x)
    model = KMeans(n_clusters=base.K, random_state=0, n_init=n_init, algorithm="lloyd").fit(x)
    if len(np.unique(model.labels_)) != base.K:
        raise ValueError("Empty vocabulary cluster")
    bins = np.empty(ids.shape, dtype=np.uint8)
    for i, group in enumerate(ids):
        x = values[group]
        bins[i] = model.predict(scaler.transform(x) if classic else x)
    extra = {} if scaler is None else dict(mean=scaler.mean_, scale=scaler.scale_)
    base.save_arrays(path,fit=fit,bins=bins,centers=model.cluster_centers_,**extra)
    return bins


def spatial_diagnostics(predictions, table):
    """Separate changes in eligible cities from indirect effects of refitting the model."""
    rows = []
    keys = ["repeat","budget","method","seed","capital","fold","true"]
    for alt,ref,changed in [
            ("center_meta","center_ref",table.outside_meta6>0),
            ("width_5","width_ref",table.inferred5<table.n),
            ("nonpilot","count",table.nonpilot)]:
        a = predictions[predictions.scenario==alt]
        b = predictions[predictions.scenario==ref]
        paired = a.merge(b,on=keys,validate="one_to_one",suffixes=("_alt","_ref"))
        if len(paired)!=len(a):
            raise ValueError(f"Missing spatial pairs: {alt}")
        subset = paired.capital.isin(table.loc[changed,"capital"])
        for (repeat,method,seed),g in paired[subset].groupby(["repeat","method","seed"]):
            good = g.predicted_alt == g.true
            old = g.predicted_ref == g.true
            row = dict(comparison=alt+" minus "+ref, repeat=repeat, method=method, seed=seed,
                       n_cities=len(g), flips=(g.predicted_alt!=g.predicted_ref).sum(),
                       gained=(good & ~old).sum(), lost=(old & ~good).sum(),
                       accuracy_delta=good.mean()-old.mean())
            if alt=="nonpilot":
                for label in ("alt","ref"):
                    row[label+"_mean_f1"] = scores(g.true.values,g["predicted_"+label].values,
                                                  g.fold.values).mean()
                row["mean_delta"] = row["alt_mean_f1"]-row["ref_mean_f1"]
            rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(data, table, checks, vectors, y, folds, out, smoke):
    """Only the primary model and reference methods enter the sensitivity analysis."""
    directory = out/"samples"
    directory.mkdir(exist_ok=True)
    rows, predictions = [], []
    area = data.buildings.logarea.values
    for repeat in range(1 if smoke else 5):
        for name, cities, ids, budgets in samples(data, table, checks, repeat, smoke):
            print(f"Sampling {repeat+1} | {name} | {len(cities)} cities",flush=True)
            folder = directory/f"{repeat}_{name}"
            folder.mkdir(exist_ok=True)
            base.save_arrays(folder/"rows.npz", cities=cities, indices=ids,
                             source_index=data.buildings.source_index.values[ids])
            target, f = y[cities], folds[cities]
            scale = {n: np.percentile(area[ids[:,:n]], [10,30,50,70,90],axis=1).T for n in budgets}
            pred = {}
            for k,(tr,te) in enumerate(folds_of(f)):
                if not len(te) or len(np.unique(target[tr])) != K:
                    raise ValueError(f"Class missing from training for {name} fold {k}")
                def add(n,method,seed,x):
                    key = (n,method,seed)
                    if key not in pred:
                        pred[key] = np.full(len(cities),-1)
                    pred[key][te] = base.probe(x[np.r_[tr,te]],target[tr])
                for n in budgets:
                    add(n,"scale_only","baseline",scale[n])
                for (method,seed),x in vectors.items():
                    bins = fit_bins(x,ids,tr,4 if smoke else 500,method=="classic",1 if smoke else 6,
                                    folder/f"fold{k}_{method}_{seed}.npz")
                    for n in budgets:
                        hist = np.stack([np.bincount(row[:n],minlength=base.K) for row in bins])/n
                        add(n,method,seed,hist)
                        add(n,method+"_scale",seed,np.c_[hist,scale[n]])
            for (n,method,seed),v in pred.items():
                if (v<0).any():
                    raise ValueError("Missing out-of-fold prediction")
                key = dict(scenario=name, repeat=repeat, budget=n, method=method, seed=seed)
                fs = scores(target,v,f)
                rows.append(dict(**key,n_cities=len(cities), mean_f1=fs.mean(), pooled_f1=macro(target,v),
                                 **{f'fold_{j}':s for j,s in enumerate(fs)}))
                predictions.append(pd.DataFrame(dict(**key,capital=data.cities.index[cities],
                                  fold=f,true=target,predicted=v)))
    predictions = pd.concat(predictions,ignore_index=True)
    predictions.to_csv(out/"sensitivity_predictions.csv",index=False)
    spatial_diagnostics(predictions,table).to_csv(
        out/"spatial_diagnostics.csv",index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out/"sensitivity_runs.csv",index=False)
    avg = df.groupby(["scenario","budget","method","n_cities","repeat"])[["mean_f1","pooled_f1"]].mean()
    avg.groupby(level=[0,1,2,3]).agg(mean_f1=("mean_f1","mean"), draw_sd=("mean_f1","std"),
                                     pooled_f1=("pooled_f1","mean")).to_csv(out/"sensitivity.csv")
    pairs = [("center_meta","center_ref"),("width_5","width_ref"),("balanced","count")]
    diff = []
    for a,b in pairs:
        left = avg.loc[a].droplevel("budget")
        right = avg.loc[b].loc[(12 if smoke else 1500)] if b=="count" else avg.loc[b].droplevel("budget")
        diff.append((left-right).assign(comparison=a+" minus "+b))
    sizes = (4,8,12,16) if smoke else BUDGETS
    for n in sizes[:-1]:
        diff.append((avg.loc[("count",n)]-avg.loc[("count",sizes[-1])]).assign(
            comparison=f"{n} minus {sizes[-1]}"))
    delta = pd.concat(diff).reset_index()
    if delta.isna().any().any():
        raise ValueError("Sensitivity comparisons must be paired")
    delta.to_csv(out/"sensitivity_deltas.csv",index=False)
