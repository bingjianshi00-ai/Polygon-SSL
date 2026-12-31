"""Validate paired observations before producing the unified comparison tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts import _unified_shape as uni
from scripts.run_unified_shape import city_plan, complete
from scripts.eval_city_transfer import KINDS, city_metrics
from scripts._local_geometry import paired_interval
from scripts._sensitivity_utils import object_hash, read_json, write_json
from polygon_ssl.data.shape_cls import SHAPE_CLASSES, subsample_per_class


def checked_samples(root, cfg):
    plan, digest = uni.load_paper(uni.DEFAULT_MANIFEST, verify_live=False)
    if digest != cfg["yan_plan"]:
        raise ValueError("Yan protocol hash mismatch")
    y = np.array(plan["dataset_labels"])
    saved = read_json(root / "indices.json")
    gallery = uni.common.gallery(y)
    if cfg["smoke"]:
        gallery = np.sort(np.concatenate([gallery[y[gallery] == k][:16] for k in range(10)]))
    np.testing.assert_array_equal(saved["gallery"], gallery)
    for seed, budget in product(cfg["splits"], cfg["budgets"]):
        split = uni.validate_split(plan["splits"][str(seed)], len(y))
        train, test = split["train"], split["test"]
        if budget != "all":
            train = subsample_per_class(train, y, int(budget), seed)
        if cfg["smoke"]:
            test = np.sort(np.concatenate([test[y[test] == k][:8] for k in range(10)]))
        sample = saved["samples"][f"{seed}_{budget}"]
        np.testing.assert_array_equal(sample["train"], train)
        np.testing.assert_array_equal(sample["test"], test)
    return y, saved


def combine_con(frame):
    """Average three pretraining seeds within each paired observation."""
    return frame.replace({"model": {"con42": "con", "con43": "con", "con44": "con"}})


def paired(frame, index, metric, reference):
    matrix = frame.pivot(index=index, columns="model", values=metric)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError(f"Unpaired scores for {metric}")
    rows = []
    for name in matrix.columns.drop(reference):
        delta = (matrix[reference] - matrix[name]).to_numpy()
        row = dict(reference=reference, comparison=name, metric=metric, n=len(delta),
                   difference=delta.mean(), wins=int((delta > 0).sum()), ties=int((delta == 0).sum()))
        if index != "split":
            row["low95"], row["high95"] = paired_interval(delta)
        rows.append(row)
    return pd.DataFrame(rows)


def frozen_tables(folder, out, cfg, y, samples):
    rows = []
    for name in cfg["frozen"]:
        scores = pd.read_csv(folder / name / "queries.csv")
        np.testing.assert_array_equal(scores.yan_id, samples["gallery"])
        np.testing.assert_array_equal(scores.label, y[scores.yan_id])
        rows.append(scores.assign(model=name))
    all_scores = pd.concat(rows, ignore_index=True)
    metrics = ["ap", "p5", "p10", "p100", "r100"]
    by_model = all_scores.groupby("model")[metrics].mean()
    by_model.to_csv(out / "retrieval_seeds.csv")
    combined = combine_con(all_scores).groupby(["model", "yan_id", "label"], as_index=False)[metrics].mean()
    main = combined.groupby("model")[metrics].mean().rename(columns={"ap": "mAP"})
    main["mAP_seed_sd"] = combine_con(by_model.reset_index()).groupby("model").ap.std()
    main.to_csv(out / "retrieval.csv")
    per_class = combined.groupby(["model","label"], as_index=False)[metrics].mean()
    per_class["class"] = per_class.label.map(dict(enumerate(SHAPE_CLASSES)))
    per_class.to_csv(out / "by_class.csv", index=False)
    paired(combined, "yan_id", "ap", "con").to_csv(out / "paired_ap.csv", index=False)
    print(main.round(5).to_string())


def classification_tables(folder, out, cfg, y, samples, frozen):
    rows = []
    prefix = "probe" if frozen else "fit"
    for model in cfg["frozen" if frozen else "training"]:
        path = folder / model
        if frozen:
            predictions = pd.read_csv(path / "predictions.csv.gz", dtype={"budget": str})
            expected = sum(len(v["test"]) for v in samples["samples"].values())
            if len(predictions) != expected:
                raise ValueError(f"Incomplete predictions in {path}")
        for seed, budget in product(cfg["splits"], cfg["budgets"]):
            pair = f"{seed}_{budget}"
            sample = samples["samples"][pair]
            if frozen:
                frame = predictions[(predictions.split == seed) & (predictions.budget == budget)]
            else:
                frame = pd.read_csv(path / pair / "predictions.csv.gz", dtype={"budget": str})
                fit = read_json(path / pair / "fit.json")
                if (len(fit["train_loss"]) != cfg["steps"] or fit["n_train"] != len(sample["train"])
                        or not np.isfinite(fit["train_loss"]).all()):
                    raise ValueError(f"Incomplete training run: {model}/{pair}")
            np.testing.assert_array_equal(frame.yan_id, sample["test"])
            np.testing.assert_array_equal(frame.label, y[frame.yan_id])
            if (not frame.model.eq(model).all() or not frame.split.eq(seed).all()
                    or not frame.budget.eq(budget).all() or not frame.prediction.isin(range(10)).all()):
                raise ValueError(f"Prediction metadata mismatch: {model}/{pair}")
            rows.append(dict(model=model, split=seed, budget=budget, n_train=len(sample["train"]),
                             accuracy=frame.label.eq(frame.prediction).mean(),
                             macro_f1=f1_score(frame.label, frame.prediction, average="macro")))
    individual = pd.DataFrame(rows)
    individual.to_csv(out / f"{prefix}_seeds.csv", index=False)
    if frozen:
        individual = combine_con(individual).groupby(["model", "split", "budget"], as_index=False).mean()
    summary = individual.groupby(["model", "budget"]).agg(
        accuracy=("accuracy","mean"), split_sd=("accuracy","std"), macro_f1=("macro_f1","mean"),
        macro_f1_sd=("macro_f1","std"), splits=("split","size"))
    summary.to_csv(out / f"{prefix}.csv")
    differences = [paired(group, "split", "accuracy", "con" if frozen else "con42").assign(budget=k)
                   for k, group in individual.groupby("budget")]
    pd.concat(differences).to_csv(out / f"paired_{prefix}.csv", index=False)
    print(prefix, summary.accuracy.unstack().reindex(columns=cfg["budgets"]).round(5).to_string(), sep="\n")


def city_tables(folder, out, cfg, plan):
    rows, caps = [], []
    names = set(cfg["frozen"]) - {"di_raw"}
    for city, sub in plan.groupby("city"):
        path = folder / city
        scores = pd.read_parquet(path / "queries.parquet")
        expected = set(product(names, KINDS))
        if set(scores.groupby(["model","transform"]).groups) != expected or not scores.city.eq(city).all():
            raise ValueError(f"Incomplete city run: {city}")
        for _, block in scores.groupby(["model", "transform"]):
            np.testing.assert_array_equal(block.corpus_id, sub.corpus_id)
        stats = city_metrics(scores)
        pd.testing.assert_frame_equal(stats, pd.read_csv(path / "metrics.csv"), check_exact=False,
                                      rtol=1e-10, atol=1e-12)
        rows.append(stats)
        sizes = pd.read_parquet(path / "vertices.parquet")
        if set(sizes["transform"]) != {"clean", *KINDS}:
            raise ValueError(f"Missing vertex records for {city}")
        for kind, block in sizes.groupby("transform"):
            np.testing.assert_array_equal(block.corpus_id, sub.corpus_id)
            for name in ("psrt", "di"):
                limit = cfg[name+"_limit"]
                lengths = block[name+"_vertices"]
                exceeds = block.vertices > limit
                if not lengths.between(3, limit).all() or not lengths.ne(block.vertices).equals(exceeds):
                    raise ValueError(f"Unexpected simplification: {city}/{kind}/{name}")
                caps.append(dict(city=city, transform=kind, model=name, n=len(block),
                                 simplified=exceeds.sum(), mean_before=block.vertices.mean(),
                                 mean_after=lengths.mean()))
    pd.DataFrame(caps).to_csv(out / "simplification.csv", index=False)
    raw = pd.concat(rows, ignore_index=True)
    raw.to_csv(out / "city_seeds.csv", index=False)
    metrics = ["recall_at_1", "recall_at_5", "recall_at_10", "cosine", "tie_rate"]
    per_city = combine_con(raw).groupby(["model","city","transform"], as_index=False)[metrics].mean()
    per_city.to_csv(out / "by_city.csv", index=False)
    summary = per_city.groupby(["model","transform"])[metrics].mean()
    summary["r1_city_sd"] = per_city.groupby(["model","transform"]).recall_at_1.std()
    summary.to_csv(out / "city.csv")
    results = [paired(group, "city", "recall_at_1", "con").assign(transform=k)
               for k, group in per_city.groupby("transform")]
    pd.concat(results).to_csv(out / "paired_city.csv", index=False)
    print(summary.recall_at_1.unstack()[list(KINDS)].round(5).to_string())


def summarize(root, require_all=True):
    cfg = read_json(root / "protocol.json")
    fingerprint = object_hash(cfg)
    plan = city_plan(cfg)
    expected = dict(frozen=[root / "frozen" / m for m in cfg["frozen"]],
                    fit=[root / "fit" / m / f"{s}_{b}" for m,s,b in
                         product(cfg["training"], cfg["splits"], cfg["budgets"])],
                    city=[root / "city" / city for city in plan.city.unique()])
    missing = {stage: [path for path in paths if not complete(path, fingerprint)]
               for stage, paths in expected.items()}
    for stage, paths in missing.items():
        print(f"{stage}: {len(expected[stage])-len(paths)}/{len(expected[stage])} complete")
    if require_all and any(missing.values()):
        raise ValueError("Rerun the incomplete stages: " + ", ".join(k for k,v in missing.items() if v))
    if not missing["frozen"] or not missing["fit"]:
        y, samples = checked_samples(root, cfg)
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        out = Path(temp)
        if not missing["frozen"]:
            frozen_tables(root / "frozen", out, cfg, y, samples)
            classification_tables(root / "frozen", out, cfg, y, samples, True)
        if not missing["fit"]:
            classification_tables(root / "fit", out, cfg, y, samples, False)
        if not missing["city"]:
            city_tables(root / "city", out, cfg, plan)
        for path in out.iterdir():
            path.replace(tables / path.name)
    if not any(missing.values()):
        with TemporaryDirectory(dir=root) as temp:
            marker = Path(temp) / "SUCCESS.json"
            write_json(marker, dict(smoke=cfg["smoke"], protocol=fingerprint,
                       summary_sha256=uni.file_sha256(__file__),
                       tasks={stage:len(paths) for stage,paths in expected.items()},
                       tables={p.name:uni.file_sha256(p) for p in sorted(tables.glob("*.csv"))}))
            marker.replace(root / marker.name)
