"""Regional transfer controls for Polygon-SSL, Polygon-SSL-Masked and Polygon-SSL-Joint."""
import argparse
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"runs/capital_plan_a/.mpl"))

import numpy as np
import pandas as pd
import shapely
import torch
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from polygon_ssl.models.encoder import PolygonEncoder
from scripts._sensitivity_utils import file_sha256, read_json
from scripts.capitals import eval_capital_transfer as base
from scripts.capitals import eval_unmasked_capitals as unmasked
from scripts.capitals import _plan_a_sampling as sample
from scripts.capitals import _plan_a_stats as stats

ARCHIVE = Path("runs/capitals_unmasked_v1/run")
PLAN = Path("runs/local_geometry_v1/both_20261228_010224/run.json")
VARIANTS = {"unmasked": ("contrast_clean",0.,0.), "masked": ("contrast_masked",.4,0.),
            "joint": ("full",.4,1.)}
STAGES = ("audit","models","statistics","sensitivity")


def checkpoints():
    rows = read_json(PLAN)["checkpoints"]
    result = {}
    for name,(variant,mask,rec) in VARIANTS.items():
        for seed in stats.SEEDS:
            row, = [r for r in rows if r["config_id"]==variant and r["pretrain_seed"]==seed]
            if file_sha256(row["checkpoint"]) != row["sha256"]:
                raise ValueError(f"Changed checkpoint: {name} {seed}")
            result[name,seed] = row
    return result


def encoder(row, name, seed, device):
    ckpt = torch.load(row["checkpoint"],map_location="cpu",weights_only=True)
    cfg = ckpt["sensitivity_config"]
    m = cfg["model"]
    variant, mask, rec = VARIANTS[name]
    if not (cfg["seed"]==seed and ckpt["global_step"]==80000 and cfg["experiment"]["config_id"]==variant
            and cfg["data"]["tokenizer"]==asdict(base.TOKENIZER.config)
            and (m["mask_ratio"],m["lambda_rec"],m["lambda_con"],m["position_bias"]) == (mask,rec,1.,"cyclic")):
        raise ValueError(f"Incorrect objective or tokenizer: {name} {seed}")
    enc = PolygonEncoder()
    enc.load_state_dict({k[8:]:v for k,v in ckpt["state_dict"].items() if k.startswith("encoder.")})
    return enc.eval().requires_grad_(False).to(device)


def verify_archive(data, weights):
    status = read_json(ARCHIVE/"SUCCESS.json")
    if status["mode"]!="run" or status["targets"]!=["region"] or status["seeds"]!=list(stats.SEEDS):
        raise ValueError("Unexpected reference run")
    for file,digest in status["outputs"].items():
        if file_sha256(ARCHIVE/file)!=digest:
            raise ValueError(f"Changed reference file {file}")
    record = read_json(ARCHIVE/"run.json")
    for seed in stats.SEEDS:
        r = weights["unmasked",seed]
        if record["weights"][r["checkpoint"]]!=r["sha256"]:
            raise ValueError("Unmasked weights differ")
    pd.testing.assert_frame_equal(data.cities, pd.read_csv(ARCHIVE/"cities.csv",
                                  dtype={"income":str}).set_index("capital"))
    with np.load(ARCHIVE/"buildings.npz") as z:
        for key, values in dict(source_index=data.buildings.source_index, offsets=data.offsets,
                                pool=data.pool,scale=data.scale).items():
            np.testing.assert_array_equal(z[key],values)


def protocol(args, out, weights):
    mode = "smoke" if args.smoke else "run"
    meta = base.manifest(args,mode)
    meta.pop("checkpoint")
    meta.update(weights={r["checkpoint"]:r["sha256"] for r in weights.values()},
                permutations=args.permutations,random_draws=20 if args.smoke else 10000,
                repeats=1 if args.smoke else 5, labels="region", vocab_seed=0)
    for path in (PLAN, sample.RAW, sample.DOWNLOADER, ARCHIVE/"run.json", ARCHIVE/"SUCCESS.json",
                 Path(__file__),Path(stats.__file__),Path(sample.__file__),Path(unmasked.__file__)):
        meta["inputs"][str(path.resolve().relative_to(ROOT))] = file_sha256(path)
    # Model extraction settings do not constrain later CPU-only stages.
    meta.pop("device")
    meta.pop("batch_size")
    path = out/"protocol.json"
    if path.exists():
        if read_json(path)!=meta:
            raise ValueError("Settings, code or inputs changed. Use a fresh --out or restore the run.")
    else:
        if any(p.name not in (".lock","protocol.tmp") for p in out.iterdir()):
            raise ValueError("Choose a new output directory")
        base.save_json(path,meta)


def extract(data, weights, folder, args):
    cache = folder/"embeddings"
    cache.mkdir(exist_ok=True)
    path = folder/"inference.json"
    spec = dict(device=args.device,batch_size=args.batch_size)
    if path.exists() and read_json(path)!=spec:
        raise ValueError("Use the same inference settings when resuming extraction")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("No accessible GPU. Use --device cpu or run on a CUDA host.")
    base.save_json(path,spec)
    models = {key:encoder(r,*key,args.device) for key,r in weights.items()
              if args.smoke or key[0]!="unmasked"}
    for i,(lo,hi) in enumerate(zip(data.offsets[:-1],data.offsets[1:])):
        dst = cache/f"city_{i:03d}.npz"
        if dst.exists():
            continue
        rows = data.buildings.iloc[lo:hi]
        tokens = np.stack([base.stable_tokens(g) for g in shapely.from_wkb(rows.geometry.to_numpy())])
        aux = np.zeros((len(rows),6),dtype=np.float32)
        values = {f"{m}_{s}":base.embedding(enc,tokens,aux,args.device,args.batch_size)
                  for (m,s),enc in models.items()}
        if not all(np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5) for x in values.values()):
            raise ValueError(f"Non-finite embedding at {i}")
        base.save_arrays(dst,source_index=rows.source_index.values,**values)
        if (i+1)%10==0 or i+1==len(data.cities):
            print(f"Inference {i+1}/{len(data.cities)}",flush=True)


def vectors(data, folder, name, seed, smoke):
    if name in data.descriptors:
        return data.descriptors[name]
    if name=="unmasked" and not smoke:
        return unmasked.read_vectors(data,ARCHIVE,seed)
    x = np.empty((len(data.buildings),256),dtype=np.float32)
    for i,(lo,hi) in enumerate(zip(data.offsets[:-1],data.offsets[1:])):
        with np.load(folder/"embeddings"/f"city_{i:03d}.npz") as z:
            np.testing.assert_array_equal(z["source_index"],data.buildings.source_index.values[lo:hi])
            block = z[f"{name}_{seed}"]
            if block.shape!=(hi-lo,256) or not np.allclose(np.linalg.norm(block,axis=1),1,atol=1e-5):
                raise ValueError("Invalid city embedding cache")
            x[lo:hi] = block
    return x


def methods():
    return [("classic","baseline"),("fourier","baseline")]+[
        (m,s) for m in VARIANTS for s in stats.SEEDS]


def vocabulary(data,folder,name,seed,k,tr,te,smoke):
    filename = f"region_fold{k}_{name}_{seed}.npz"
    path = folder/"vocabularies"/filename
    if not smoke and name in ("classic","fourier","unmasked"):
        path = ARCHIVE/"vocabularies"/filename
        if not path.is_file():
            raise FileNotFoundError(path)
    return base.histograms(data,name,tr,te,path,1 if smoke else 6)


def primary(data, weights, folder, args, y, folds, labels):
    extract(data,weights,folder,args)
    (folder/"vocabularies").mkdir(exist_ok=True)
    pred = {}
    for name,seed in methods():
        print("Training-fold vocabularies:",name,seed,flush=True)
        ref = not args.smoke and name in ("classic","fourier","unmasked")
        if not ref and name not in data.descriptors:
            data.descriptors[name] = vectors(data,folder,name,seed,args.smoke)
        for k,(tr,te) in enumerate(stats.folds_of(folds)):
            hist = vocabulary(data,folder,name,seed,k,tr,te,args.smoke)
            scale = data.scale[np.r_[tr,te]]
            for m,x in [(name,hist),(name+"_scale",np.c_[hist,scale])]:
                pred.setdefault((m,seed),np.full(len(y),-1))[te] = base.probe(x,y[tr])
        if name in VARIANTS:
            data.descriptors.pop(name,None)
    for k,(tr,te) in enumerate(stats.folds_of(folds)):
        pred.setdefault(("scale_only","baseline"),np.full(len(y),-1))[te] = base.probe(
            data.scale[np.r_[tr,te]],y[tr])
        pred.setdefault(("majority","baseline"),np.full(len(y),-1))[te] = np.bincount(y[tr]).argmax()
    if not args.smoke:
        old = pd.read_csv(ARCHIVE/"predictions.csv")
        for (m,s),g in old.groupby(["method","seed"]):
            key = (m,s if s=="baseline" else int(s))
            np.testing.assert_array_equal(labels[pred[key]],g.set_index("capital").loc[data.cities.index,"predicted"])
    print(stats.summarize(pred,y,folds,data.cities.index,labels,folder).round(5),flush=True)


def build_designs(data, folder, y, folds, smoke):
    designs = {}
    expected = pd.read_csv(folder/"per_seed.csv").set_index(["method","seed"])
    for name,seed in methods()+[("scale_only","baseline")]:
        pairs = {}
        for k,(tr,te) in enumerate(stats.folds_of(folds)):
            scale = data.scale
            if name=="scale_only":
                xs = {name:scale}
            else:
                hist = vocabulary(data,folder,name,seed,k,tr,te,smoke)
                x = hist[np.argsort(np.r_[tr,te])]
                xs = {name:x,name+"_scale":np.c_[x,scale]}
            for method,values in xs.items():
                pair = stats.design(values,tr,te)
                observed = stats.macro(y[te],stats.classify(pair,y[tr]))
                np.testing.assert_allclose(observed,expected.loc[(method,str(seed)),f"fold_{k}"],atol=1e-12)
                pairs.setdefault(method,[]).append(pair)
        for m,blocks in pairs.items():
            designs.setdefault(m,[]).append(blocks)
    return designs


def permutation(data, out, args, y, folds):
    folder = out/"statistics"
    blocks = folder/"batches"
    blocks.mkdir(exist_ok=True)
    designs = build_designs(data,out/"models",y,folds,args.smoke)
    summary = pd.read_csv(out/"models/summary.csv").set_index("method")
    n = args.permutations
    step = 2 if args.smoke else 10
    starts = list(range(0,n,step))
    missing = [i for i in starts if not (blocks/f"{i}.csv").exists()]
    jobs = (delayed(stats.null_batch)(i,min(i+step,n),y,folds,designs) for i in missing)
    with Parallel(n_jobs=min(args.jobs,max(len(missing),1)),return_as="generator_unordered") as pool:
        for rows in pool(jobs):
            start = rows[0]["repeat"]
            temp = blocks/f"{start}.tmp"
            pd.DataFrame(rows).to_csv(temp,index=False)
            temp.replace(blocks/f"{start}.csv")
            print(f"Permutation block {start} to {rows[-1]['repeat']} saved",flush=True)
    null = pd.concat([pd.read_csv(blocks/f"{i}.csv",float_precision="round_trip") for i in starts])
    np.testing.assert_array_equal(null.repeat.values,np.arange(n))
    null.to_csv(folder/"null.csv",index=False)
    rows = []
    for method in designs:
        obs = summary.loc[method,"mean_f1"]
        dist = null[method].values
        rows.append(dict(method=method,observed=obs,null_mean=dist.mean(),null_p95=np.quantile(dist,.95),
                         p=(1+np.count_nonzero(dist>=obs-1e-12))/(n+1)))
    result = pd.DataFrame(rows)
    result["p_holm"] = stats.holm(result.p.values)
    result.to_csv(folder/"permutation.csv",index=False)
    print(result.round(5),flush=True)
    observed = pd.read_csv(out/"models/predictions.csv")
    effects = pd.read_csv(out/"models/contrasts.csv")
    boot = stats.paired_intervals(observed, np.unique(data.cities.region), 20 if args.smoke else 10000)
    for i, row in effects.iterrows():
        diff = boot[row.method] - boot[row.reference]
        np.testing.assert_allclose(diff[0], row.pooled_delta, atol=1e-12)
        effects.loc[i,["pooled_p025","pooled_p975"]] = np.quantile(diff[1:],[.025,.975])
    effects.to_csv(folder/"paired_intervals.csv",index=False)


def done(folder):
    path = folder/"SUCCESS.json"
    if not path.exists():
        return False
    for name,digest in read_json(path)["outputs"].items():
        if file_sha256(folder/name)!=digest:
            raise ValueError(f"Modified result: {folder/name}")
    return True


def run(args,out):
    weights = checkpoints()
    protocol(args,out,weights)
    data = base.load_cohort(args.smoke)
    if not args.smoke:
        verify_archive(data,weights)
    labels,y = np.unique(data.cities.region,return_inverse=True)
    folds = data.cities.region_fold.to_numpy()
    stages = STAGES if args.stage=="all" else (args.stage,)
    for stage in stages:
        folder = out/stage
        folder.mkdir(exist_ok=True)
        if done(folder):
            print(f"Verified existing {stage}",flush=True)
            continue
        print(f"Starting {stage}: {out.resolve()}",flush=True)
        if stage=="audit":
            for key,row in weights.items():
                encoder(row,*key,"cpu")
            data.cities.to_csv(folder/"cities.csv")
            base.save_arrays(folder/"buildings.npz",source_index=data.buildings.source_index.values,
                             offsets=data.offsets,pool=data.pool,scale=data.scale)
            sample.audit(data,folder,args.smoke)
            draws = stats.random_controls(y,folds,20 if args.smoke else 10000)
            draws.to_csv(folder/"draws.csv",index=False)
            draws.describe(percentiles=[.025,.5,.975]).T.to_csv(folder/"random_baselines.csv")
        elif stage=="models":
            primary(data,weights,folder,args,y,folds,labels)
        elif stage=="statistics":
            if not done(out/"models"):
                raise ValueError("Run --stage models first")
            permutation(data,out,args,y,folds)
        else:
            # This stage uses the three existing unmasked embeddings, independent of Joint.
            if args.smoke and not done(out/"models"):
                raise ValueError("For a smoke test run --stage all first")
            table,checks = sample.audit(data,folder,args.smoke)
            xs = {(m,s):vectors(data,out/"models",m,s,args.smoke)
                  for m,s in methods() if m in ("classic","fourier","unmasked")}
            sample.sensitivity(data,table,checks,xs,y,folds,folder,args.smoke)
        files = {p.name:file_sha256(p) for p in folder.iterdir() if p.is_file() and p.suffix in (".csv",".json",".npz")}
        base.save_json(folder/"SUCCESS.json",dict(stage=stage,smoke=args.smoke,outputs=files))
        print(f"Completed {stage}",flush=True)
    if all(done(out/stage) for stage in STAGES):
        base.save_json(out/"SUCCESS.json",dict(mode="smoke" if args.smoke else "run",
                       cities=len(y),buildings=len(data.buildings),seeds=list(stats.SEEDS),
                       stages=list(STAGES),permutations=args.permutations))
        print("All stages complete:",out.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("all",*STAGES),default="all")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    parser.add_argument("--batch-size",type=int,default=512)
    parser.add_argument("--threads",type=int,default=8)
    parser.add_argument("--jobs",type=int,default=4,help="parallel permutation workers")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    args.permutations = 4 if args.smoke else 999
    if min(args.batch_size,args.threads,args.jobs)<1:
        parser.error("Batch size, threads and jobs must be positive")
    os.chdir(ROOT)
    out = args.out or Path("runs/capital_plan_a")/("smoke" if args.smoke else "run")
    out.mkdir(exist_ok=True,parents=True)
    with (out/".lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another job is using this output folder")
        torch.set_num_threads(args.threads)
        with threadpool_limits(limits=args.threads,user_api="openmp"),threadpool_limits(limits=1,user_api="blas"):
            run(args,out)


if __name__=="__main__":
    main()
