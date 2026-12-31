#!/usr/bin/env python
"""Distributed finetuning with per-rank batches and exact, unpadded evaluation.

Launched by torchrun. Only rank zero saves the validation-selected checkpoint
and the once-per-object test predictions. CPU/Gloo is supported for testing.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from polygon_ssl.data.shape_cls import YanShapeDataset, SHAPE_CLASSES, subsample_per_class
from polygon_ssl.lightning_modules.classify import PolygonClassifierModule
from scripts._sensitivity_utils import classification_metrics, read_json, tokenizer_config, validate_split, write_json


def unpadded_shard(indices, rank, world_size):
    """Partition evaluation IDs without padding or duplicating objects."""
    return list(indices)[rank::world_size]


@torch.no_grad()
def evaluate(model, dataset, indices, device, batch_size, rank, world_size, bf16):
    model.eval()
    local = unpadded_shard(indices, rank, world_size)
    loader = DataLoader(Subset(dataset, local), batch_size=batch_size, shuffle=False, num_workers=0)
    results = []
    offset = 0
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(batch['tokens'].to(device), batch['global'].to(device))
        labels = batch['label'].to(device)
        losses = F.cross_entropy(logits.float(), labels, reduction='none')
        pred = logits.argmax(1).cpu().tolist()
        n = len(pred)
        results.extend(zip(local[offset:offset+n], labels.cpu().tolist(), pred, losses.cpu().tolist()))
        offset += n
    counts = torch.tensor([sum(y == p for _,y,p,_ in results), len(results), sum(l for *_,l in results)],
                          device=device, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(counts)
    return results, float(counts[0]/counts[1]), float(counts[2]/counts[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--global-mode', choices=['none'], default='none')
    ap.add_argument('--finetune', action='store_true', help='compatibility flag; this script always finetunes')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--per-class', type=int)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=768, help='PER GPU maximum batch size')
    ap.add_argument('--expect-world-size', type=int, default=4)
    ap.add_argument('--accelerator', choices=['gpu','cpu'], default='gpu')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--encoder-lr', type=float, default=1e-4)
    ap.add_argument('--precision', choices=['bf16-mixed','32-true'], default='bf16-mixed')
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--results-csv', required=True)
    ap.add_argument('--predictions-csv', required=True)
    args = ap.parse_args()
    rank = int(os.environ.get('RANK',0))
    local_rank = int(os.environ.get('LOCAL_RANK',0))
    world = int(os.environ.get('WORLD_SIZE',1))
    if world != args.expect_world_size:
        ap.error(f'Expected {args.expect_world_size} DDP ranks, got {world}')
    if min(args.batch_size,args.epochs) < 1:
        ap.error('epochs and batch-size must be positive')
    if args.accelerator == 'gpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() < world:
            ap.error(f'{world} visible CUDA GPUs are required')
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda',local_rank)
    else:
        device = torch.device('cpu')
    if world > 1:
        dist.init_process_group(backend='nccl' if device.type=='cuda' else 'gloo')
    try:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        torch.set_float32_matmul_precision('high')
        if device.type=='cuda': torch.cuda.manual_seed_all(args.seed)
        hp = torch.load(args.ckpt,map_location='cpu',weights_only=False)['hyper_parameters']
        tok = tokenizer_config(hp,global_mode=args.global_mode)
        dataset = YanShapeDataset(args.data,tok)
        split_path = Path(args.run_dir)/f'split_seed{args.split_seed}.json'
        split = validate_split(read_json(split_path),len(dataset))
        train_ids = split['train']
        if args.per_class is not None:
            train_ids = subsample_per_class(train_ids,dataset.labels.numpy(),args.per_class,seed=args.seed)
            if len(train_ids) != args.per_class*len(SHAPE_CLASSES):
                raise ValueError('Insufficient training objects for requested label budget')
        trainset = Subset(dataset,train_ids.tolist())
        sampler = DistributedSampler(trainset,num_replicas=world,rank=rank,shuffle=True,seed=args.seed,drop_last=False)
        loader = DataLoader(trainset,batch_size=args.batch_size,sampler=sampler,num_workers=args.num_workers,
                            drop_last=False,pin_memory=device.type=='cuda')
        model = PolygonClassifierModule(n_classes=len(SHAPE_CLASSES),encoder_ckpt=args.ckpt,
                                        freeze_encoder=False,lr=args.lr,encoder_lr=args.encoder_lr).to(device)
        optimizer = model.configure_optimizers()
        wrapped = DistributedDataParallel(model,device_ids=[local_rank] if device.type=='cuda' else None,
                                          find_unused_parameters=True) if world > 1 else model
        bf16 = args.precision=='bf16-mixed'
        best_acc,best_epoch = -1.0,0
        best_path = Path(args.run_dir)/'best.ckpt'
        history = []
        if rank==0:
            print(f'FINETUNE DDP: {world} ranks x per-GPU batch {args.batch_size}; configured global batch '
                  f'{world*args.batch_size}; train objects={len(trainset)}; '
                  f'actual samples/rank/epoch={len(sampler)}; steps/epoch={len(loader)}',flush=True)
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            wrapped.train()
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
                    logits=wrapped(batch['tokens'].to(device),batch['global'].to(device))
                    loss=F.cross_entropy(logits,batch['label'].to(device))
                loss.backward()
                optimizer.step()
            # Bypass the DDP wrapper for uneven evaluation shards (no forward collectives).
            _, val_acc,val_loss=evaluate(model,dataset,split['val'],device,args.batch_size,rank,world,bf16)
            if val_acc > best_acc:
                best_acc,best_epoch=val_acc,epoch+1
                if rank==0:
                    torch.save({'state_dict':model.state_dict(), 'hyper_parameters':dict(model.hparams),
                                'epoch':best_epoch,'val_acc':best_acc,'tokenizer_config':hp['tokenizer_config'],
                                'world_size':world,'per_gpu_batch_size':args.batch_size,
                                'global_batch_size':world*args.batch_size},best_path)
            if rank==0:
                history.append({'epoch':epoch+1,'val_acc':val_acc,'val_loss':val_loss})
                print(f'epoch={epoch+1} val_acc={val_acc:.6f} best_epoch={best_epoch}',flush=True)
        if world > 1: dist.barrier()
        best=torch.load(best_path,map_location='cpu',weights_only=False)
        model.load_state_dict(best['state_dict'])
        local,acc,test_loss=evaluate(model,dataset,split['test'],device,args.batch_size,rank,world,bf16)
        if world > 1:
            parts=[None]*world
            dist.all_gather_object(parts,local)
            records=sorted([row for part in parts for row in part])
        else:
            records=sorted(local)
        if rank==0:
            ids=[r[0] for r in records]
            if ids != sorted(split['test'].tolist()) or len(ids)!=len(set(ids)):
                raise ValueError('Distributed test predictions duplicated or dropped objects')
            truth=[r[1] for r in records]; predictions=[r[2] for r in records]
            scores=classification_metrics(truth,predictions,list(range(len(SHAPE_CLASSES))))
            pred_path=Path(args.predictions_csv);pred_path.parent.mkdir(parents=True,exist_ok=True)
            with pred_path.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['object_index','true','predicted'])
                w.writerows((i,y,p) for i,y,p,_ in records)
            row={'mode':'finetune','global_mode':tok.global_mode,'per_class':args.per_class or 'all',
                 'seed':args.seed,'split_seed':args.split_seed,'epochs':args.epochs,
                 'batch_size':args.batch_size,'world_size':world,'global_batch_size':world*args.batch_size,
                 'lr':args.lr,'encoder_lr':args.encoder_lr,'ckpt':args.ckpt,'data':args.data,
                 'best_model_path':str(best_path),'best_epoch':best_epoch,'test_acc':scores['accuracy'],
                 'test_macro_f1':scores['macro_f1'],'test_balanced_accuracy':scores['balanced_accuracy'],
                 'test_loss':test_loss,'n_train':len(trainset),'n_test':len(records),
                 'train_samples_per_rank':len(sampler),'train_steps_per_epoch':len(loader)}
            result_path=Path(args.results_csv);result_path.parent.mkdir(parents=True,exist_ok=True)
            with result_path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
            write_json(Path(args.run_dir)/'history.json',history)
            print(f'TEST: acc={acc:.6f}, n={len(records)}; saved once on rank zero',flush=True)
    finally:
        if world > 1 and dist.is_initialized(): dist.destroy_process_group()


if __name__=='__main__':
    main()
