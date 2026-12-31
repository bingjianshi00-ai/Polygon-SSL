"""None-input training, finetune protocol, resumable output, and aggregation."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts._ablation_utils import VARIANTS, load_plan
from scripts._sensitivity_utils import file_sha256, read_json
from scripts.prepare_ablation import prepare
from scripts.run_none_finetune_ablation import (
    binding_for, command_for, execute_job, jobs_for, summarize_frames, verify_job,
)
from test_sensitivity import protocol, tiny_config, fit


def test_none_plan_preserves_six_components_and_4x768(protocol, tmp_path):
    root, corpus = protocol
    base = tiny_config(root, corpus, tmp_path / "unused")
    base.update(devices=[0,1,2,3], accelerator="gpu", strategy="ddp")
    base['data']['batch_size'] = 768
    path = tmp_path / 'base.yaml'
    path.write_text(yaml.safe_dump(base))
    entries, settings = prepare(path,tmp_path/'configs',tmp_path/'runs',root,global_mode='none')
    assert len(entries) == 18 and settings['global_batch'] == 3072 and settings['n_reused'] == 0
    for row in entries:
        cfg=yaml.safe_load(Path(row['config']).read_text())
        assert cfg['data']['tokenizer']['global_mode'] == 'none'
        assert cfg['devices'] == [0,1,2,3] and cfg['data']['batch_size'] == 768
        assert cfg['model']['max_steps'] == 80000
        for key,value in VARIANTS[row['config_id']].items():
            actual=cfg['data']['tokenizer'][key] if key=='resample_mode' else cfg['model'][key]
            assert actual == value
    load_plan(tmp_path/'configs/manifest.json')
    with pytest.raises(ValueError,match='fresh'):
        prepare(path,tmp_path/'bad',tmp_path/'runs',root,reuse_root='old',global_mode='none')


def small_plan(root, tmp_path):
    from polygon_ssl.data.shape_cls import YanShapeDataset, stratified_split
    data=read_json(root/'protocol.json')['yan']['path']
    ds=YanShapeDataset(data)
    split={k:v.tolist() for k,v in stratified_split(ds.labels.numpy(),seed=42).items()}
    return {'eval_root':str(tmp_path/'eval'),'data':data,'dataset_labels':ds.labels.tolist(),
            'splits':{'42':split},
            'table11':{'budgets':['5'],'downstream_seeds':[42], 'epochs':2,'batch_size':32,
                       'head_lr':1e-3,'precision':'32-true','num_workers':0,'accelerator':'cpu'},
            'table12':{'max_n':100,'seed':42,'batch_size':32,'tie_atol':1e-7,
                       'transforms':['orig','rotate','scale','reparam','roll']}}


@pytest.mark.parametrize('variant',['full','linear_bias','uniform_sample'])
def test_real_none_checkpoint_finetune_and_retrieval(protocol,tmp_path,variant):
    from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
    from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
    torch.set_num_threads(1)
    root,corpus=protocol
    cfg=tiny_config(root,corpus,tmp_path/'pretrain')
    cfg['model'].update({k:v for k,v in VARIANTS[variant].items() if k!='resample_mode'})
    cfg['data']['tokenizer'].update(global_mode='none',resample_mode=VARIANTS[variant]['resample_mode'])
    cfg['experiment']['config_id']=variant
    fit(cfg,2)
    ckpt=Path(cfg['run_dir'])/'step0000002.ckpt'
    encoder,hp=load_pretrained_encoder(ckpt)
    assert hp['tokenizer_config']['global_mode']=='none'
    assert hp.get('position_bias')==VARIANTS[variant]['position_bias']
    plan=small_plan(root,tmp_path)
    from polygon_ssl.data.shape_cls import YanShapeDataset
    ds=YanShapeDataset(plan['data'])
    tok=PolygonTokenizer(TokenizerConfig(**hp['tokenizer_config']))
    assert np.array_equal(tok(ds.geoms[0])[1], np.zeros(6))
    row={'config_id':variant,'pretrain_seed':42,'checkpoint':str(ckpt)}
    jobs=list(jobs_for(row,plan))
    for job in jobs:
        binding=binding_for(job,'synthetic-plan',file_sha256(ckpt))
        execute_job(job,plan,binding,'')  # real CPU training and retrieval, tiny synthetic dataset
        result=verify_job(job,plan,binding)
        assert result is not None
        execute_job(job,plan,binding,'')  # verified skip, no second attempt
        assert len(list(job['folder'].glob('attempt_*')))==1
        if job['kind']=='table11':
            best=torch.load(result.iloc[0].best_model_path,map_location='cpu',weights_only=False)
            assert not best['hyper_parameters']['freeze_encoder']
            assert any(not torch.equal(v,best['state_dict']['encoder.'+k]) for k,v in encoder.state_dict().items())
            assert len(result)==1 and result.iloc[0].per_class=='5'
            wrong=copy.deepcopy(binding);wrong['checkpoint_hash']='wrong'
            with pytest.raises(ValueError,match='binding'):
                verify_job(job,plan,wrong)
    marker=read_json(jobs[0]['folder']/'SUCCESS.json')
    metrics=Path(marker['metrics']);metrics.write_text(metrics.read_text()+'\n')
    with pytest.raises(ValueError,match='artifact changed'):
        verify_job(jobs[0],plan,binding_for(jobs[0],'synthetic-plan',file_sha256(ckpt)))


def test_table11_includes_50_shot_and_4x768(tmp_path):
    plan={'data':'yan.shp','eval_root':str(tmp_path),
          'table11':{'budgets':['5','10','50','all'],'downstream_seeds':list(range(42,47)),
                     'epochs':100,'batch_size':768,'world_size':4,'head_lr':1e-3,'precision':'bf16-mixed'},
          'table12':{'max_n':3000,'seed':42,'batch_size':512,'tie_atol':1e-7}}
    row={'config_id':'full','pretrain_seed':42,'checkpoint':'none.ckpt'}
    jobs=list(jobs_for(row,plan));assert len(jobs)==21
    job=next(j for j in jobs if j.get('budget')=='50')
    cmd=command_for(job,plan,tmp_path/'attempt')
    assert '--finetune' in cmd and cmd[cmd.index('--per-class')+1]=='50'
    assert cmd[cmd.index('--batch-size')+1]=='768'
    assert '--nproc_per_node=4' in cmd and 'torch.distributed.run' in cmd
    assert cmd[cmd.index('--expect-world-size')+1]=='4'
    assert cmd[cmd.index('--global-mode')+1]=='none'
    retr=command_for(jobs[0],plan,tmp_path/'retr')
    assert '--finetune' not in retr and retr[retr.index('--max-n')+1]=='3000'


def test_four_rank_finetune_unpadded_metrics(protocol,tmp_path):
    """Real four-process CPU/Gloo test: 50 labels, 41 validation and 41 test IDs."""
    root,corpus=protocol
    cfg=tiny_config(root,corpus,tmp_path/'pretrain')
    cfg['data']['tokenizer']['global_mode']='none'
    fit(cfg,2)
    ckpt=Path(cfg['run_dir'])/'step0000002.ckpt'
    plan=small_plan(root,tmp_path)
    split=plan['splits']['42']
    split['val']=sorted(split['val']+[split['train'].pop()])
    split['test']=sorted(split['test']+[split['train'].pop()])
    plan['table11'].update(world_size=4,batch_size=768,epochs=2)
    row={'config_id':'full','pretrain_seed':42,'checkpoint':str(ckpt)}
    job=next(j for j in jobs_for(row,plan) if j['kind']=='table11')
    binding=binding_for(job,'four-rank-test',file_sha256(ckpt))
    execute_job(job,plan,binding,'')
    result=verify_job(job,plan,binding).iloc[0]
    assert result.world_size==4 and result.batch_size==768 and result.global_batch_size==3072
    assert result.n_train==50 and result.n_test==41
    assert result.train_samples_per_rank==13 and result.train_steps_per_epoch==1
    state=read_json(job['folder']/'SUCCESS.json')
    pred=pd.read_csv(Path(state['metrics']).parent/'predictions.csv')
    assert len(pred)==41 and pred.object_index.nunique()==41
    best=torch.load(result.best_model_path,map_location='cpu',weights_only=False)
    assert best['world_size']==4 and best['per_gpu_batch_size']==768


def test_hierarchical_summary_uses_three_pretraining_seeds(tmp_path):
    cls,retr=[],[]
    for model in VARIANTS:
        for seed in [42,43,44]:
            for ds in [42,43,44,45,46]:
                for budget in ['5','10','50','all']:
                    score=.5+(seed-42)*.1+(ds-44)*.01
                    cls.append(dict(config_id=model,pretrain_seed=seed,seed=ds,per_class=budget,
                                    test_acc=score,test_macro_f1=score-.01,test_balanced_accuracy=score))
            for transform in ['orig','rotate','scale','reparam','roll']:
                retr.append(dict(config_id=model,pretrain_seed=seed,transform=transform,recall_at_1=.9,map=.6))
    summarize_frames(pd.DataFrame(cls),pd.DataFrame(retr),tmp_path,['5','10','50','all'])
    s=pd.read_csv(tmp_path/'table11_summary.csv')
    assert s.n_pretrain.eq(3).all()
    np.testing.assert_allclose(s.sd,.1)
    assert list(pd.read_csv(tmp_path/'table11_means.csv').columns)==['config_id','5-shot','10-shot','50-shot','全部']
    assert list(pd.read_csv(tmp_path/'table12_means.csv').columns)==['config_id','rotate','scale','reparam','roll','原始 mAP']
