"""Round-trip actual development count checkpoints without adding training steps."""
from __future__ import annotations
import argparse
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from experiments.revision_pv_count_queue import read_json,verify_training_artifacts
from experiments.revision_pv_count_plan import validate_count_plan,count_source_manifest
from experiments.revision_pv_count_environment import CountScenarioTrainingEnv
from experiments.revision_scenario_pool import ScenarioSampler
from experiments.revision_checkpointing import load_training_checkpoint,save_training_checkpoint
from experiments.run_revision_pilot import json_write,file_hash
from utilities.util import convert
from utilities.trainer import PGTrainer
from models.model_registry import Model


def identical(a,b):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and torch.equal(a,b)
    elif isinstance(a,np.ndarray):
        np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            identical(a[key],b[key])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for left,right in zip(a,b):
            identical(left,right)
    else:
        assert a==b


def check(plan_path,training_root,output):
    output=Path(output)
    if output.exists():
        raise FileExistsError('checkpoint audit output already exists')
    plan=read_json(plan_path)
    validate_count_plan(plan)
    if plan['protocol']['phase']!='development':
        raise ValueError('this audit is only for completed development smoke checkpoints')
    output.mkdir(parents=True)
    records=[]
    torch.set_num_threads(1)
    for run in plan['runs']:
        directory=Path(training_root)/run['run_id']
        hashes=verify_training_artifacts(directory,run,plan)
        manifest=read_json(directory/'manifest.json')
        effective=read_json(directory/'effective_configuration.json')
        pool=read_json(plan['pools'][run['scenario']]['path'])
        sampler=ScenarioSampler(pool['rows'],run['sampling'],manifest['scenario_sampler_seed'],
            mixture=plan['protocol']['risk_mixture'])
        with contextlib.redirect_stdout(io.StringIO()):
            env=CountScenarioTrainingEnv(manifest['train_environment'],sampler)
            trainer=PGTrainer(convert(effective['args']),Model[run['solver']],env,
                SimpleNamespace(add_scalar=lambda *args:None))
        original_path=directory/'training_state.pt'
        original=torch.load(original_path,map_location='cpu',weights_only=False)
        try:
            progress=load_training_checkpoint(original_path,trainer,expected_metadata=original['metadata'])
            for key,value in original['metadata'].items():
                assert manifest[key]==value
            roundtrip=output/(run['run_id']+'_roundtrip.pt')
            save_training_checkpoint(roundtrip,trainer,progress=progress,metadata=original['metadata'])
            restored=torch.load(roundtrip,map_location='cpu',weights_only=False)
            identical(original,restored)
            assert trainer.steps==plan['protocol']['training_steps']
            reference=ScenarioSampler(pool['rows'],run['sampling'],0,mixture=plan['protocol']['risk_mixture'])
            reference.load_state_dict(original['environment']['custom']['sampler'])
            next_expected=reference.sample()
            assert sampler.sample()==next_expected
            if verify_training_artifacts(directory,run,plan)!=hashes:
                raise RuntimeError('source training artifacts changed during checkpoint audit')
            from experiments.revision_pv_count_evaluation import load_count_policy
            model,args,_,_=load_count_policy(directory,plan,cpu=False)
            device=torch.device('cuda' if args.cuda else 'cpu')
            with torch.no_grad():
                action,*_=model.get_actions(torch.zeros((1,args.agent_num,args.obs_size),device=device),
                    status='test',exploration=False,actions_avail=torch.ones((1,args.agent_num,1),device=device),
                    target=False,last_hid=torch.zeros((1,args.agent_num,args.hid_size),device=device))
            assert torch.isfinite(action).all() and {p.device.type for p in model.parameters()}=={device.type}
            records.append({'run_id':run['run_id'],'steps':trainer.steps,
                'all_checkpoint_fields_semantically_identical':True,'next_scenario_identical':True,
                'checkpoint_sha256':file_hash(original_path),'roundtrip_sha256':file_hash(roundtrip),
                'checkpoint_path':str(original_path.resolve()),'roundtrip_path':str(roundtrip.resolve()),
                'model_optimizers_replay_RNG_sampler_selected_best_restored':True,
                'independent_count_policy_loader_forward_device':device.type,
                'loaded_policy_forward_finite':True})
        finally:
            env.close()
    report={'status':'passed','phase':'development','additional_training_interactions':0,
        'records':records,'source':count_source_manifest(),'check_script_sha256':file_hash(Path(__file__))}
    json_write(output/'checkpoint_check.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--training-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(args.plan,args.training_root,args.output)


if __name__=='__main__':
    main()
