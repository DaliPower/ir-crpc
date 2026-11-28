"""Validate exported count data on actual networks and both planned model interfaces."""
from __future__ import annotations
import argparse
import contextlib
import gc
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandapower as pp
import torch
from experiments.run_revision_pilot import environment_config, file_hash, json_write
from experiments.revision_pv_count_environment import CountVoltageControl, count_environment_config
from experiments.revision_pv_count_export import validate_dataset_manifest
from experiments.run_q1_ml_compare import make_env, make_args, load_alg_config
from experiments.revision_pv_count_plan import count_source_manifest
from models.model_registry import Model


def bus_injection(net, column):
    return net.sgen.groupby('bus')[column].sum().sort_index().to_numpy()


def check_exported_networks(index_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('refusing to overwrite count validation evidence')
    index = json.loads(Path(index_path).read_text(encoding='utf-8'))
    source = count_source_manifest()
    checks, physical, datasets = [], [], {}
    torch.set_num_threads(1)
    for scenario, entry in index.items():
        manifest_path = Path(entry['dataset_manifest'])
        dataset = validate_dataset_manifest(manifest_path)
        datasets[scenario] = {'path': str(manifest_path.resolve()), 'sha256': file_hash(manifest_path)}
        original_cfg = environment_config(scenario, 1901, phase='training', points=480, start_hour=0)
        original_cfg.update(add_noise=False, start_day_candidates=[1])
        count_cfg = count_environment_config(original_cfg, manifest_path)
        with contextlib.redirect_stdout(io.StringIO()):
            original, derived = make_env(original_cfg), CountVoltageControl(count_cfg)
            original.manual_reset(1, 0, 0)
            derived.manual_reset(1, 0, 0)
        residuals = {}
        for env in (original, derived):
            env.steps = 240
            env._set_demand_and_pv(add_noise=False)
            env.powergrid.sgen['q_mvar'] = 0.
            pp.runpp(env.powergrid, init='flat', max_iteration=50, tolerance_mva=1e-10)
        residuals['noiseless_P_per_bus_mw'] = float(np.max(np.abs(bus_injection(original.powergrid,'p_mw')-bus_injection(derived.powergrid,'p_mw'))))
        residuals['zero_Q_voltage_pu'] = float(np.max(np.abs(original.powergrid.res_bus.vm_pu-derived.powergrid.res_bus.vm_pu)))
        original_q = .02*original.s_max*np.where(np.arange(original.n_agents)%2==0,1.,-1.)
        original.powergrid.sgen['q_mvar'] = original_q
        derived.powergrid.sgen['q_mvar'] = [original_q[m['original_agent_id']]*m['share'] for m in dataset['mapping']]
        for env in (original,derived):
            pp.runpp(env.powergrid,init='flat',max_iteration=50,tolerance_mva=1e-10)
        before_reward,before_info = original._calc_reward()
        after_reward,after_info = derived._calc_reward()
        residuals['normalized_total_reward'] = abs(before_reward-after_reward)
        residuals['normalized_Q_penalty'] = abs(before_info['q_loss_weighted']-after_info['q_loss_weighted'])
        residuals['total_abs_Q_mvar'] = abs(before_info['q_loss']*original.n_agents-after_info['total_abs_q_mvar'])
        for env in (original, derived):
            env.rng = np.random.default_rng(82921)
            env._set_demand_and_pv(add_noise=True)
        residuals['noisy_P_per_bus_mw'] = float(np.max(np.abs(bus_injection(original.powergrid,'p_mw')-bus_injection(derived.powergrid,'p_mw'))))
        residuals['noisy_load_P_mw'] = float(np.max(np.abs(original.powergrid.load.p_mw-derived.powergrid.load.p_mw)))
        residuals['noisy_load_Q_mvar'] = float(np.max(np.abs(original.powergrid.load.q_mvar-derived.powergrid.load.q_mvar)))
        residuals['post_noise_RNG_next_draw'] = abs(float(original.rng.standard_normal())-float(derived.rng.standard_normal()))
        if max(residuals.values()) > 1e-8:
            raise AssertionError('actual original/derived electrical or noise equivalence failed')
        # Return to the protocol's midnight observation before checking models.
        with contextlib.redirect_stdout(io.StringIO()):
            derived.manual_reset(1, 0, 0)
        observation = torch.tensor(np.asarray(derived.get_obs()),dtype=torch.float32).unsqueeze(0).repeat(2,1,1)
        for solver in ('matd3_reference','maddpg'):
            algorithm = load_alg_config(solver,count_cfg)
            args = make_args(count_cfg,algorithm,derived,{'cuda':False,'seed':1901,'max_steps':480})
            target = Model[solver](args) if args.target else None
            model = Model[solver](args,target) if args.target else Model[solver](args)
            model.eval()
            with torch.no_grad():
                actions,*_ = model.get_actions(observation,status='test',exploration=False,
                    actions_avail=torch.ones((2,derived.n_agents,1)),target=False,
                    last_hid=torch.zeros((2,derived.n_agents,args.hid_size)))
                values = model.value(observation,actions)
            values = values if isinstance(values,(tuple,list)) else (values,)
            finite = bool(torch.isfinite(actions).all() and all(torch.isfinite(v).all() for v in values))
            if not finite:
                raise AssertionError('count policy/critic contains nonfinite values')
            checks.append({'scenario':scenario,'solver':solver,'agents':derived.n_agents,
                'observation_shape':list(observation.shape),'action_shape':list(actions.shape),
                'critic_shapes':[list(v.shape) for v in values],'finite':finite})
            del model,target
        physical.append({'scenario':scenario,'original_agents':original.n_agents,
            'derived_agents':derived.n_agents,'training_day':1,'physical_snapshot_interval':240,
            'residuals':residuals,'tolerance':1e-8,'serialized_all_timeline_residual':dataset['equivalence']['maximum_residual']})
        original.close()
        derived.close()
        del original,derived,observation
        gc.collect()
        print(json.dumps({'scenario':scenario,'physical_equivalence':'passed','models':'reference + MADDPG finite'}),flush=True)
    if count_source_manifest()['source_sha256'] != source['source_sha256']:
        raise RuntimeError('count source changed during checks')
    report = {'status':'passed','phase':'development','datasets':datasets,'physical_checks':physical,
        'count_q_normalization':'sum_abs_q_over_original_agent_count',
        'model_checks':checks,'source':source,'check_script_sha256':file_hash(Path(__file__)),
        'formal_test_evaluated':False,'performance_claims_allowed':False}
    json_write(output,report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-index',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    check_exported_networks(args.export_index,args.output)


if __name__ == '__main__':
    main()
