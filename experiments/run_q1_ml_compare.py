"""
Run ML baseline comparison for Q1 at a fixed pv_scale.

Models: maddpg, mappo, facmaddpg (+ optional matd3 from checkpoint)
Outputs: results_summary.json + .csv + ml_compare_violation_plot.png

Examples:
  python experiments/run_q1_ml_compare.py --scenario case33_3min_final
  python experiments/run_q1_ml_compare.py --scenario case141_3min_final --save-path exp/q1_case141_compare --train-episodes 200
  python experiments/run_q1_ml_compare.py --scenario case141_3min_final --save-path exp/q1_case141_compare --skip-train --eval-matd3 --matd3-ckpt exp/q1_case141/model_save/var_voltage_control-case141_3min_final-distributed-matd3-l1-pen15/model.pt
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch as th
import yaml
from tensorboardX import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from environments.var_voltage_control.voltage_control_env import VoltageControl
from models.model_registry import Model
from utilities.trainer import PGTrainer
from utilities.util import convert, dict2str, prep_obs, translate_action

METRIC_KEYS = [
    "percentage_of_v_out_of_control",
    "average_voltage_deviation",
    "max_voltage_rise_deviation",
    "max_voltage_drop_deviation",
    "q_loss",
    "total_line_loss",
    "destroy",
    "totally_controllable_ratio",
]

ML_ALGS = ["maddpg", "mappo", "facmaddpg"]
ALL_ALGS = ["matd3", "maddpg", "mappo", "facmaddpg"]


def load_env_config(scenario: str, pv_scale: float, mode: str = "distributed") -> dict:
    with open(ROOT / "args/env_args/var_voltage_control.yaml", "r", encoding="utf-8") as f:
        env_config = yaml.safe_load(f)["env_args"]
    data_path = env_config["data_path"].split("/")
    data_path[-1] = scenario
    env_config["data_path"] = "/".join(data_path)
    env_config["pv_scale"] = float(pv_scale)
    env_config["mode"] = mode
    env_config["voltage_barrier_type"] = "l1"
    if scenario == "case33_3min_final":
        env_config["action_bias"] = 0.0
        env_config["action_scale"] = 0.8
    elif scenario == "case141_3min_final":
        env_config["action_bias"] = 0.0
        env_config["action_scale"] = 0.6
    else:
        env_config["action_bias"] = 0.0
        env_config["action_scale"] = 0.8
    return env_config


def load_alg_config(alg: str, env_config: dict) -> dict:
    with open(ROOT / "args/default.yaml", "r", encoding="utf-8") as f:
        default_cfg = yaml.safe_load(f)
    with open(ROOT / f"args/alg_args/{alg}.yaml", "r", encoding="utf-8") as f:
        alg_cfg = yaml.safe_load(f)["alg_args"]
    alg_cfg["action_scale"] = env_config["action_scale"]
    alg_cfg["action_bias"] = env_config["action_bias"]
    return {**default_cfg, **alg_cfg}


def log_name_for(scenario: str, alg: str, alias: str = "cmp15") -> str:
    return f"var_voltage_control-{scenario}-distributed-{alg}-l1-{alias}"


def make_env(env_config: dict) -> VoltageControl:
    with contextlib.redirect_stdout(io.StringIO()):
        return VoltageControl(env_config)


def make_args(env_config: dict, alg_cfg: dict, env: VoltageControl, overrides: dict):
    cfg = {**alg_cfg, **overrides}
    cfg["agent_num"] = env.get_num_of_agents()
    cfg["obs_size"] = env.get_obs_size()
    cfg["action_dim"] = env.get_total_actions()
    return convert(cfg)


def aggregate_info_steps(info_list: list[dict]) -> dict:
    out = {}
    for k in METRIC_KEYS:
        vals = [float(d[k]) for d in info_list if k in d]
        if vals:
            out[k] = float(np.mean(vals))
            out[k + "_std"] = float(np.std(vals))
    out["mean_reward"] = float(np.mean([float(d.get("reward", 0.0)) for d in info_list]))
    return out


def run_uncontrolled(env: VoltageControl, n_episodes: int, max_steps: int) -> dict:
    n_agents = env.get_num_of_agents()
    zero_action = np.zeros(n_agents, dtype=np.float64)
    rows = []
    for _ in range(n_episodes):
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset()
        for _t in range(max_steps):
            reward, done, info = env.step(zero_action, add_noise=False)
            row = dict(info)
            row["reward"] = reward
            rows.append(row)
            if done:
                break
    return aggregate_info_steps(rows)


def run_policy_eval(env: VoltageControl, behaviour_net, args, n_episodes: int, max_steps: int) -> dict:
    device = th.device("cuda" if th.cuda.is_available() and args.cuda else "cpu")
    behaviour_net = behaviour_net.to(device).eval()
    rows = []
    for _ in range(n_episodes):
        with contextlib.redirect_stdout(io.StringIO()):
            state, _ = env.reset()
        last_hid = behaviour_net.policy_dicts[0].init_hidden()
        for _t in range(max_steps):
            state_ = prep_obs(state).contiguous().view(1, args.agent_num, args.obs_size).to(device)
            action, _, _, _, hid = behaviour_net.get_actions(
                state_,
                status="test",
                exploration=False,
                actions_avail=th.tensor(env.get_avail_actions()),
                target=False,
                last_hid=last_hid,
            )
            _, actual = translate_action(args, action, env)
            reward, done, info = env.step(actual, add_noise=False)
            row = dict(info)
            row["reward"] = reward
            rows.append(row)
            state = env.get_obs()
            last_hid = hid
            if done:
                break
    return aggregate_info_steps(rows)


def eval_from_checkpoint(
    alg: str,
    env_config: dict,
    ckpt_path: Path,
    test_episodes: int,
    max_steps: int,
) -> dict:
    env_eval = make_env(env_config)
    alg_cfg = load_alg_config(alg, env_config)
    args_eval = make_args(
        env_config,
        alg_cfg,
        env_eval,
        {"max_steps": max_steps, "cuda": th.cuda.is_available()},
    )
    model_cls = Model[alg]
    if args_eval.target:
        target_net = model_cls(args_eval)
        net = model_cls(args_eval, target_net)
    else:
        net = model_cls(args_eval)
    map_loc = "cuda" if args_eval.cuda and th.cuda.is_available() else "cpu"
    state = th.load(ckpt_path, map_location=map_loc)
    net.load_state_dict(state["model_state_dict"])
    stats = run_policy_eval(env_eval, net, args_eval, test_episodes, max_steps)
    env_eval.close()
    return stats


def train_and_eval(
    alg: str,
    scenario: str,
    env_config: dict,
    save_path: Path,
    train_episodes: int,
    test_episodes: int,
    max_steps: int,
    alias: str,
    skip_train: bool,
) -> dict:
    log_name = log_name_for(scenario, alg, alias)
    ckpt = save_path / "model_save" / log_name / "model.pt"

    if not skip_train:
        env = make_env(env_config)
        alg_cfg = load_alg_config(alg, env_config)
        args = make_args(
            env_config,
            alg_cfg,
            env,
            {
                "train_episodes_num": train_episodes,
                "save_model_freq": train_episodes,
                "eval_freq": max(5, train_episodes // 5),
                "max_steps": max_steps,
                "cuda": th.cuda.is_available(),
            },
        )
        tb_path = save_path / "tensorboard" / log_name
        model_dir = save_path / "model_save" / log_name
        tb_path.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        logger = SummaryWriter(str(tb_path))

        model_cls = Model[alg]
        trainer = PGTrainer(args, model_cls, env, logger)
        with open(tb_path / "log.txt", "w+", encoding="utf-8") as f:
            f.write(dict2str(dict(alg_cfg), "alg_params") + "\n")
            f.write(dict2str(env_config, "env_params") + "\n")

        print(f"[train] scenario={scenario} alg={alg} episodes={train_episodes}", flush=True)
        for i in range(train_episodes):
            stat = {}
            with contextlib.redirect_stdout(io.StringIO()):
                trainer.run(stat, i)
            trainer.logging(stat)
            if (i + 1) % 10 == 0 or i == train_episodes - 1:
                tv = stat.get("mean_train_percentage_of_v_out_of_control", float("nan"))
                print(f"  {alg}: episode {i+1}/{train_episodes} train_violation={tv}", flush=True)

        th.save({"model_state_dict": trainer.behaviour_net.state_dict()}, ckpt)
        logger.close()
        env.close()
    elif not ckpt.exists():
        raise FileNotFoundError(f"skip-train but checkpoint missing: {ckpt}")

    return eval_from_checkpoint(alg, env_config, ckpt, test_episodes, max_steps)


def upsert_result(results: list[dict], row: dict) -> None:
    results[:] = [
        r
        for r in results
        if not (
            r.get("scenario") == row.get("scenario")
            and r.get("pv_scale") == row["pv_scale"]
            and r.get("method") == row["method"]
        )
    ]
    results.append(row)


def save_results(results: list[dict], out_dir: Path) -> None:
    json_path = out_dir / "results_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    if results:
        keys = list(results[0].keys())
        csv_path = out_dir / "results_summary.csv"
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for row in results:
                f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")


def plot_results(results: list[dict], out_dir: Path, pv_scale: float, scenario: str) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "q1_figures", Path(__file__).resolve().parent / "q1_figures.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    short = "case141" if "141" in scenario else "case33" if "33" in scenario else scenario
    mod.plot_voltage_violation_bars(
        results,
        out_dir / "ml_compare_violation_plot.png",
        mode="method",
        pv_scale=pv_scale,
        title=f"Method comparison: voltage violation rate ({short}, pv_scale={pv_scale})",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        type=str,
        default="case33_3min_final",
        choices=["case33_3min_final", "case141_3min_final", "case322_3min_final"],
    )
    parser.add_argument("--pv-scale", type=float, default=1.5)
    parser.add_argument("--train-episodes", type=int, default=500)
    parser.add_argument("--baseline-episodes", type=int, default=5)
    parser.add_argument("--test-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--save-path", type=str, default="exp/q1_compare_ml")
    parser.add_argument("--alias", type=str, default="cmp500")
    parser.add_argument(
        "--algs",
        type=str,
        nargs="+",
        default=ALL_ALGS,
        help="Default: matd3 maddpg mappo facmaddpg (all 500 ep)",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--eval-matd3", action="store_true")
    parser.add_argument(
        "--matd3-ckpt",
        type=str,
        default="",
        help="MATD3 checkpoint path; default auto for case141 pen15",
    )
    args = parser.parse_args()

    out_dir = ROOT / args.save_path
    out_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = load_env_config(args.scenario, args.pv_scale, mode="distributed")

    results: list[dict] = []
    prev = out_dir / "results_summary.json"
    if prev.exists():
        with open(prev, "r", encoding="utf-8") as f:
            results = json.load(f)

    def make_row(method: str, stats: dict) -> dict:
        return {
            "scenario": args.scenario,
            "pv_scale": args.pv_scale,
            "method": method,
            "train_episodes": args.train_episodes if method != "uncontrolled" else None,
            **stats,
        }

    if not args.skip_baseline:
        env_base = make_env(env_cfg)
        base = run_uncontrolled(env_base, args.baseline_episodes, args.max_steps)
        env_base.close()
        row = make_row("uncontrolled", base)
        upsert_result(results, row)
        save_results(results, out_dir)
        print(f"uncontrolled violation={base['percentage_of_v_out_of_control']*100:.2f}%")

    for alg in args.algs:
        if alg not in ALL_ALGS:
            print(f"[warn] skip unknown alg: {alg}")
            continue
        stats = train_and_eval(
            alg,
            args.scenario,
            env_cfg,
            out_dir,
            args.train_episodes,
            args.test_episodes,
            args.max_steps,
            args.alias,
            args.skip_train,
        )
        row = make_row(alg, stats)
        upsert_result(results, row)
        save_results(results, out_dir)
        print(f"{alg} violation={stats['percentage_of_v_out_of_control']*100:.2f}%")

    if args.eval_matd3:
        if args.matd3_ckpt:
            matd3_ckpt = ROOT / args.matd3_ckpt
        elif args.scenario == "case141_3min_final":
            tag = str(args.pv_scale).replace(".", "")
            matd3_ckpt = (
                ROOT
                / "exp/q1_case141/model_save"
                / f"var_voltage_control-case141_3min_final-distributed-matd3-l1-pen{tag}"
                / "model.pt"
            )
        else:
            tag = str(args.pv_scale).replace(".", "")
            matd3_ckpt = (
                ROOT
                / "exp/q1_fix_A/model_save"
                / f"var_voltage_control-case33_3min_final-distributed-matd3-l1-pen{tag}"
                / "model.pt"
            )
        if not matd3_ckpt.exists():
            print(f"[warn] MATD3 checkpoint not found: {matd3_ckpt}")
        else:
            stats = eval_from_checkpoint(
                "matd3", env_cfg, matd3_ckpt, args.test_episodes, args.max_steps
            )
            row = {
                "scenario": args.scenario,
                "pv_scale": args.pv_scale,
                "method": "matd3",
                "train_episodes": args.train_episodes,
                **stats,
            }
            upsert_result(results, row)
            save_results(results, out_dir)
            print(f"matd3 violation={stats['percentage_of_v_out_of_control']*100:.2f}%")

    plot_results(results, out_dir, args.pv_scale, args.scenario)
    print(f"Done. Results: {out_dir / 'results_summary.json'}")


if __name__ == "__main__":
    main()
