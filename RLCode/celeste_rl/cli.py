"""Command-line entry points for the benchmark."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import VecMonitor

from .benchmark import SystemSampler, collection_benchmark
from .callbacks import (
    BenchmarkMetricsCallback,
    DecisionBudgetCallback,
    RoomCurriculumCallback,
    TransitionCheckpointCallback,
)
from .evaluation import evaluate_model, evaluate_policy, write_results
from .hyprland import arrange
from .protocol import ACTION_NVECS, action_label
from .sweep import summarize_sweep
from .tasks import BENCHMARK_TASK, Task, task_set
from .vec import COMBINED_ROLLOUT_SIZE, endpoints_from_count, make_vec_env, rollout_steps


def configure_torch(instances: int) -> int:
    physical_cores = psutil_physical_cores()
    threads = max(1, min(6, physical_cores - math.ceil(instances / 2)))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return threads


def psutil_physical_cores() -> int:
    import psutil

    return psutil.cpu_count(logical=False) or 1


def resolve_endpoints(explicit: list[str] | None, instances: int, base_port: int) -> list[str]:
    if explicit:
        if instances != 1 and instances != len(explicit):
            raise ValueError("--instances must match the number of explicit --endpoint values")
        return explicit
    return endpoints_from_count(instances, base_port)


def smoke(endpoints: list[str], tasks: tuple[Task, ...]) -> None:
    env = make_vec_env(endpoints, tasks=(tasks[0],))
    try:
        observation = env.reset()
        print(f"reset: instances={env.num_envs} shape={observation.shape}")
        actions = (
            np.array([1, 1, 0, 0, 0]),
            np.array([2, 1, 0, 0, 0]),
            np.array([2, 1, 1, 0, 0]),
            np.array([2, 1, 0, 1, 0]),
            np.array([1, 0, 0, 0, 1]),
        )
        for action in actions:
            batch = np.repeat(action[None, :], env.num_envs, axis=0)
            _, reward, done, infos = env.step(batch)
            print(
                f"step: action={action_label(action)} reward={reward.tolist()} "
                f"frames={[info['game_frame'] for info in infos]} events={[info['event'] for info in infos]}"
            )
            if bool(np.any(done)):
                break
    finally:
        env.close()


def random_baseline(
    endpoints: list[str], episodes: int, seed: int, output: Path | None, tasks: tuple[Task, ...]
) -> None:
    rng = np.random.default_rng(seed)

    def random_actions(observation: np.ndarray) -> np.ndarray:
        return np.column_stack([rng.integers(n, size=observation.shape[0]) for n in ACTION_NVECS])

    results = [evaluate_policy(random_actions, endpoints, episodes, task) for task in tasks]
    write_results({"tasks": results}, output)


def make_model(env: VecMonitor, seed: int, device: str, tensorboard_log: Path | None) -> PPO:
    return PPO(
        "MultiInputPolicy" if isinstance(env.observation_space, spaces.Dict) else "CnnPolicy",
        env,
        n_steps=rollout_steps(env.num_envs),
        batch_size=64,
        n_epochs=4,
        learning_rate=1e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.003,
        target_kl=0.02,
        seed=seed,
        device=device,
        tensorboard_log=None if tensorboard_log is None else str(tensorboard_log),
        verbose=1,
    )


def learn_once(
    endpoints: list[str],
    total_timesteps: int,
    seed: int,
    device: str,
    tensorboard_log: Path | None,
    tb_log_name: str,
    checkpoints: Path | None = None,
    pid_file: Path | None = None,
    tasks: tuple[Task, ...] = (BENCHMARK_TASK,),
    curriculum_dir: Path | None = None,
    resume_model: Path | None = None,
    goal_conditioned: bool = False,
    goal_reward_scale: float = 0.0,
) -> tuple[PPO, dict[str, Any]]:
    instances = len(endpoints)
    rollout_steps(instances)
    actual_budget = total_timesteps - total_timesteps % instances
    if actual_budget < COMBINED_ROLLOUT_SIZE:
        raise ValueError(f"decision budget must be at least {COMBINED_ROLLOUT_SIZE}")
    threads = configure_torch(instances)
    env = VecMonitor(make_vec_env(
        endpoints,
        tasks=(tasks[0],) if curriculum_dir else tasks,
        goal_conditioned=goal_conditioned,
        goal_reward_scale=goal_reward_scale,
    ))
    model = (
        PPO.load(resume_model, env=env, device=device, tensorboard_log=None if tensorboard_log is None else str(tensorboard_log))
        if resume_model is not None else make_model(env, seed, device, tensorboard_log)
    )
    starting_decisions = model.num_timesteps
    remaining_budget = actual_budget - starting_decisions
    if remaining_budget <= 0:
        env.close()
        raise ValueError(f"resume model already has {starting_decisions} decisions (budget is {actual_budget})")
    metrics = BenchmarkMetricsCallback()
    callbacks: list[Any] = [metrics]
    if checkpoints is not None:
        checkpoint_interval = 25_000 if curriculum_dir is not None else 2_500
        callbacks.append(TransitionCheckpointCallback(checkpoint_interval, checkpoints, f"ppo-seed-{seed}"))
    if curriculum_dir is not None:
        callbacks.append(RoomCurriculumCallback(
            tasks,
            curriculum_dir / "curriculum.json",
            curriculum_dir / "checkpoints",
        ))
    if actual_budget % COMBINED_ROLLOUT_SIZE:
        callbacks.append(DecisionBudgetCallback(actual_budget))
    started = time.monotonic()
    try:
        with SystemSampler(pid_file) as sampler:
            model.learn(
                total_timesteps=remaining_budget,
                callback=CallbackList(callbacks),
                tb_log_name=tb_log_name,
                reset_num_timesteps=resume_model is None,
            )
            elapsed = time.monotonic() - started
        result = metrics.summary(elapsed)
        result.update({
            "requested_decisions": total_timesteps,
            "starting_decisions": starting_decisions,
            "training_decisions": model.num_timesteps,
            "policy_updates_through_decision": (
                model._n_updates // model.n_epochs * COMBINED_ROLLOUT_SIZE
            ),
            "training_seconds": elapsed,
            "instances": instances,
            "n_steps_per_instance": rollout_steps(instances),
            "combined_rollout_size": COMBINED_ROLLOUT_SIZE,
            "torch_threads": threads,
            "device": str(model.device),
            "goal_conditioned": goal_conditioned,
            "goal_reward_scale": goal_reward_scale,
            "utilization": sampler.summary(),
        })
        return model, result
    finally:
        env.close()


def train(
    endpoints: list[str],
    total_timesteps: int,
    output_dir: Path,
    seeds: list[int],
    device: str,
    evaluate_episodes: int,
    pid_file: Path | None,
    tasks: tuple[Task, ...],
    curriculum: bool,
    resume_model: Path | None,
    goal_conditioned: bool,
    goal_reward_scale: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume_model is not None and len(seeds) != 1:
        raise ValueError("--resume-model requires exactly one seed")
    for seed in seeds:
        run_dir = output_dir / f"seed-{seed}"
        model, training = learn_once(
            endpoints,
            total_timesteps,
            seed,
            device,
            output_dir / "tensorboard",
            f"seed-{seed}",
            run_dir / "checkpoints",
            pid_file,
            tasks,
            run_dir if curriculum else None,
            resume_model,
            goal_conditioned,
            goal_reward_scale,
        )
        model_path = run_dir / "final_model"
        model.save(model_path)
        results: dict[str, Any] = {"training": training}
        if evaluate_episodes:
            results["evaluation"] = evaluate_model(
                model_path.with_suffix(".zip"), endpoints, evaluate_episodes, tasks
            )
        write_results(results, run_dir / "evaluation.json")
        if curriculum and evaluate_episodes and not results["evaluation"]["all_tasks_pass_90"]:
            print(f"seed {seed} did not pass every room; later seeds are gated")
            break


def benchmark(
    endpoints: list[str],
    output_dir: Path,
    device: str,
    seed: int,
    warmup_decisions: int,
    measured_decisions: int,
    ppo_decisions: int,
    pid_file: Path | None,
    tasks: tuple[Task, ...],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    collection = collection_benchmark(
        endpoints, warmup_decisions, measured_decisions, seed, pid_file, tasks
    )
    model, ppo = learn_once(
        endpoints,
        ppo_decisions,
        seed,
        device,
        output_dir / "tensorboard",
        f"benchmark-{len(endpoints)}-{device}",
        pid_file=pid_file,
        tasks=tasks,
    )
    model.save(output_dir / "benchmark_model")
    write_results({"collection": collection, "ppo": ppo}, output_dir / "benchmark.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual PPO tasks for Celeste")
    parser.add_argument("--endpoint", action="append", help="repeat for explicit bridge endpoints")
    parser.add_argument("--instances", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=7777)
    parser.add_argument(
        "--task-index",
        type=int,
        help="run only this zero-based task from the selected task set",
    )
    parser.add_argument(
        "--task-set",
        choices=(
            "benchmark",
            "dash",
            "grab",
            "forsaken-rooms",
            "forsaken-segments",
            "forsaken-chapter",
            "control-to-forsaken",
        ),
        default="benchmark",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("smoke")
    random_parser = subparsers.add_parser("random")
    random_parser.add_argument("--episodes", type=int, default=100)
    random_parser.add_argument("--seed", type=int, default=0)
    random_parser.add_argument("--output", type=Path)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--timesteps", type=int)
    train_parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    train_parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    train_parser.add_argument("--device", default="cpu")
    train_parser.add_argument("--evaluate-episodes", type=int, default=100)
    train_parser.add_argument("--pid-file", type=Path)
    train_parser.add_argument("--curriculum", action="store_true")
    train_parser.add_argument("--resume-model", type=Path)
    train_parser.add_argument(
        "--goal-conditioned",
        action="store_true",
        help="condition PPO on the next reviewed checkpoint",
    )
    train_parser.add_argument(
        "--goal-reward-scale",
        type=float,
        default=0.0,
        help="add checkpoint-distance progress reward at this scale (requires --goal-conditioned)",
    )
    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("model", type=Path)
    eval_parser.add_argument("--episodes", type=int, default=100)
    eval_parser.add_argument("--output", type=Path)
    benchmark_parser = subparsers.add_parser("benchmark")
    benchmark_parser.add_argument("--output-dir", type=Path, required=True)
    benchmark_parser.add_argument("--device", default="cpu")
    benchmark_parser.add_argument("--seed", type=int, default=0)
    benchmark_parser.add_argument("--warmup-decisions", type=int, default=512)
    benchmark_parser.add_argument("--measured-decisions", type=int, default=4_096)
    benchmark_parser.add_argument("--ppo-decisions", type=int, default=10_240)
    benchmark_parser.add_argument("--pid-file", type=Path)
    layout_parser = subparsers.add_parser("layout")
    layout_parser.add_argument("--workspace", default="name:celesteRL")
    layout_parser.add_argument("--monitor", default="eDP-1")
    layout_parser.add_argument("--timeout", type=float, default=30.0)
    summarize_parser = subparsers.add_parser("summarize-sweep")
    summarize_parser.add_argument("root", type=Path)
    summarize_parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    endpoints = resolve_endpoints(args.endpoint, args.instances, args.base_port)
    tasks = task_set(args.task_set)
    if args.task_index is not None:
        if not 0 <= args.task_index < len(tasks):
            parser.error(f"--task-index must be between 0 and {len(tasks) - 1}")
        tasks = (tasks[args.task_index],)
    if args.command == "smoke":
        smoke(endpoints, tasks)
    elif args.command == "random":
        random_baseline(endpoints, args.episodes, args.seed, args.output, tasks)
    elif args.command == "train":
        if args.goal_conditioned and any(not task.checkpoints for task in tasks):
            parser.error("--goal-conditioned requires every selected task to have reviewed checkpoints")
        if args.goal_reward_scale < 0:
            parser.error("--goal-reward-scale must be non-negative")
        if args.goal_reward_scale and not args.goal_conditioned:
            parser.error("--goal-reward-scale requires --goal-conditioned")
        curriculum = args.curriculum or (
            args.task_index is None and args.task_set in {"forsaken-rooms", "control-to-forsaken"}
        )
        timesteps = args.timesteps if args.timesteps is not None else (1_000_000 if curriculum else 25_000)
        train(
            endpoints,
            timesteps,
            args.output_dir,
            args.seeds,
            args.device,
            args.evaluate_episodes,
            args.pid_file,
            tasks,
            curriculum,
            args.resume_model,
            args.goal_conditioned,
            args.goal_reward_scale,
        )
    elif args.command == "benchmark":
        benchmark(
            endpoints,
            args.output_dir,
            args.device,
            args.seed,
            args.warmup_decisions,
            args.measured_decisions,
            args.ppo_decisions,
            args.pid_file,
            tasks,
        )
    elif args.command == "layout":
        arrange(args.instances, args.workspace, args.timeout, args.monitor)
    elif args.command == "summarize-sweep":
        summarize_sweep(args.root, args.output)
    else:
        write_results(evaluate_model(args.model, endpoints, args.episodes, tasks), args.output)


if __name__ == "__main__":
    main()
