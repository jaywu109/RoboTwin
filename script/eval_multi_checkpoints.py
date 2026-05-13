import sys
import os
import json
import torch
import yaml
import threading
import queue
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import argparse
import importlib
import numpy as np

# Add necessary paths
sys.path.append("./")
sys.path.append("./policy")
sys.path.append("./description/utils")

from envs import CONFIGS_PATH
from generate_episode_instructions import generate_episode_descriptions
# Import shared logic from the parallel eval script
from script.eval_policy_parallel import ParallelEnv, batched_predict, eval_function_decorator, get_camera_config, get_embodiment_config

def get_embodiment_file(embodiment_type, _embodiment_types):
    robot_file = _embodiment_types[embodiment_type]["file_path"]
    if robot_file is None:
        raise Exception("No embodiment files")
    return robot_file

def run_evaluation_loop(model, envs, seed_queue, num_workers, task_name, test_num):
    """Core evaluation loop for a single checkpoint (modified from eval_policy_parallel.py)"""
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        while any(env.active for env in envs):
            # 1. Identify which envs need a new action chunk
            envs_needing_chunk = [env for env in envs if env.needs_chunk()]
            
            if envs_needing_chunk:
                obs_list = []
                inst_list = []
                for env in envs_needing_chunk:
                    obs, inst = env.get_obs_and_inst()
                    obs_list.append(obs)
                    inst_list.append(inst)
                
                chunks = batched_predict(model, obs_list, inst_list)
                
                for env, chunk in zip(envs_needing_chunk, chunks):
                    env.set_action_chunk(chunk)
            
            # 2. Step all active envs in parallel
            active_envs = [env for env in envs if env.active and not env.needs_chunk()]
            
            def step_env_wrapper(env):
                env.step()
                if env.done:
                    env.handle_completion(envs)

            if active_envs:
                # Map steps to thread pool and wait for all to finish their 1 step
                list(executor.map(step_env_wrapper, active_envs))
                
    end_time = time.time()
    return end_time - start_time

def main():
    parser = argparse.ArgumentParser(description="Multi-Checkpoint Parallel Evaluation")
    parser.add_argument("--variant_path", type=str, required=True, help="Path to the training output directory")
    parser.add_argument("--steps", type=str, nargs="+", required=True, help="List of steps to evaluate")
    parser.add_argument("--task_name", type=str, required=True)
    parser.add_argument("--task_config", type=str, required=True)
    parser.add_argument("--policy_name", type=str, required=True)
    parser.add_argument("--test_num", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--seed_file", type=str, required=True)
    parser.add_argument("--eval_video_log", type=str, default="False")
    parser.add_argument("--pretrained_path", type=str, default=None) # Dummy to avoid errors if passed
    
    args, unknown = parser.parse_known_args()
    usr_args = vars(args)

    # Clean up string bools
    for k, v in usr_args.items():
        if isinstance(v, str):
            if v.lower() == 'true': usr_args[k] = True
            if v.lower() == 'false': usr_args[k] = False

    # 1. Setup Base Configurations
    task_config_path = f"./task_config/{args.task_config}.yml"
    with open(task_config_path, "r", encoding="utf-8") as f:
        task_args = yaml.load(f, Loader=yaml.FullLoader)
    
    task_args.update(usr_args)
    
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f, Loader=yaml.FullLoader)
    
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f, Loader=yaml.FullLoader)

    emb_type = task_args.get("embodiment")
    task_args["left_robot_file"] = get_embodiment_file(emb_type[0], _embodiment_types)
    if len(emb_type) == 1:
        task_args["right_robot_file"] = task_args["left_robot_file"]
        task_args["dual_arm_embodied"] = True
    else:
        task_args["right_robot_file"] = get_embodiment_file(emb_type[1], _embodiment_types)
        task_args["dual_arm_embodied"] = False

    task_args["left_embodiment_config"] = get_embodiment_config(task_args["left_robot_file"])
    task_args["right_embodiment_config"] = get_embodiment_config(task_args["right_robot_file"])
    task_args["left_arm_dim"] = len(task_args["left_embodiment_config"]["arm_joints_name"][0])
    task_args["right_arm_dim"] = len(task_args["right_embodiment_config"]["arm_joints_name"][1])
    task_args["instruction_type"] = "unseen"
    task_args["eval_mode"] = True

    # 2. Initialize Environments ONCE
    print("\n>>> INITIALIZING ENVIRONMENTS (One-time setup) <<<")
    envs = []
    rollouts_per_worker = (args.test_num + args.num_workers - 1) // args.num_workers
    
    video_size = None
    if usr_args["eval_video_log"]:
        cam_conf = _camera_config[task_args["camera"]["head_camera_type"]]
        video_size = f"{cam_conf['w']}x{cam_conf['h']}"

    # We initialize the envs but don't start episodes yet because we need the seeds later
    for i in range(args.num_workers):
        worker_rollouts = min(rollouts_per_worker, args.test_num - (i * rollouts_per_worker))
        if worker_rollouts <= 0: break
        env_wrapper = ParallelEnv(args.task_name, task_args, None, env_id=i, num_rollouts_to_do=worker_rollouts, video_size=video_size)
        env_wrapper.initialize_env()
        envs.append(env_wrapper)

    # 3. Loop Over Checkpoints
    summary_results = []
    get_model_func = eval_function_decorator(args.policy_name, "get_model")

    for step in args.steps:
        ckpt_path = Path(args.variant_path) / "checkpoints" / step / "pretrained_model"
        if not ckpt_path.exists():
            print(f"\n!!! Skipping Step {step}: Not found at {ckpt_path}")
            continue

        print(f"\n" + "="*60)
        print(f">>> EVALUATING STEP {step} <<<")
        print(f"Checkpoint: {ckpt_path}")
        print("="*60)

        # Update paths for this checkpoint
        save_dir = Path(f"eval_result/{args.task_name}/{Path(args.variant_path).name}/{step}")
        save_dir.mkdir(parents=True, exist_ok=True)
        task_args["eval_save_path"] = str(save_dir)
        if usr_args["eval_video_log"]:
            task_args["eval_video_save_dir"] = str(save_dir)

        # Load Seeds specifically for this run
        with open(args.seed_file, "r") as f:
            valid_seeds = json.load(f)[:args.test_num]
        seed_queue = queue.Queue()
        for s in valid_seeds: seed_queue.put(s)

        # Reset Environment Wrappers for the new model
        for env in envs:
            env.seed_queue = seed_queue
            env.successes = 0
            env.completed_rollouts = 0
            # Update args in case save paths changed
            env.args = task_args.copy()
            env.start_next_episode()

        # Load Model
        task_args["pretrained_path"] = str(ckpt_path)
        task_args["ckpt_setting"] = step
        model = get_model_func(task_args)

        # Run Eval
        elapsed = run_evaluation_loop(model, envs, seed_queue, args.num_workers, args.task_name, args.test_num)

        # Results
        total_successes = sum(e.successes for e in envs)
        total_completed = sum(e.completed_rollouts for e in envs)
        success_rate = (total_successes / total_completed) * 100 if total_completed > 0 else 0
        print(f"\nStep {step} Results: {total_successes}/{total_completed} | Success Rate: {success_rate:.1f}% | Time: {elapsed:.2f}s")

        # Save to file
        with open(save_dir / "_result.txt", "w") as f:
            f.write(f"Success Rate: {total_successes}/{total_completed}\n")
            f.write(f"Total Time: {elapsed:.2f} seconds\n")

        summary_results.append((step, f"{total_successes}/{total_completed}"))

        # Cleanup Model to free VRAM
        del model
        torch.cuda.empty_cache()
        time.sleep(2)

    # 4. Final Summary
    print("\n" + "="*30)
    print("FINAL MULTI-CHECKPOINT SUMMARY")
    print("Step | Success Rate")
    print("-" * 30)
    for step, res in summary_results:
        print(f"{step} | {res}")
    print("="*30)

if __name__ == "__main__":
    main()
