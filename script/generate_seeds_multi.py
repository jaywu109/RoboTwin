import sys
import os
import json
import yaml
import importlib
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

# Add necessary paths
sys.path.append("./")
sys.path.append("./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH

def get_env_instance(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except Exception as e:
        print(f"Error loading task {task_name}: {e}")
        return None
    return env_instance

def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args

def setup_task_args(task_name, task_config):
    # Load task config
    config_path = f"./task_config/{task_config}.yml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Task config file not found: {config_path}")
        
    with open(config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    
    args['task_name'] = task_name
    args["task_config"] = task_config
    
    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    if not os.path.exists(embodiment_config_path):
        raise FileNotFoundError(f"Embodiment config file not found: {embodiment_config_path}")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise Exception(f"No embodiment files for {embodiment_type}")
        return robot_file

    camera_config_path = os.path.join(CONFIGS_PATH, "_camera_config.yml")
    if not os.path.exists(camera_config_path):
        raise FileNotFoundError(f"Camera config file not found: {camera_config_path}")

    with open(camera_config_path, "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise Exception("embodiment items should be 1 or 3")

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])
    
    return args

def main():
    parser = argparse.ArgumentParser(description="Multi-task sequential seed generation")
    parser.add_argument("--tasks", type=str, required=True, help="Comma separated task names")
    parser.add_argument("--task_config", type=str, default="demo_clean")
    parser.add_argument("--test_num", type=int, default=50)
    parser.add_argument("--start_seed", type=int, default=100000)
    args_cmd = parser.parse_args()

    task_list = [t.strip() for t in args_cmd.tasks.split(",")]
    
    print(f"Sequential Seed Generation Pipeline")
    print(f"Tasks: {task_list}")
    print(f"Config: {args_cmd.task_config}")
    print(f"Target seeds per task: {args_cmd.test_num}")
    print(f"------------------------------------")

    for task_name in task_list:
        try:
            print(f"\n\033[34m[PROCESS] Task: {task_name}\033[0m")
            
            task_args = setup_task_args(task_name, args_cmd.task_config)
            TASK_ENV = get_env_instance(task_name)
            
            if TASK_ENV is None:
                print(f"\033[91m[ERROR] Could not initialize environment for {task_name}. Skipping.\033[0m")
                continue
                
            succ_count = 0
            now_id = 0
            now_seed = args_cmd.start_seed
            successful_seeds = []
            
            # Disable rendering for seed generation speedup
            render_freq = task_args.get("render_freq", 0)
            task_args["render_freq"] = 0
            
            while succ_count < args_cmd.test_num:
                try:
                    # setup_demo might fail if seed is very bad
                    TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **task_args)
                    TASK_ENV.play_once()
                    TASK_ENV.close_env()
                    
                    if TASK_ENV.plan_success and TASK_ENV.check_success():
                        successful_seeds.append(now_seed)
                        succ_count += 1
                        print(f"  > Found solvable seed: {now_seed} ({succ_count}/{args_cmd.test_num})")
                    
                except Exception as e:
                    # Some seeds might cause simulation crashes or errors
                    # print(f"  ! Error on seed {now_seed}: {e}")
                    TASK_ENV.close_env()
                
                now_seed += 1
                now_id += 1
            
            # Save seeds
            seed_file = f"eval_result/seeds/{task_name}/{args_cmd.task_config}.json"
            Path(seed_file).parent.mkdir(parents=True, exist_ok=True)
            with open(seed_file, "w") as f:
                json.dump(successful_seeds, f)
            print(f"\033[92m[SUCCESS] Saved {len(successful_seeds)} seeds to {seed_file}\033[0m")
            
            # Explicitly cleanup environment instance
            del TASK_ENV
            
        except Exception as e:
            print(f"\033[91m[FATAL] Failed to process task {task_name}: {e}\033[0m")
            import traceback
            traceback.print_exc()

    print(f"\n\033[32mAll tasks completed!\033[0m")

if __name__ == "__main__":
    main()
