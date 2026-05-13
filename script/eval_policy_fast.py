import sys
import os
import subprocess
import json
from pathlib import Path
from collections import deque
import traceback
import yaml
from datetime import datetime
import importlib
import argparse
import numpy as np

# Add necessary paths
sys.path.append("./")
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError
from generate_episode_instructions import *

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)

def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance

def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e

def get_camera_config(camera_type):
    camera_config_path = os.path.join(parent_directory, "../task_config/_camera_config.yml")
    assert os.path.isfile(camera_config_path), "task config file is missing"
    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]

def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args

def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    
    # New arguments
    mode = usr_args.get("mode", "standard")
    test_num = usr_args.get("test_num", 50)
    seed_file = usr_args.get("seed_file", None)

    save_dir = None
    video_save_dir = None
    video_size = None

    get_model = eval_function_decorator(policy_name, "get_model")

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    
    # Apply user overrides to the loaded task config
    args.update(usr_args)
    # Remove 'seed' from args to avoid double-passing it to setup_demo
    args.pop("seed", None)

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise Exception("No embodiment files")
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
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

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    save_dir = Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{current_time.replace(':', '-')}")
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.get("eval_video_log", False) and mode != "generate_seeds":
        video_save_dir = save_dir
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        video_save_dir.mkdir(parents=True, exist_ok=True)
        args["eval_video_save_dir"] = video_save_dir

    # Output config
    print(f"============= Config (Mode: {mode}) =============")
    print(f"Task: {task_name}, Config: {task_config}")
    print(f"Test Num: {test_num}")
    print("==================================\n")

    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]
    st_seed = 100000 * (1 + seed)
    
    # Load model only if needed
    model = None
    if mode != "generate_seeds":
        model = get_model(usr_args)

    eval_policy_fast(task_name,
                     TASK_ENV,
                     args,
                     model,
                     st_seed,
                     mode=mode,
                     test_num=test_num,
                     video_size=video_size,
                     instruction_type=instruction_type,
                     save_dir=save_dir,
                     seed_file=seed_file)

def eval_policy_fast(task_name,
                    TASK_ENV,
                    args,
                    model,
                    st_seed,
                    mode="standard",
                    test_num=50,
                    video_size=None,
                    instruction_type=None,
                    save_dir=None,
                    seed_file=None):
    
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0
    now_id = 0
    succ_count = 0
    
    policy_name = args["policy_name"]
    eval_func = None
    reset_func = None
    if model:
        eval_func = eval_function_decorator(policy_name, "eval")
        reset_func = eval_function_decorator(policy_name, "reset_model")

    now_seed = st_seed
    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True

    # Seed handling
    saved_seeds = []
    if mode == "eval_with_seeds":
        if not seed_file:
            seed_file = f"eval_result/seeds/{task_name}/{args['task_config']}.json"
        
        print(f"Loading seeds from {seed_file}")
        with open(seed_file, "r") as f:
            saved_seeds = json.load(f)
        test_num = min(test_num, len(saved_seeds))
        print(f"Using {test_num} seeds from file.")

    successful_seeds = []

    while succ_count < test_num:
        if mode == "eval_with_seeds":
            now_seed = saved_seeds[succ_count]
        
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        # Step 1: Expert Check / Seed Validation
        expert_check = (mode == "standard" or mode == "generate_seeds")
        
        if expert_check:
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = TASK_ENV.play_once()
                TASK_ENV.close_env()
                
                if not (TASK_ENV.plan_success and TASK_ENV.check_success()):
                    if mode == "generate_seeds":
                        print(f"Seed {now_seed} failed expert check, skipping...")
                    now_seed += 1
                    args["render_freq"] = render_freq
                    continue
                
                if mode == "generate_seeds":
                    successful_seeds.append(now_seed)
                    succ_count += 1
                    print(f"Found solvable seed: {now_seed} ({succ_count}/{test_num})")
                    now_seed += 1
                    args["render_freq"] = render_freq
                    if succ_count >= test_num:
                        break
                    continue

            except Exception as e:
                print(f"Error during expert check on seed {now_seed}: {e}")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                continue
        else:
            # In eval_with_seeds mode, we still need the instruction.
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = TASK_ENV.info
            except Exception as e:
                print(f"Error during setup on seed {now_seed}: {e}")
                TASK_ENV.close_env()
                succ_count += 1 # Move to next seed anyway
                continue

        # Step 2: Policy Evaluation
        args["render_freq"] = render_freq
        
        if mode == "standard":
             TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)

        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
        instruction = np.random.choice(results[0][instruction_type])
        TASK_ENV.set_instruction(instruction=instruction)

        # Video Setup
        if args.get("eval_video_save_dir") and mode != "generate_seeds":
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                    "-pixel_format", "rgb24", "-video_size", video_size,
                    "-framerate", "10", "-i", "-", "-pix_fmt", "yuv420p",
                    "-vcodec", "libx264", "-crf", "23",
                    f"{args['eval_video_save_dir']}/episode{TASK_ENV.test_num}.mp4",
                ],
                stdin=subprocess.PIPE,
            )
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

        succ = False
        reset_func(model)
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            observation = TASK_ENV.get_obs()
            eval_func(TASK_ENV, model, observation)
            if TASK_ENV.eval_success:
                succ = True
                break
        
        if args.get("eval_video_save_dir") and mode != "generate_seeds":
            TASK_ENV._del_eval_video_ffmpeg()

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_count + 1) % clear_cache_freq == 0))
        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1
        succ_count += 1
        
        print(
            f"\033[93m{task_name}\033[0m | Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
        )
        if mode == "standard":
            now_seed += 1

    # Finalize
    if mode == "generate_seeds":
        if not seed_file:
            seed_file = f"eval_result/seeds/{task_name}/{args['task_config']}.json"
        Path(seed_file).parent.mkdir(parents=True, exist_ok=True)
        with open(seed_file, "w") as f:
            json.dump(successful_seeds, f)
        print(f"Saved {len(successful_seeds)} seeds to {seed_file}")
    
    if save_dir:
        file_path = os.path.join(save_dir, f"_result.txt")
        with open(file_path, "w") as file:
            file.write(f"Success Rate: {TASK_ENV.suc}/{TASK_ENV.test_num}\n")
            if mode == 'eval_with_seeds':
                file.write(f"Seeds: {saved_seeds}\n")
            elif mode == 'generate_seeds':
                file.write(f"Seeds: {successful_seeds}\n")

def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["standard", "generate_seeds", "eval_with_seeds"], default="standard")
    parser.add_argument("--test_num", type=int, default=50)
    parser.add_argument("--seed_file", type=str, default=None)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)
    
    config["mode"] = args.mode
    config["test_num"] = args.test_num
    config["seed_file"] = args.seed_file

    return config

if __name__ == "__main__":
    usr_args = parse_args_and_config()
    main(usr_args)
