import sys
import os
import json
import traceback
import yaml
from datetime import datetime
import importlib
import numpy as np
import threading
import queue
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import argparse

# Add necessary paths
sys.path.append("./")
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError
from generate_episode_instructions import generate_episode_descriptions

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)

# Global lock for SAPIEN initialization (not thread-safe)
_ENV_INIT_LOCK = threading.Lock()

def encode_obs(observation):
    import torch
    def prepare_img(img_hwc):
        img_chw = np.transpose(img_hwc, (2, 0, 1))
        img_tensor = torch.from_numpy(img_chw).float() / 255.0
        return img_tensor

    # Base RoboTwin names
    cam_high = prepare_img(observation["observation"]["head_camera"]["rgb"])
    cam_right = prepare_img(observation["observation"]["right_camera"]["rgb"])
    cam_left = prepare_img(observation["observation"]["left_camera"]["rgb"])
    state = torch.from_numpy(observation["joint_action"]["vector"]).float()

    return {
        "cam_high": cam_high,
        "cam_right_wrist": cam_right,
        "cam_left_wrist": cam_left,
        "state": state
    }

def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except Exception as e:
        print(f"Failed to load task {task_name}: {e}")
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

class ParallelEnv:
    def __init__(self, task_name, args, seed_queue, env_id, num_rollouts_to_do, video_size=None):
        self.task_name = task_name
        self.args = args.copy()
        self.seed_queue = seed_queue
        self.env_id = env_id
        self.num_rollouts_to_do = num_rollouts_to_do
        self.video_size = video_size
        
        self.env = None
        self.lock = threading.Lock()
        
        self.active = False
        self.done = False
        self.current_seed = None
        self.current_ep_num = 0
        self.action_chunk = None
        self.chunk_idx = 0
        
        self.successes = 0
        self.completed_rollouts = 0

    def initialize_env(self):
        """Create the SAPIEN environment instance (does not setup demo yet)"""
        with self.lock:
            self.env = class_decorator(self.task_name)

    def start_next_episode(self):
        """Pops a seed from the queue and resets the environment"""
        if self.completed_rollouts >= self.num_rollouts_to_do:
            self.active = False
            return False

        try:
            seed = self.seed_queue.get(block=False)
        except queue.Empty:
            self.active = False
            return False

        self.current_seed = seed
        self.current_ep_num += 1
        self.action_chunk = None
        self.chunk_idx = 0
        self.done = False
        self.active = True

        # SAPIEN setup is NOT thread-safe, must use global lock
        with _ENV_INIT_LOCK:
            with self.lock:
                try:
                    self.env.setup_demo(now_ep_num=self.current_ep_num, seed=seed, is_test=True, **self.args)
                    episode_info = self.env.info
                except Exception as e:
                    print(f"[Env {self.env_id}] Error during setup on seed {seed}: {e}")
                    self.env.close_env()
                    self.completed_rollouts += 1
                    self.active = False
                    return self.start_next_episode()

        # Start Video Recording if enabled
        if self.args.get("eval_video_save_dir") and self.video_size:
            import subprocess
            video_path = f"{self.args['eval_video_save_dir']}/episode_{seed}.mp4"
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                    "-pixel_format", "rgb24", "-video_size", self.video_size,
                    "-framerate", "10", "-i", "-", "-pix_fmt", "yuv420p",
                    "-vcodec", "libx264", "-crf", "23",
                    video_path,
                ],
                stdin=subprocess.PIPE,
            )
            self.env._set_eval_video_ffmpeg(ffmpeg)

        # Generate Instruction
        try:
            results = generate_episode_descriptions(self.task_name, [episode_info["info"]], 1)
            if results and results[0][self.args["instruction_type"]]:
                instruction = np.random.choice(results[0][self.args["instruction_type"]])
            else:
                # Fallback to full_description if no valid instructions found
                from generate_episode_instructions import load_task_instructions
                task_data = load_task_instructions(self.task_name)
                instruction = task_data.get("full_description", "perform the task")
                print(f"[Env {self.env_id}] Warning: No valid instructions found for seed {seed}, using fallback: {instruction}")
            
            self.env.set_instruction(instruction=instruction)
        except Exception as e:
            print(f"[Env {self.env_id}] Failed to generate instruction for seed {seed}: {e}")
            traceback.print_exc()
            self.env.close_env()
            self.completed_rollouts += 1
            self.active = False
            return self.start_next_episode()

        return True

    def get_obs_and_inst(self):
        with self.lock:
            obs = self.env.get_obs()
            inst = self.env.get_instruction()
            return obs, inst

    def set_action_chunk(self, chunk):
        self.action_chunk = chunk
        self.chunk_idx = 0

    def needs_chunk(self):
        return self.active and (self.action_chunk is None or self.chunk_idx >= len(self.action_chunk))

    def step(self):
        if not self.active or self.done:
            return

        action = self.action_chunk[self.chunk_idx]
        self.chunk_idx += 1

        with self.lock:
            try:
                self.env.take_action(action)
            except Exception as e:
                print(f"[Env {self.env_id}] Error taking action on seed {self.current_seed}: {e}")
                self.done = True

            if self.env.eval_success or self.env.take_action_cnt >= self.env.step_lim:
                self.done = True

    def handle_completion(self, global_envs):
        success = False
        with self.lock:
            if self.args.get("eval_video_save_dir"):
                try:
                    self.env._del_eval_video_ffmpeg()
                except:
                    pass
            
            if self.env.plan_success and self.env.eval_success:
                success = True
                self.successes += 1
            self.completed_rollouts += 1
            self.env.close_env(clear_cache=True)
        
        # Calculate global stats
        total_finished = sum(e.completed_rollouts for e in global_envs)
        total_success = sum(e.successes for e in global_envs)
        total_to_do = sum(e.num_rollouts_to_do for e in global_envs)
        
        status = "Success!" if success else "Fail!"
        print(f"[{self.task_name}] {status} | Seed: {self.current_seed} | Global Progress: {total_finished}/{total_to_do} | Success Rate: {(total_success/total_finished)*100:.1f}%")
        
        # Start next episode if any left
        self.start_next_episode()

    def cleanup(self):
        with self.lock:
            if self.env is not None:
                try:
                    self.env.close_env(clear_cache=True)
                except:
                    pass

def batched_predict(model, obs_list, inst_list):
    import torch
    """Run Policy inference on a batch of observations"""
    # 1. Encode observations
    encoded_obs_list = [encode_obs(obs) for obs in obs_list]
    
    # 2. Map RoboTwin names to model expected names
    # Check if model has a rename map or if we should use camera1/2/3 (SmolVLA)
    # We can inspect model.policy.config.input_features.keys()
    model_keys = model.policy.config.input_features.keys()
    
    input_obs_batch = {}
    
    # Find matching keys in the model for each RoboTwin component
    for model_key in model_keys:
        if "camera1" in model_key or "cam_high" in model_key:
            input_obs_batch[model_key] = torch.stack([obs["cam_high"] for obs in encoded_obs_list])
        elif "camera2" in model_key or "cam_left_wrist" in model_key:
            input_obs_batch[model_key] = torch.stack([obs["cam_left_wrist"] for obs in encoded_obs_list])
        elif "camera3" in model_key or "cam_right_wrist" in model_key:
            input_obs_batch[model_key] = torch.stack([obs["cam_right_wrist"] for obs in encoded_obs_list])
        elif "state" in model_key:
            input_obs_batch[model_key] = torch.stack([obs["state"] for obs in encoded_obs_list])
    
    input_obs_batch["task"] = inst_list

    # 3. Preprocess
    preprocessed_obs = model.preprocessor(input_obs_batch)
    
    # Put tensors on model device
    device = model.device
    for k, v in preprocessed_obs.items():
        if isinstance(v, torch.Tensor):
            preprocessed_obs[k] = v.to(device)

    # 4. Predict Chunk
    with torch.inference_mode():
        # Call predict_action_chunk instead of select_action to bypass the internal queue
        actions = model.policy.predict_action_chunk(preprocessed_obs)
        print(f"DEBUG: Model predicted actions shape (raw): {actions.shape}")
    
    # 5. Postprocess
    # Check postprocessor stats shape
    for step in model.postprocessor.steps:
        if hasattr(step, "stats") and "action" in step.stats:
            print(f"DEBUG: Postprocessor 'action' stats shape: {step.stats['action']['mean'].shape}")
    
    postprocessed_action = model.postprocessor(actions)
    if isinstance(postprocessed_action, dict) and "action" in postprocessed_action:
        action_tensor = postprocessed_action["action"]
    else:
        action_tensor = postprocessed_action
        
    action_numpy = action_tensor.cpu().numpy() # Shape: (batch_size, n_action_steps, action_dim)
    
    # Cut to chunk size limits
    # We use model.chunk_size which is loaded from the policy's config
    chunk_limit = getattr(model, "chunk_size", action_numpy.shape[1])
    
    if action_numpy.ndim == 3:
        chunks = action_numpy[:, :chunk_limit, :]
    else:
        # Fallback if unbatched
        chunks = [action_numpy[:chunk_limit]]
        
    return chunks

def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    
    test_num = usr_args.get("test_num", 50)
    seed_file = usr_args.get("seed_file", None)
    num_workers = int(usr_args.get("num_workers", 5))

    get_model = eval_function_decorator(policy_name, "get_model")

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args.update(usr_args)
    args.pop("seed", None)
    args.pop("num_workers", None)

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

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    args["eval_mode"] = True

    # Setup directories for results and videos
    if usr_args.get("eval_save_path"):
        save_dir = Path(usr_args["eval_save_path"])
    else:
        clean_policy_name = policy_name.replace("policy.", "") + "_parallel"
        save_dir = Path(f"eval_result/{task_name}/{clean_policy_name}/{task_config}/{ckpt_setting}/{current_time.replace(':', '-')}")
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    if usr_args.get("eval_video_log", False):
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        args["eval_video_save_dir"] = save_dir
        print(f"Video logging enabled. Saving to {save_dir}")
    
    # Load Seeds
    if not seed_file or not os.path.exists(seed_file):
        raise FileNotFoundError(f"Seed file not found: {seed_file}")
        
    print(f"Loading seeds from {seed_file}")
    with open(seed_file, "r") as f:
        valid_seeds = json.load(f)
    
    # Slice to test_num
    valid_seeds = valid_seeds[:test_num]
    print(f"Using {len(valid_seeds)} seeds from file.")
    
    # Create Thread-safe Queue
    seed_queue = queue.Queue()
    for s in valid_seeds:
        seed_queue.put(s)

    print(f"============= Parallel Config =============")
    print(f"Task: {task_name}, Config: {task_config}")
    print(f"Test Num: {test_num}, Workers: {num_workers}")
    print("=========================================\n")

    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    # Initialize Environments
    envs = []
    rollouts_per_worker = (test_num + num_workers - 1) // num_workers
    
    video_size = None
    if usr_args.get("eval_video_log", False):
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = f"{camera_config['w']}x{camera_config['h']}"

    for i in range(num_workers):
        # The last workers might have fewer rollouts to do if test_num is not divisible
        worker_rollouts = min(rollouts_per_worker, test_num - (i * rollouts_per_worker))
        if worker_rollouts <= 0:
            break
            
        env_wrapper = ParallelEnv(task_name, args, seed_queue, env_id=i, num_rollouts_to_do=worker_rollouts, video_size=video_size)
        # Initialize instances (safe to do sequentially without lock)
        env_wrapper.initialize_env()
        # Start first episode (uses lock internally)
        env_wrapper.start_next_episode()
        envs.append(env_wrapper)

    # Load Model after environments are initialized to prevent import conflicts
    model = get_model(usr_args)

    # Start Parallel Evaluation Loop
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        while any(env.active for env in envs):
            
            # 1. Identify which envs need a new action chunk
            envs_needing_chunk = [env for env in envs if env.needs_chunk()]
            
            if envs_needing_chunk:
                # Collect observations
                obs_list = []
                inst_list = []
                for env in envs_needing_chunk:
                    obs, inst = env.get_obs_and_inst()
                    obs_list.append(obs)
                    inst_list.append(inst)
                
                # Batched VLM Inference
                chunks = batched_predict(model, obs_list, inst_list)
                
                # Distribute chunks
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
    
    # Cleanup
    for env in envs:
        env.cleanup()
        
    total_successes = sum(env.successes for env in envs)
    total_completed = sum(env.completed_rollouts for env in envs)
    
    print("\n" + "="*50)
    print(f"Parallel Evaluation Finished in {end_time - start_time:.2f} seconds")
    print(f"Total Success: {total_successes} / {total_completed}")
    print(f"Success Rate: {(total_successes/total_completed)*100:.2f}%")
    print("="*50 + "\n")
    
    if save_dir:
        file_path = os.path.join(save_dir, "_result.txt")
        with open(file_path, "w") as file:
            file.write(f"Success Rate: {total_successes}/{total_completed}\n")
            file.write(f"Evaluated Seeds: {valid_seeds}\n")
            file.write(f"Total Time: {end_time - start_time:.2f} seconds\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel Policy Evaluation Fast")
    parser.add_argument("--task_name", type=str, required=True)
    parser.add_argument("--task_config", type=str, required=True)
    parser.add_argument("--ckpt_setting", type=str, required=True)
    parser.add_argument("--policy_name", type=str, required=True)
    parser.add_argument("--instruction_type", type=str, default="seen")
    parser.add_argument("--test_num", type=int, default=50)
    parser.add_argument("--seed_file", type=str, required=True)
    parser.add_argument("--num_workers", type=int, default=5)
    parser.add_argument("--pretrained_path", type=str, required=True)
    parser.add_argument("--eval_video_log", type=str, default="False")
    parser.add_argument("--eval_save_path", type=str, default=None)
    
    # Remaining unknown args handled as dictionary
    args, unknown = parser.parse_known_args()
    
    usr_args = vars(args)
    # Parse overrides
    if "--overrides" in unknown:
        idx = unknown.index("--overrides")
        overrides = unknown[idx+1:]
        for i in range(0, len(overrides), 2):
            key = overrides[i].lstrip("-")
            val = overrides[i+1]
            if val.lower() == 'true': val = True
            elif val.lower() == 'false': val = False
            else:
                try: val = int(val)
                except ValueError:
                    try: val = float(val)
                    except ValueError: pass
            usr_args[key] = val

    # Clean up string bools
    for k, v in usr_args.items():
        if isinstance(v, str):
            if v.lower() == 'true': usr_args[k] = True
            if v.lower() == 'false': usr_args[k] = False

    main(usr_args)
