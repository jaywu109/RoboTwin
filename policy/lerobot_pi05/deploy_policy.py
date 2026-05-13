import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add LeRobot to path
current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
robotwin_root = os.path.abspath(os.path.join(parent_directory, "..", ".."))
lerobot_src = os.path.join(robotwin_root, "lerobot_4.4", "src")

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors

class LeRobotPolicyWrapper:
    def __init__(self, pretrained_path: str, pi0_step: int = 50):
        self.pretrained_path = pretrained_path
        self.pi0_step = pi0_step
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading LeRobot policy from: {pretrained_path}")
        if not Path(pretrained_path).is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {pretrained_path}")
        config = PreTrainedConfig.from_pretrained(pretrained_path)
        if getattr(config, "compile_model", False):
            print("Disabling torch.compile for evaluation.")
            config.compile_model = False
        self.policy = PI05Policy.from_pretrained(pretrained_path, config=config)
        
        self.policy.eval()
        self.policy.to(self.device)

        # Set chunk_size for compatibility with eval_policy_parallel.py
        self.chunk_size = self.policy.config.chunk_size
        
        # Load the processors
        # We need preprocessor and postprocessor configured during training
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=pretrained_path
        )
        
        self.instruction = None
        self.reset_obsrvationwindows()

    def set_language(self, instruction: str):
        self.instruction = instruction

    def reset_obsrvationwindows(self):
        self.policy.reset()
        self.instruction = None


def encode_obs(observation):
    """
    Translates RoboTwin SAPIEN observation to LeRobot format.
    SAPIEN images are HWC uint8 [0, 255].
    LeRobot expects CHW float32 [0, 1].
    """
    def prepare_img(img_hwc):
        # Transpose to CHW
        img_chw = np.transpose(img_hwc, (2, 0, 1))
        # Normalize to [0, 1] as float32
        img_tensor = torch.from_numpy(img_chw).float() / 255.0
        return img_tensor

    cam_high = prepare_img(observation["observation"]["head_camera"]["rgb"])
    cam_right = prepare_img(observation["observation"]["right_camera"]["rgb"])
    cam_left = prepare_img(observation["observation"]["left_camera"]["rgb"])

    state = torch.from_numpy(observation["joint_action"]["vector"]).float()

    return {
        "observation.images.cam_high": cam_high,
        "observation.images.cam_right_wrist": cam_right,
        "observation.images.cam_left_wrist": cam_left,
        "observation.state": state
    }


def get_model(usr_args):
    pretrained_path = usr_args.get("pretrained_path")
    if not pretrained_path:
        raise ValueError("pretrained_path must be provided in deploy_policy.yml")
    pi0_step = usr_args.get("pi0_step", 50)
    return LeRobotPolicyWrapper(pretrained_path, pi0_step)


def eval(TASK_ENV, model, observation):
    if model.instruction is None:
        instruction = TASK_ENV.get_instruction()
        model.set_language(instruction)

    # Note: openpi processes sequence of actions, LeRobot processes the same 
    # but the API is slightly different. We encode observation first.
    raw_obs_dict = encode_obs(observation)
    
    # We need to wrap it into the format expected by the preprocessor
    # LeRobot processors expect a dictionary like the one from the dataset
    input_obs = {
        "observation.images.cam_high": raw_obs_dict["observation.images.cam_high"],
        "observation.images.cam_right_wrist": raw_obs_dict["observation.images.cam_right_wrist"],
        "observation.images.cam_left_wrist": raw_obs_dict["observation.images.cam_left_wrist"],
        "observation.state": raw_obs_dict["observation.state"],
        "task": [model.instruction]  # Preprocessor usually expects batched or string depending on setup, but typically list for string tasks
    }
    
    # Preprocess
    preprocessed_obs = model.preprocessor(input_obs)

    # Run policy
    with torch.inference_mode():
        action = model.policy.select_action(preprocessed_obs)
    
    # Postprocess
    postprocessed_action = model.postprocessor(action)
    
    if isinstance(postprocessed_action, dict) and "action" in postprocessed_action:
        action_tensor = postprocessed_action["action"]
    else:
        action_tensor = postprocessed_action
    
    # The output action might have shape (batch, sequence, dim). We extract sequence for batch 0.
    # Convert back to numpy
    action_numpy = action_tensor.cpu().numpy()
    if action_numpy.ndim == 3:  # (batch, seq, dim)
        action_sequence = action_numpy[0]
    elif action_numpy.ndim == 2:  # (seq, dim)
        action_sequence = action_numpy
    else:
        action_sequence = action_numpy

    # Execute up to pi0_step
    actions_to_execute = action_sequence[:model.pi0_step]

    for act in actions_to_execute:
        TASK_ENV.take_action(act)
        # Note: If the policy was history-dependent (e.g. RNN), we might need to 
        # get_obs and select_action at each step. But for Pi0/Diffusion, they predict 
        # a chunk of actions, and we execute them open-loop.


def reset_model(model):
    model.reset_obsrvationwindows()
