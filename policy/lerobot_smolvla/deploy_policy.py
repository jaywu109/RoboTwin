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
sys.path.append(lerobot_src)

import json
from peft import PeftConfig, PeftModel
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.factory import make_pre_post_processors

class LeRobotSmolVLAPolicyWrapper:
    def __init__(self, pretrained_path: str, chunk_size: int = 50):
        self.pretrained_path = pretrained_path
        self.chunk_size = chunk_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load config and fix the "type" field issue for draccus
        with open(os.path.join(pretrained_path, "config.json"), "r") as f:
            config_dict = json.load(f)
        
        # Remove "type" if it exists, as SmolVLAConfig doesn't have this field
        config_dict.pop("type", None)
        
        import draccus
        config = draccus.decode(SmolVLAConfig, config_dict)
        config.device = self.device
        
        # Force disable compilation during evaluation for faster startup
        config.compile_model = False
        
        # Check if this is a PEFT model
        self.use_peft = config_dict.get("use_peft", False)
        
        if self.use_peft:
            print(f"Loading PEFT model from: {pretrained_path}")
            peft_config = PeftConfig.from_pretrained(pretrained_path)
            base_model_id = peft_config.base_model_name_or_path or "lerobot/smolvla_base"
            base_policy = SmolVLAPolicy.from_pretrained(base_model_id, config=config)
            self.policy = PeftModel.from_pretrained(base_policy, pretrained_path, config=peft_config)
        else:
            print(f"Loading Full model from: {pretrained_path}")
            self.policy = SmolVLAPolicy(config)
            # Use safetensors if available, otherwise fallback to torch.load
            weight_path = os.path.join(pretrained_path, "model.safetensors")
            if os.path.exists(weight_path):
                from safetensors.torch import load_file
                state_dict = load_file(weight_path)
            else:
                state_dict = torch.load(os.path.join(pretrained_path, "pytorch_model.bin"), map_location="cpu")
            self.policy.load_state_dict(state_dict)

        self.policy.eval()
        self.policy.to(self.device)
        
        # Load the processors
        # We still use the processors from the checkpoint path
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=pretrained_path
        )
        
        # Check if we need to rename cameras based on how it was trained
        # SmolVLA training script uses:
        # cam_high -> camera1
        # cam_left_wrist -> camera2
        # cam_right_wrist -> camera3
        # The preprocessor will expect these names if they were in the training config.
        
        self.instruction = None
        self.reset()

    def set_language(self, instruction: str):
        self.instruction = instruction

    def reset(self):
        self.policy.reset()
        self.instruction = None

def get_model(usr_args):
    pretrained_path = usr_args.get("pretrained_path")
    if not pretrained_path:
        raise ValueError("pretrained_path must be provided")
    chunk_size = usr_args.get("chunk_size", 50)
    return LeRobotSmolVLAPolicyWrapper(pretrained_path, chunk_size)
