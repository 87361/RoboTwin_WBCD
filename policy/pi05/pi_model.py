#!/home/lin/software/miniconda3/envs/aloha/bin/python
# -- coding: UTF-8
"""
#!/usr/bin/python3
"""
import json
import sys
import jax
import numpy as np
from openpi.models import model as _model
from openpi.policies import aloha_policy
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader

import cv2
from PIL import Image

from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader

# 训练数据的期望范围（来自 norm_stats.json）
EXPECTED_STATE_MIN = -1.8  # radians
EXPECTED_STATE_MAX = 2.1   # radians
EXPECTED_ACTION_DELTA_MAX = 0.5  # delta actions 通常很小


class PI0:

    def __init__(self, train_config_name, model_name, checkpoint_id, pi0_step):
        self.train_config_name = train_config_name
        self.model_name = model_name
        self.checkpoint_id = checkpoint_id
        self._step_counter = 0  # 全局 step 计数器

        config = _config.get_config(self.train_config_name)
        self.policy = _policy_config.create_trained_policy(
            config,
            f"policy/pi05/checkpoints/{self.train_config_name}/{self.model_name}/{self.checkpoint_id}",
            )
        print("=" * 60)
        print("[PI0] Model loaded successfully!")
        print(f"[PI0] Config: {self.train_config_name}")
        print(f"[PI0] Expected state range: [{EXPECTED_STATE_MIN}, {EXPECTED_STATE_MAX}] radians")
        print(f"[PI0] IMPORTANT: NO unit conversion - all values in RADIANS")
        print("=" * 60)
        self.img_size = (224, 224)
        self.observation_window = None
        self.pi0_step = pi0_step

    def set_img_size(self, img_size):
        self.img_size = img_size

    def set_language(self, instruction):
        self.instruction = instruction
        self._step_counter = 0  # 新 episode 重置计数器
        print(f"[PI0] ========== NEW EPISODE ==========")
        print(f"[PI0] Instruction: {instruction}")

    def update_observation_window(self, img_arr, state):
        self._step_counter += 1
        print(f"[PI0] ===== update_observation_window (step={self._step_counter}) =====")
        print(f"[PI0] img shapes: {[x.shape for x in img_arr]}, state len={len(state)}")
        
        img_front, img_right, img_left, puppet_arm = (
            img_arr[0],
            img_arr[1],
            img_arr[2],
            state,
        )
        
        # CRITICAL: NO unit conversion!
        # RoboTwin returns radians, training data is in radians
        state = np.array(state, dtype=np.float32)
        
        # 检查 state 是否在预期范围内
        state_min, state_max = state.min(), state.max()
        print(f"[PI0] RECEIVED state: range=[{state_min:.6f}, {state_max:.6f}]")
        print(f"[PI0] RECEIVED state values: {state}")
        
        if state_min < EXPECTED_STATE_MIN - 1.0 or state_max > EXPECTED_STATE_MAX + 1.0:
            print(f"[PI0] !!! WARNING !!! State out of expected range!")
            print(f"[PI0] Expected: [{EXPECTED_STATE_MIN}, {EXPECTED_STATE_MAX}] radians")
            print(f"[PI0] Actual: [{state_min:.4f}, {state_max:.4f}]")
            if abs(state_max) > 10:
                print(f"[PI0] !!! CRITICAL: State values > 10, likely WRONG UNIT (degrees instead of radians)!")
        
        # Resize to 640x480 to match training data processing
        img_front = cv2.resize(img_front, (640, 480))
        img_right = cv2.resize(img_right, (640, 480))
        img_left = cv2.resize(img_left, (640, 480))
        
        # Transpose HWC -> CHW (AlohaInputs will convert back to HWC)
        img_front = np.transpose(img_front, (2, 0, 1))
        img_right = np.transpose(img_right, (2, 0, 1))
        img_left = np.transpose(img_left, (2, 0, 1))

        self.observation_window = {
            "state": state,
            "images": {
                "cam_high": img_front,
                "cam_left_wrist": img_left,
                "cam_right_wrist": img_right,
            },
            "prompt": self.instruction,
        }

    def get_action(self):
        assert self.observation_window is not None, "update observation_window first!"
        
        print(f"[PI0] ===== get_action (step={self._step_counter}) =====")
        
        # Debug: print input data format and range
        state = self.observation_window["state"]
        print(f"[PI0] INPUT state: shape={state.shape}, dtype={state.dtype}")
        print(f"[PI0] INPUT state: range=[{state.min():.6f}, {state.max():.6f}]")
        print(f"[PI0] INPUT state values: {state}")
        
        for cam_name, img in self.observation_window["images"].items():
            print(f"[PI0] INPUT {cam_name}: shape={img.shape}, dtype={img.dtype}, range=[{img.min()}, {img.max()}]")
        
        result = self.policy.infer(self.observation_window)
        # NOTE: policy.infer() already applies AbsoluteActions transform via output_transforms
        # (defined in policy_config.py), so result["actions"] is already absolute actions.
        # DO NOT convert delta to absolute again - that would cause double conversion!
        actions = result["actions"].copy()
        
        # Debug: print model output (already absolute actions)
        print(f"[PI0] OUTPUT actions: shape={actions.shape}, dtype={actions.dtype}")
        print(f"[PI0] OUTPUT actions: range=[{actions.min():.6f}, {actions.max():.6f}]")
        print(f"[PI0] OUTPUT actions[0]: {actions[0]}")
        
        # 检查 action 是否在合理范围内
        if abs(actions.max()) > 3 or abs(actions.min()) > 3:
            print(f"[PI0] !!! WARNING !!! Actions out of normal range [-3, +3] radians!")
            print(f"[PI0] Action range: [{actions.min():.4f}, {actions.max():.4f}]")
        
        print(f"[PI0] Returning {len(actions)} action steps")
        return actions

    def reset_obsrvationwindows(self):
        self.instruction = None
        self.observation_window = None
        self._step_counter = 0
        print("[PI0] Reset observation window and instruction")

    def reset_model(self):
        """别名，供 policy_model_server 的 reset_model 调用"""
        self.reset_obsrvationwindows()
