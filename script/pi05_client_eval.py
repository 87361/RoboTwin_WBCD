"""
pi05 客户端侧 eval 逻辑，无 openpi/jax 等依赖。
用于 RoboTwin 仿真环境通过 ModelClient 连接远程推理服务时，
仅需 numpy，不导入 policy.pi05。
"""
from datetime import datetime
import numpy as np

# 全局计数器，用于追踪 step
_global_step_counter = 0


def _ts():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def encode_obs(observation, step_id=None):
    """将 RoboTwin 观测编码为 pi05 模型输入格式"""
    input_rgb_arr = [
        observation["observation"]["head_camera"]["rgb"],
        observation["observation"]["right_camera"]["rgb"],
        observation["observation"]["left_camera"]["rgb"],
    ]
    input_state = observation["joint_action"]["vector"]
    
    # DEBUG: 打印 RoboTwin 返回的原始 state
    state_arr = np.array(input_state)
    print(f"[{_ts()}] [ClientEval] step={step_id} RAW state from RoboTwin:")
    print(f"    range=[{state_arr.min():.6f}, {state_arr.max():.6f}]")
    print(f"    values={state_arr}")
    print(f"    Expected range (training data): [-1.7, +2.0] radians")
    
    return input_rgb_arr, input_state


def eval(TASK_ENV, model, observation):
    """pi05 eval：获取指令、更新观测、取动作、执行。model 为 ModelClient。"""
    global _global_step_counter
    
    if model.observation_window is None:
        _global_step_counter = 0  # 新 episode 重置计数器
        instruction = TASK_ENV.get_instruction()
        print(f"[{_ts()}] [ClientEval] ========== NEW EPISODE ==========")
        print(f"[{_ts()}] [ClientEval] set_language 开始: {instruction[:50]}{'...' if len(instruction) > 50 else ''}")
        model.set_language(instruction)
        print(f"[{_ts()}] [ClientEval] set_language 完成")

    print(f"[{_ts()}] [ClientEval] ===== INITIAL OBSERVATION (step={_global_step_counter}) =====")
    input_rgb_arr, input_state = encode_obs(observation, step_id=_global_step_counter)
    print(f"[{_ts()}] [ClientEval] update_observation_window 开始")
    model.update_observation_window(input_rgb_arr, input_state)
    print(f"[{_ts()}] [ClientEval] update_observation_window 完成")

    print(f"[{_ts()}] [ClientEval] get_action 开始")
    actions = model.get_action()  # ModelClient.get_action() 已做 pi0_step 截断
    print(f"[{_ts()}] [ClientEval] get_action 完成, 返回 {len(actions)} 步")
    
    # DEBUG: 打印 action 统计
    actions_arr = np.array(actions)
    print(f"[{_ts()}] [ClientEval] actions shape={actions_arr.shape}, range=[{actions_arr.min():.6f}, {actions_arr.max():.6f}]")
    print(f"[{_ts()}] [ClientEval] first action: {actions_arr[0]}")

    for i, action in enumerate(actions):
        action_arr = np.array(action)
        
        # 每步都打印详细信息（前几步），之后每8步打印一次
        if i < 3 or i % 8 == 0:
            print(f"[{_ts()}] [ClientEval] ===== EXECUTING action[{i}] (global_step={_global_step_counter}) =====")
            print(f"    action range=[{action_arr.min():.6f}, {action_arr.max():.6f}]")
            print(f"    action values={action_arr}")
        
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        _global_step_counter += 1
        
        input_rgb_arr, input_state = encode_obs(observation, step_id=_global_step_counter)
        
        # DEBUG: 对比 action 和 state 变化
        if i < 3 or i % 8 == 0:
            state_arr = np.array(input_state)
            delta = state_arr - action_arr
            print(f"    AFTER take_action: state-action delta range=[{delta.min():.6f}, {delta.max():.6f}]")
        
        model.update_observation_window(input_rgb_arr, input_state)
