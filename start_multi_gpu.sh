#!/bin/bash
# 多 GPU 并行数据采集启动脚本 (每 GPU 3 个任务，共 18 个任务)
# 使用 tmux 保护进程，SSH 断开后继续运行

WORK_DIR="/data/vepfs/users/intern/lingyue.yang/RoboTwin"
CONDA_SH="/data/vepfs/users/intern/lingyue.yang/miniconda3/etc/profile.d/conda.sh"
SESSION_NAME="robotwin"

# 检查是否已有同名 session
tmux has-session -t $SESSION_NAME 2>/dev/null
if [ $? == 0 ]; then
    echo "Session '$SESSION_NAME' already exists. Killing it first..."
    tmux kill-session -t $SESSION_NAME
fi

# 创建新的 tmux 会话
echo "Creating tmux session: $SESSION_NAME"
tmux new-session -d -s $SESSION_NAME -n "gpu0_0"

# 第一个窗口: GPU 0, 任务 0
tmux send-keys -t $SESSION_NAME:gpu0_0 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=0 bash collect_data.sh packing wbcd_0_0 0" C-m

# 创建其余 17 个窗口
# GPU 0 任务 1, 2
tmux new-window -t $SESSION_NAME -n "gpu0_1"
tmux send-keys -t $SESSION_NAME:gpu0_1 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=0 bash collect_data.sh packing wbcd_0_1 0" C-m

tmux new-window -t $SESSION_NAME -n "gpu0_2"
tmux send-keys -t $SESSION_NAME:gpu0_2 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=0 bash collect_data.sh packing wbcd_0_2 0" C-m

# GPU 1 任务 0, 1, 2
tmux new-window -t $SESSION_NAME -n "gpu1_0"
tmux send-keys -t $SESSION_NAME:gpu1_0 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=1 bash collect_data.sh packing wbcd_1_0 1" C-m

tmux new-window -t $SESSION_NAME -n "gpu1_1"
tmux send-keys -t $SESSION_NAME:gpu1_1 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=1 bash collect_data.sh packing wbcd_1_1 1" C-m

tmux new-window -t $SESSION_NAME -n "gpu1_2"
tmux send-keys -t $SESSION_NAME:gpu1_2 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=1 bash collect_data.sh packing wbcd_1_2 1" C-m

# GPU 2 任务 0, 1, 2
tmux new-window -t $SESSION_NAME -n "gpu2_0"
tmux send-keys -t $SESSION_NAME:gpu2_0 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=2 bash collect_data.sh packing wbcd_2_0 2" C-m

tmux new-window -t $SESSION_NAME -n "gpu2_1"
tmux send-keys -t $SESSION_NAME:gpu2_1 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=2 bash collect_data.sh packing wbcd_2_1 2" C-m

tmux new-window -t $SESSION_NAME -n "gpu2_2"
tmux send-keys -t $SESSION_NAME:gpu2_2 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=2 bash collect_data.sh packing wbcd_2_2 2" C-m

# GPU 3 任务 0, 1, 2
tmux new-window -t $SESSION_NAME -n "gpu3_0"
tmux send-keys -t $SESSION_NAME:gpu3_0 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=3 bash collect_data.sh packing wbcd_3_0 3" C-m

tmux new-window -t $SESSION_NAME -n "gpu3_1"
tmux send-keys -t $SESSION_NAME:gpu3_1 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=3 bash collect_data.sh packing wbcd_3_1 3" C-m

tmux new-window -t $SESSION_NAME -n "gpu3_2"
tmux send-keys -t $SESSION_NAME:gpu3_2 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=3 bash collect_data.sh packing wbcd_3_2 3" C-m

# GPU 4 任务 0, 1, 2
tmux new-window -t $SESSION_NAME -n "gpu4_0"
tmux send-keys -t $SESSION_NAME:gpu4_0 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=4 bash collect_data.sh packing wbcd_4_0 4" C-m

tmux new-window -t $SESSION_NAME -n "gpu4_1"
tmux send-keys -t $SESSION_NAME:gpu4_1 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=4 bash collect_data.sh packing wbcd_4_1 4" C-m

tmux new-window -t $SESSION_NAME -n "gpu4_2"
tmux send-keys -t $SESSION_NAME:gpu4_2 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=4 bash collect_data.sh packing wbcd_4_2 4" C-m

# GPU 5 任务 0, 1, 2
tmux new-window -t $SESSION_NAME -n "gpu5_0"
tmux send-keys -t $SESSION_NAME:gpu5_0 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=5 bash collect_data.sh packing wbcd_5_0 5" C-m

tmux new-window -t $SESSION_NAME -n "gpu5_1"
tmux send-keys -t $SESSION_NAME:gpu5_1 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=5 bash collect_data.sh packing wbcd_5_1 5" C-m

tmux new-window -t $SESSION_NAME -n "gpu5_2"
tmux send-keys -t $SESSION_NAME:gpu5_2 "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=5 bash collect_data.sh packing wbcd_5_2 5" C-m

echo ""
echo "=========================================="
echo "18 个数据采集任务已在 tmux 中启动！"
echo "=========================================="
echo ""
echo "任务分配 (每 GPU 3 个任务)："
echo "  GPU 0: wbcd_0_0 (seed 1000), wbcd_0_1 (seed 2000), wbcd_0_2 (seed 3000)"
echo "  GPU 1: wbcd_1_0 (seed 4000), wbcd_1_1 (seed 5000), wbcd_1_2 (seed 6000)"
echo "  GPU 2: wbcd_2_0 (seed 7000), wbcd_2_1 (seed 8000), wbcd_2_2 (seed 9000)"
echo "  GPU 3: wbcd_3_0 (seed 10000), wbcd_3_1 (seed 11000), wbcd_3_2 (seed 12000)"
echo "  GPU 4: wbcd_4_0 (seed 13000), wbcd_4_1 (seed 14000), wbcd_4_2 (seed 15000)"
echo "  GPU 5: wbcd_5_0 (seed 16000), wbcd_5_1 (seed 17000), wbcd_5_2 (seed 18000)"
echo ""
echo "每个任务采集 17 个 episode，共计 306 条数据"
echo ""
echo "常用命令："
echo "  tmux attach -t $SESSION_NAME    # 连接到会话查看进度"
echo "  Ctrl+b d                        # 脱离会话（进程继续运行）"
echo "  Ctrl+b n / Ctrl+b p             # 切换窗口"
echo "  Ctrl+b w                        # 列出所有窗口"
echo "  tmux kill-session -t $SESSION_NAME  # 终止所有任务"
echo ""
echo "数据保存在：data/packing/wbcd_X_Y/ (X=GPU编号, Y=任务编号)"
echo ""
