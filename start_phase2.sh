#!/bin/bash
# 阶段二数据转换脚本 - 分批启动版本
# 每个 GPU 只运行 1 个任务，分 3 批启动
# GPU 分配：0, 2, 3, 4, 5, 6（跳过 GPU 1）

WORK_DIR="/data/vepfs/users/intern/lingyue.yang/RoboTwin"
CONDA_SH="/data/vepfs/users/intern/lingyue.yang/miniconda3/etc/profile.d/conda.sh"
SESSION_NAME="robotwin"

# 获取批次参数
BATCH=${1:-1}

if [ "$BATCH" != "1" ] && [ "$BATCH" != "2" ] && [ "$BATCH" != "3" ]; then
    echo "用法: $0 [批次号 1|2|3]"
    echo "  批次1: wbcd_0_1, wbcd_0_2, wbcd_1_0, wbcd_1_1, wbcd_1_2, wbcd_2_0"
    echo "  批次2: wbcd_2_1, wbcd_2_2, wbcd_3_0, wbcd_3_1, wbcd_3_2, wbcd_4_0"
    echo "  批次3: wbcd_4_1, wbcd_4_2, wbcd_5_0, wbcd_5_1, wbcd_5_2"
    exit 1
fi

# GPU 数组：0, 2, 3, 4, 5, 6（跳过 GPU 1）
GPUS=(0 2 3 4 5 6)

# 定义三个批次的任务
BATCH1_TASKS=("wbcd_0_1" "wbcd_0_2" "wbcd_1_0" "wbcd_1_1" "wbcd_1_2" "wbcd_2_0")
BATCH2_TASKS=("wbcd_2_1" "wbcd_2_2" "wbcd_3_0" "wbcd_3_1" "wbcd_3_2" "wbcd_4_0")
BATCH3_TASKS=("wbcd_4_1" "wbcd_4_2" "wbcd_5_0" "wbcd_5_1" "wbcd_5_2")

# 根据批次选择任务
case $BATCH in
    1) TASKS=("${BATCH1_TASKS[@]}") ;;
    2) TASKS=("${BATCH2_TASKS[@]}") ;;
    3) TASKS=("${BATCH3_TASKS[@]}") ;;
esac

echo "=========================================="
echo "启动批次 $BATCH: ${TASKS[*]}"
echo "使用 GPU: ${GPUS[*]}"
echo "=========================================="

# 检查是否已有同名 session
tmux has-session -t $SESSION_NAME 2>/dev/null
if [ $? == 0 ]; then
    echo "Session '$SESSION_NAME' 已存在，将在其中添加新窗口..."
else
    echo "创建新的 tmux 会话: $SESSION_NAME"
    tmux new-session -d -s $SESSION_NAME -n "main"
fi

# 启动任务
for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    GPU="${GPUS[$i]}"
    WINDOW_NAME="batch${BATCH}_${TASK}"
    
    echo "启动 $TASK 在 GPU $GPU..."
    
    tmux new-window -t $SESSION_NAME -n "$WINDOW_NAME"
    tmux send-keys -t "$SESSION_NAME:$WINDOW_NAME" "cd $WORK_DIR && source $CONDA_SH && conda activate RoboTwin && CUDA_VISIBLE_DEVICES=$GPU python script/collect_data.py packing $TASK" C-m
done

echo ""
echo "=========================================="
echo "批次 $BATCH 的 ${#TASKS[@]} 个任务已启动！"
echo "=========================================="
echo ""
echo "常用命令："
echo "  tmux attach -t $SESSION_NAME    # 查看进度"
echo "  Ctrl+b w                        # 列出所有窗口"
echo ""
echo "监控命令："
echo "  watch -n 5 'for d in ${TASKS[*]}; do echo \$d: \$(ls data/packing/\$d/data/*.hdf5 2>/dev/null | wc -l)/17; done'"
echo ""
