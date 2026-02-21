#!/bin/bash
# PI0 调试评估脚本
# 用法: 
#   终端1 (服务端): bash scripts/run_debug_eval.sh server
#   终端2 (客户端): bash scripts/run_debug_eval.sh client

cd /data/vepfs/users/intern/lingyue.yang/RoboTwin

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
mkdir -p $LOG_DIR

if [ "$1" == "server" ]; then
    echo "Starting PI0 server with logging..."
    echo "Log file: $LOG_DIR/server_${TIMESTAMP}.log"
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=4 uv run --project policy/pi05 python -u script/policy_model_server.py \
        --config policy/pi05/deploy_policy.yml --port 9999 2>&1 | tee "$LOG_DIR/server_${TIMESTAMP}.log"

elif [ "$1" == "client" ]; then
    echo "Starting PI0 client eval with logging..."
    echo "Log file: $LOG_DIR/client_${TIMESTAMP}.log"
    # 需要先 source conda，然后激活 RoboTwin 环境
    source /data/vepfs/users/intern/lingyue.yang/miniconda3/etc/profile.d/conda.sh
    conda activate RoboTwin
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=5 PI0_VERBOSE=1 python -u script/eval_policy_client.py \
        --config policy/pi05/deploy_policy.yml --port 9999 2>&1 | tee "$LOG_DIR/client_${TIMESTAMP}.log"

else
    echo "Usage: $0 [server|client]"
    echo ""
    echo "Run in two separate terminals:"
    echo "  Terminal 1: $0 server"
    echo "  Terminal 2: $0 client"
    echo ""
    echo "Or manually:"
    echo "  Terminal 1: CUDA_VISIBLE_DEVICES=4 uv run --project policy/pi05 python script/policy_model_server.py --config policy/pi05/deploy_policy.yml --port 9999"
    echo "  Terminal 2: conda activate RoboTwin && CUDA_VISIBLE_DEVICES=5 PI0_VERBOSE=1 python script/eval_policy_client.py --config policy/pi05/deploy_policy.yml --port 9999"
    echo ""
    echo "Logs will be saved to: $LOG_DIR/"
fi
