#!/bin/bash

# 简化的 Docker 测试框架

set -e

# 配置
DOCKER_IMAGE="hub.hobot.cc/aitools/ai_toolchain_ubuntu_22_j6_gpu:v3.8.0_rc5"
TEST_RESULTS_DIR="test_results"
LOGS_DIR="$TEST_RESULTS_DIR/logs"
OUTPUTS_DIR="$TEST_RESULTS_DIR/outputs"
CHECKPOINTS_DIR="$TEST_RESULTS_DIR/checkpoints"
REPORTS_DIR="$TEST_RESULTS_DIR/reports"
PROJECT_ROOT="/workspace/diffusion_sample"

# 默认配置
DEFAULT_EPOCHS=5
DEFAULT_SAMPLES=10

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 测试状态
PASSED_TESTS=0
FAILED_TESTS=0
SKIPPED_TESTS=0

# 初始化目录
init_directories() {
    echo "初始化测试目录..."
    mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" "$CHECKPOINTS_DIR" "$REPORTS_DIR"
    echo "✓ 目录初始化完成"
}

# 验证 Docker 环境
verify_docker() {
    echo "验证 Docker 环境..."
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}✗ Docker 未安装${NC}"
        return 1
    fi
    echo "✓ Docker 版本: $(docker --version)"
    echo "✓ Docker 可访问"
    return 0
}

# 检查 GPU 可用性
check_gpu() {
    echo "检查 GPU 可用性..."
    if command -v nvidia-smi &> /dev/null; then
        echo "✓ GPU 可用: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
        echo "--gpus all"
        return 0
    else
        echo -e "${YELLOW}⚠ GPU 不可用，将使用 CPU 模式${NC}"
        return 1
    fi
}

# Docker 执行包装器
run_in_docker() {
    local script_name=$1
    local script_cmd=$2
    local log_file="$LOGS_DIR/${script_name}.log"
    local start_time=$(date +%s)
    
    echo "▶ 执行: $script_name"
    echo "   命令: $script_cmd"
    
    local gpu_flag=""
    if check_gpu &> /dev/null; then
        gpu_flag="--gpus all"
    fi
    
    if timeout 300 docker run --rm \
        $gpu_flag \
        -v "$(pwd):$PROJECT_ROOT" \
        -w "$PROJECT_ROOT" \
        "$DOCKER_IMAGE" \
        /bin/bash -c "$script_cmd" \
        > "$log_file" 2>&1; then
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        echo -e "${GREEN}✓ $script_name 完成 (耗时: ${duration}s)${NC}"
        echo "[$start_time] $script_name: PASSED (${duration}s)" >> "$LOGS_DIR/status.log"
        return 0
    else
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        echo -e "${RED}✗ $script_name 失败 (耗时: ${duration}s)${NC}"
        echo "[$start_time] $script_name: FAILED (${duration}s)" >> "$LOGS_DIR/status.log"
        return 1
    fi
}

# 测试训练脚本
test_training() {
    echo ""
    echo "=========================================="
    echo "📚 测试训练脚本"
    echo "=========================================="
    
    local epochs=${1:-$DEFAULT_EPOCHS}
    
    if [ ! -f "scripts/train.py" ]; then
        echo -e "${YELLOW}⚠ 训练脚本不存在，跳过${NC}"
        ((SKIPPED_TESTS++))
        return 2
    fi
    
    local cmd="python scripts/train.py --epochs $epochs --checkpoint_path $CHECKPOINTS_DIR/"
    
    if run_in_docker "training" "$cmd"; then
        if [ -d "$CHECKPOINTS_DIR" ] && [ "$(ls -A $CHECKPOINTS_DIR)" ]; then
            echo -e "${GREEN}✓ 检查点已生成${NC}"
            ls -lh "$CHECKPOINTS_DIR/"
            ((PASSED_TESTS++))
            return 0
        else
            echo -e "${RED}✗ 检查点未生成${NC}"
            ((FAILED_TESTS++))
            return 1
        fi
    else
        cat "$LOGS_DIR/training.log" | tail -n 20
        ((FAILED_TESTS++))
        return 1
    fi
}

# 测试推理脚本
test_inference() {
    echo ""
    echo "=========================================="
    echo "🔮 测试推理脚本"
    echo "=========================================="
    
    local method=${1:-ddpm}
    local samples=${2:-$DEFAULT_SAMPLES}
    
    if [ ! -d "$CHECKPOINTS_DIR" ] || [ -z "$(ls -A $CHECKPOINTS_DIR 2>/dev/null)" ]; then
        echo -e "${YELLOW}⚠ 训练检查点不存在，跳过推理${NC}"
        ((SKIPPED_TESTS++))
        return 2
    fi
    
    if [ ! -f "scripts/inference.py" ]; then
        echo -e "${YELLOW}⚠ 推理脚本不存在，跳过${NC}"
        ((SKIPPED_TESTS++))
        return 2
    fi
    
    local cmd="python scripts/inference.py --method $method --num_samples $samples --checkpoint_path $CHECKPOINTS_DIR/ --output_dir $OUTPUTS_DIR/"
    
    if run_in_docker "inference_${method}" "$cmd"; then
        echo -e "${GREEN}✓ 推理 ($method) 完成${NC}"
        ((PASSED_TESTS++))
        return 0
    else
        cat "$LOGS_DIR/inference_${method}.log" | tail -n 20
        ((FAILED_TESTS++))
        return 1
    fi
}

# 测试可视化脚本
test_visualization() {
    echo ""
    echo "=========================================="
    echo "🎨 测试可视化脚本"
    echo "=========================================="
    
    local viz_scripts=("diffusion_process" "reverse_process" "sampling_steps" "comparison")
    
    for script in "${viz_scripts[@]}"; do
        echo ""
        echo "▶ 测试: $script.py"
        
        local script_path="visualization/${script}.py"
        
        if [ ! -d "$OUTPUTS_DIR" ] || [ -z "$(ls -A $OUTPUTS_DIR 2>/dev/null)" ]; then
            echo -e "${YELLOW}⚠ 推理输出不存在，跳过可视化 $script${NC}"
            ((SKIPPED_TESTS++))
            continue
        fi
        
        if [ ! -f "$script_path" ]; then
            echo -e "${YELLOW}⚠ 可视化脚本 $script.py 不存在，跳过${NC}"
            ((SKIPPED_TESTS++))
            continue
        fi
        
        local cmd="python $script_path"
        
        if run_in_docker "${script}" "$cmd"; then
            echo -e "${GREEN}✓ 可视化 $script 完成${NC}"
            ((PASSED_TESTS++))
        else
            echo -e "${RED}✗ 可视化 $script 失败${NC}"
            ((FAILED_TESTS++))
        fi
    done
    
    return 0
}

# 生成简单的测试报告
generate_simple_report() {
    echo ""
    echo "=========================================="
    echo "📊 生成测试报告"
    echo "=========================================="
    
    local report_file="$REPORTS_DIR/test_report.md"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    local total=$((PASSED_TESTS + FAILED_TESTS + SKIPPED_TESTS))
    
    echo "# Docker 环境测试报告" > "$report_file"
    echo "" >> "$report_file"
    echo "**生成时间**: $timestamp" >> "$report_file"
    echo "**Docker 镜像**: $DOCKER_IMAGE" >> "$report_file"
    echo "" >> "$report_file"
    echo "## 测试摘要" >> "$report_file"
    echo "" >> "$report_file"
    echo "| 指标 | 数值 |" >> "$report_file"
    echo "|------|------|" >> "$report_file"
    echo "| 通过 | $PASSED_TESTS |" >> "$report_file"
    echo "| 失败 | $FAILED_TESTS |" >> "$report_file"
    echo "| 跳过 | $SKIPPED_TESTS |" >> "$report_file"
    echo "| 总计 | $total |" >> "$report_file"
    echo "" >> "$report_file"
    echo "## 日志文件" >> "$report_file"
    echo "- \`$LOGS_DIR/training.log\` - 训练日志" >> "$report_file"
    echo "- \`$LOGS_DIR/inference_ddpm.log\` - DDPM 推理日志" >> "$report_file"
    echo "- \`$LOGS_DIR/inference_ddim.log\` - DDIM 推理日志" >> "$report_file"
    echo "- \`$LOGS_DIR/status.log\` - 测试状态日志" >> "$report_file"
    
    echo "✓ 测试报告已生成: $report_file"
}

# 主函数
main() {
    echo "=========================================="
    echo "🚀 Docker 环境测试框架"
    echo "=========================================="
    echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    
    init_directories
    
    echo "测试开始: $(date '+%Y-%m-%d %H:%M:%S')" > "$LOGS_DIR/status.log"
    
    if ! verify_docker; then
        echo -e "${RED}✗ Docker 验证失败，退出${NC}"
        exit 1
    fi
    
    check_gpu
    
    test_training $DEFAULT_EPOCHS || true
    test_inference ddpm $DEFAULT_SAMPLES || true
    test_inference ddim $DEFAULT_SAMPLES || true
    test_visualization || true
    
    generate_simple_report
    
    echo ""
    echo "=========================================="
    echo "✅ 测试完成"
    echo "=========================================="
    echo "通过: $PASSED_TESTS"
    echo "失败: $FAILED_TESTS"
    echo "跳过: $SKIPPED_TESTS"
    echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    echo "详细报告: $REPORTS_DIR/test_report.md"
    
    if [ $FAILED_TESTS -gt 0 ]; then
        exit 1
    else
        exit 0
    fi
}

main "$@"
