#!/bin/bash

# 测试产物清理脚本
# 用于清理测试生成的文件和目录

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 配置
TEST_RESULTS_DIR="test_results"
LOGS_DIR="$TEST_RESULTS_DIR/logs"
OUTPUTS_DIR="$TEST_RESULTS_DIR/outputs"
CHECKPOINTS_DIR="$TEST_RESULTS_DIR/checkpoints"

show_help() {
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help           显示帮助信息"
    echo "  -l, --logs-only      仅清理日志"
    echo "  -o, --outputs-only   仅清理输出图像"
    echo "  -c, --checkpoints    仅清理模型检查点"
    echo "  -n, --dry-run        显示将要删除的文件但不删除"
    echo "  -y, --yes            自动确认所有操作"
    echo "  --all                清理所有测试结果（默认）"
    echo ""
    echo "示例:"
    echo "  $0                  # 清理所有测试结果（需要确认）"
    echo "  $0 -l               # 仅清理日志"
    echo "  $0 --all -y         # 清理所有测试结果（自动确认）"
    echo "  $0 -n               # 显示将要删除的文件"
}

# 计算目录大小
calculate_size() {
    local dir="$1"
    if [ -d "$dir" ]; then
        du -sh "$dir" 2>/dev/null | cut -f1
    else
        echo "0B"
    fi
}

# 清理函数
cleanup_dir() {
    local dir="$1"
    local description="$2"
    local dry_run="$3"
    
    if [ ! -d "$dir" ]; then
        echo -e "${YELLOW}⚠ 目录不存在: $dir${NC}"
        return 0
    fi
    
    local size=$(calculate_size "$dir")
    local file_count=$(find "$dir" -type f 2>/dev/null | wc -l)
    
    if [ $file_count -eq 0 ]; then
        echo -e "${BLUE}ℹ $description 目录为空 ($size)${NC}"
        return 0
    fi
    
    echo -e "${BLUE}ℹ $description: $size (${file_count} 个文件)${NC}"
    
    if [ "$dry_run" = "true" ]; then
        echo "  将删除以下文件:"
        find "$dir" -type f 2>/dev/null | head -n 10
        if [ $file_count -gt 10 ]; then
            echo "  ... 和其他 $((file_count - 10)) 个文件"
        fi
    else
        rm -rf "$dir"
        echo -e "${GREEN}✓ 已删除 $description ($size)${NC}"
    fi
}

# 主函数
main() {
    local logs_only=false
    local outputs_only=false
    local checkpoints_only=false
    local dry_run=false
    local auto_yes=false
    local clean_all=true
    
    # 解析参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                show_help
                exit 0
                ;;
            -l|--logs-only)
                logs_only=true
                clean_all=false
                shift
                ;;
            -o|--outputs-only)
                outputs_only=true
                clean_all=false
                shift
                ;;
            -c|--checkpoints)
                checkpoints_only=true
                clean_all=false
                shift
                ;;
            -n|--dry-run)
                dry_run=true
                shift
                ;;
            -y|--yes)
                auto_yes=true
                shift
                ;;
            --all)
                clean_all=true
                shift
                ;;
            *)
                echo -e "${RED}未知选项: $1${NC}"
                show_help
                exit 1
                ;;
        esac
    done
    
    echo "=========================================="
    echo "🧹 测试产物清理工具"
    echo "=========================================="
    echo ""
    
    # 显示将要清理的内容
    if [ ! -d "$TEST_RESULTS_DIR" ]; then
        echo -e "${YELLOW}⚠ 测试结果目录不存在${NC}"
        exit 0
    fi
    
    local total_size=$(calculate_size "$TEST_RESULTS_DIR")
    local total_files=$(find "$TEST_RESULTS_DIR" -type f 2>/dev/null | wc -l)
    
    echo "测试结果目录: $TEST_RESULTS_DIR"
    echo "总大小: $total_size"
    echo "文件总数: $total_files"
    echo ""
    
    if [ "$dry_run" = "true" ]; then
        echo -e "${BLUE}🔍 预览模式 - 不执行任何删除操作${NC}"
        echo ""
    else
        # 确认
        if [ "$auto_yes" = "false" ]; then
            read -p "确定要删除测试结果吗？(y/N): " -n 1 -r
            echo ""
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                echo "取消操作"
                exit 0
            fi
        fi
    fi
    
    # 执行清理
    if [ "$clean_all" = "true" ] || [ "$logs_only" = "true" ]; then
        cleanup_dir "$LOGS_DIR" "日志文件" "$dry_run"
    fi
    
    if [ "$clean_all" = "true" ] || [ "$outputs_only" = "true" ]; then
        cleanup_dir "$OUTPUTS_DIR" "输出图像" "$dry_run"
    fi
    
    if [ "$clean_all" = "true" ] || [ "$checkpoints_only" = "true" ]; then
        cleanup_dir "$CHECKPOINTS_DIR" "模型检查点" "$dry_run"
    fi
    
    # 如果清理了所有内容，删除主目录
    if [ "$clean_all" = "true" ]; then
        if [ "$dry_run" = "false" ] && [ -d "$TEST_RESULTS_DIR" ]; then
            rmdir "$TEST_RESULTS_DIR" 2>/dev/null || true
        fi
    fi
    
    echo ""
    echo "=========================================="
    if [ "$dry_run" = "true" ]; then
        echo -e "${BLUE}✓ 预览完成${NC}"
    else
        echo -e "${GREEN}✓ 清理完成${NC}"
    fi
    echo "=========================================="
}

# 运行主函数
main "$@"
