#!/bin/bash

# 产物验证框架
# 用于验证测试生成的文件和产物

set -e

# 配置
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-test_results/checkpoints}"
OUTPUTS_DIR="${OUTPUTS_DIR:-test_results/outputs}"
LOGS_DIR="${LOGS_DIR:-test_results/logs}"

VALID_FORMATS=("png" "jpg" "jpeg" "PNG" "JPG" "JPEG")
MIN_CHECKPOINT_SIZE=1024  # 1KB
MIN_EPOCHS=3
MIN_SAMPLES=5

# 验证结果
VALIDATION_PASSED=0
VALIDATION_FAILED=0
VALIDATION_WARNINGS=0

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo "=========================================="
echo "🔍 产物验证框架"
echo "=========================================="
echo ""

# 验证检查点文件
validate_checkpoints() {
    echo "📦 验证模型检查点..."
    
    if [ ! -d "$CHECKPOINTS_DIR" ]; then
        echo -e "${YELLOW}⚠ 检查点目录不存在${NC}"
        return 2
    fi
    
    local checkpoint_count=$(find "$CHECKPOINTS_DIR" -type f | wc -l)
    
    if [ $checkpoint_count -eq 0 ]; then
        echo -e "${RED}✗ 没有找到检查点文件${NC}"
        ((VALIDATION_FAILED++))
        return 1
    fi
    
    echo "找到 $checkpoint_count 个检查点文件:"
    find "$CHECKPOINTS_DIR" -type f -exec ls -lh {} \;
    
    # 验证每个检查点
    find "$CHECKPOINTS_DIR" -type f | while read -r checkpoint; do
        local size=$(stat -f%z "$checkpoint" 2>/dev/null || stat -c%s "$checkpoint" 2>/dev/null)
        
        if [ "$size" -lt "$MIN_CHECKPOINT_SIZE" ]; then
            echo -e "${RED}✗ 检查点过小: $checkpoint ($size bytes)${NC}"
            ((VALIDATION_FAILED++))
        else
            echo -e "${GREEN}✓ 检查点有效: $checkpoint ($size bytes)${NC}"
            ((VALIDATION_PASSED++))
        fi
    done
    
    return 0
}

# 验证图像文件
validate_images() {
    echo ""
    echo "🖼️  验证图像文件..."
    
    if [ ! -d "$OUTPUTS_DIR" ]; then
        echo -e "${YELLOW}⚠ 输出目录不存在${NC}"
        return 2
    fi
    
    local image_count=0
    local valid_count=0
    local invalid_count=0
    
    # 查找所有图像文件
    for ext in "${VALID_FORMATS[@]}"; do
        while IFS= read -r -d '' image; do
            ((image_count++))
            echo "找到图像: $image"
            
            # 验证文件大小
            local size=$(stat -f%z "$image" 2>/dev/null || stat -c%s "$image" 2>/dev/null)
            if [ "$size" -lt 100 ]; then
                echo -e "${RED}✗ 图像文件过小或损坏: $image${NC}"
                ((invalid_count++))
                continue
            fi
            
            # 尝试验证图像格式 (使用 file 命令)
            local file_type=$(file -b --mime-type "$image" 2>/dev/null)
            if [[ ! "$file_type" =~ ^image/ ]]; then
                echo -e "${RED}✗ 无效的图像格式: $image ($file_type)${NC}"
                ((invalid_count++))
            else
                echo -e "${GREEN}✓ 图像有效: $image (${file_type})${NC}"
                ((valid_count++))
            fi
        done < <(find "$OUTPUTS_DIR" -type f -iname "*.$ext" -print0)
    done
    
    if [ $image_count -eq 0 ]; then
        echo -e "${YELLOW}⚠ 没有找到图像文件${NC}"
        return 2
    fi
    
    echo ""
    echo "图像验证统计:"
    echo "  总计: $image_count"
    echo "  有效: $valid_count"
    echo "  无效: $invalid_count"
    
    ((VALIDATION_PASSED+=valid_count))
    ((VALIDATION_FAILED+=invalid_count))
    
    return 0
}

# 验证日志文件
validate_logs() {
    echo ""
    echo "📋 验证日志文件..."
    
    if [ ! -d "$LOGS_DIR" ]; then
        echo -e "${YELLOW}⚠ 日志目录不存在${NC}"
        return 2
    fi
    
    local log_count=$(find "$LOGS_DIR" -type f -name "*.log" | wc -l)
    
    if [ $log_count -eq 0 ]; then
        echo -e "${YELLOW}⚠ 没有找到日志文件${NC}"
        return 2
    fi
    
    echo "找到 $log_count 个日志文件:"
    find "$LOGS_DIR" -type f -name "*.log" -exec ls -lh {} \;
    
    # 检查日志中的错误
    local error_found=0
    for log_file in $(find "$LOGS_DIR" -type f -name "*.log"); do
        local errors=$(grep -i "error\|exception\|traceback" "$log_file" | wc -l)
        local warnings=$(grep -i "warning" "$log_file" | wc -l)
        
        echo ""
        echo "日志: $log_file"
        echo "  错误: $errors"
        echo "  警告: $warnings"
        
        if [ $errors -gt 0 ]; then
            echo -e "${RED}🔴 发现错误:${NC}"
            grep -i "error\|exception" "$log_file" | tail -n 5
            ((error_found++))
            ((VALIDATION_FAILED++))
        elif [ $warnings -gt 0 ]; then
            echo -e "${YELLOW}⚠ 发现警告${NC}"
            ((VALIDATION_WARNINGS++))
        else
            echo -e "${GREEN}✓ 日志无错误${NC}"
            ((VALIDATION_PASSED++))
        fi
    done
    
    return 0
}

# 验证训练进度
validate_training_progress() {
    echo ""
    echo "📈 验证训练进度..."
    
    local training_log="$LOGS_DIR/training.log"
    
    if [ ! -f "$training_log" ]; then
        echo -e "${YELLOW}⚠ 训练日志不存在${NC}"
        return 2
    fi
    
    # 尝试提取训练轮次信息
    local epochs_completed=$(grep -i "epoch.*finished\|epoch.*completed" "$training_log" | wc -l)
    
    if [ $epochs_completed -eq 0 ]; then
        echo -e "${YELLOW}⚠ 无法提取训练轮次信息${NC}"
        return 2
    fi
    
    echo "训练完成轮次: $epochs_completed"
    
    if [ $epochs_completed -ge "$MIN_EPOCHS" ]; then
        echo -e "${GREEN}✓ 训练进度正常 (>= $MIN_EPOCHS epochs)${NC}"
        ((VALIDATION_PASSED++))
        return 0
    else
        echo -e "${YELLOW}⚠ 训练轮次不足 (< $MIN_EPOCHS epochs)${NC}"
        ((VALIDATION_WARNINGS++))
        return 1
    fi
}

# 验证推理进度
validate_inference_progress() {
    echo ""
    echo "🎯 验证推理进度..."
    
    local ddpm_log="$LOGS_DIR/inference_ddpm.log"
    local ddim_log="$LOGS_DIR/inference_ddim.log"
    
    local total_samples=0
    
    for log_file in "$ddpm_log" "$ddim_log"; do
        if [ -f "$log_file" ]; then
            local method=$(basename "$log_file" .log | sed 's/inference_//')
            local samples=$(grep -i "generating\|sampling" "$log_file" | wc -l)
            echo "$method 采样次数: $samples"
            ((total_samples+=samples))
        fi
    done
    
    if [ $total_samples -ge "$MIN_SAMPLES" ]; then
        echo -e "${GREEN}✓ 推理样本数量充足 (>= $MIN_SAMPLES)${NC}"
        ((VALIDATION_PASSED++))
        return 0
    elif [ $total_samples -gt 0 ]; then
        echo -e "${YELLOW}⚠ 推理样本数量不足 (< $MIN_SAMPLES)${NC}"
        ((VALIDATION_WARNINGS++))
        return 1
    else
        echo -e "${RED}✗ 未找到推理样本${NC}"
        ((VALIDATION_FAILED++))
        return 1
    fi
}

# 验证依赖关系
validate_dependencies() {
    echo ""
    echo "🔗 验证依赖关系..."
    
    local has_checkpoints=0
    local has_outputs=0
    
    if [ -d "$CHECKPOINTS_DIR" ] && [ "$(ls -A $CHECKPOINTS_DIR 2>/dev/null)" ]; then
        ((has_checkpoints=1))
        echo -e "${GREEN}✓ 训练检查点存在${NC}"
    else
        echo -e "${RED}✗ 训练检查点缺失${NC}"
    fi
    
    if [ -d "$OUTPUTS_DIR" ] && [ "$(ls -A $OUTPUTS_DIR 2>/dev/null)" ]; then
        ((has_outputs=1))
        echo -e "${GREEN}✓ 推理输出存在${NC}"
    else
        echo -e "${RED}✗ 推理输出缺失${NC}"
    fi
    
    # 检查依赖链
    if [ $has_checkpoints -eq 0 ]; then
        echo -e "${RED}✗ 推理依赖失败: 训练检查点缺失${NC}"
        ((VALIDATION_FAILED++))
    fi
    
    if [ $has_checkpoints -eq 1 ] && [ $has_outputs -eq 0 ]; then
        echo -e "${RED}✗ 可视化依赖失败: 推理输出缺失${NC}"
        ((VALIDATION_FAILED++))
    fi
    
    if [ $has_checkpoints -eq 1 ] && [ $has_outputs -eq 1 ]; then
        echo -e "${GREEN}✓ 依赖关系满足${NC}"
        ((VALIDATION_PASSED++))
        return 0
    fi
    
    return 1
}

# 生成验证报告
generate_validation_report() {
    echo ""
    echo "=========================================="
    echo "📊 验证报告"
    echo "=========================================="
    
    local report_file="${LOGS_DIR}/validation_report.txt"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    
    cat > "$report_file" << REPORT
产物验证报告
生成时间: $timestamp

==========================================
验证统计
==========================================
通过: $VALIDATION_PASSED
失败: $VALIDATION_FAILED
警告: $VALIDATION_WARNINGS
总计: $((VALIDATION_PASSED + VALIDATION_FAILED + VALIDATION_WARNINGS))

==========================================
验证详情
==========================================

检查点验证:
$(find "$CHECKPOINTS_DIR" -type f 2>/dev/null | head -n 20 || echo "无检查点")

图像验证:
$(find "$OUTPUTS_DIR" -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \) 2>/dev/null | head -n 20 || echo "无图像")

日志验证:
$(find "$LOGS_DIR" -type f -name "*.log" 2>/dev/null | head -n 20 || echo "无日志")

==========================================
状态
==========================================

REPORT

    if [ $VALIDATION_FAILED -eq 0 ] && [ $VALIDATION_WARNINGS -eq 0 ]; then
        echo -e "${GREEN}✅ 所有验证通过${NC}" >> "$report_file"
        echo ""
        echo -e "${GREEN}✅ 所有验证通过${NC}"
    elif [ $VALIDATION_FAILED -eq 0 ]; then
        echo -e "${YELLOW}⚠ 验证完成，但有 $VALIDATION_WARNINGS 个警告${NC}" >> "$report_file"
        echo ""
        echo -e "${YELLOW}⚠ 验证完成，但有 $VALIDATION_WARNINGS 个警告${NC}"
    else
        echo -e "${RED}❌ 验证失败，$VALIDATION_FAILED 个错误${NC}" >> "$report_file"
        echo ""
        echo -e "${RED}❌ 验证失败，$VALIDATION_FAILED 个错误${NC}"
    fi
    
    echo "验证报告: $report_file"
}

# 主函数
main() {
    echo "开始验证: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    
    # 执行所有验证
    validate_checkpoints || true
    validate_images || true
    validate_logs || true
    validate_training_progress || true
    validate_inference_progress || true
    validate_dependencies || true
    
    # 生成报告
    generate_validation_report
    
    # 总结
    echo ""
    echo "=========================================="
    echo "验证完成: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
    echo "通过: $VALIDATION_PASSED"
    echo "失败: $VALIDATION_FAILED"
    echo "警告: $VALIDATION_WARNINGS"
    echo ""
    
    # 返回码
    if [ $VALIDATION_FAILED -gt 0 ]; then
        exit 1
    else
        exit 0
    fi
}

# 运行主函数
main "$@"
