#!/usr/bin/env python3
"""
计算experiment_results/test_jsonl文件夹中所有实验结果的正确率
并与data/test.jsonl中的正确答案进行比较
"""

import json
import os
import re
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import matplotlib

# 设置字体（使用英文，不需要中文字体）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def load_ground_truth(test_file):
    """加载正确答案"""
    ground_truth = {}
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            ground_truth[data['id']] = data['label']
    return ground_truth

def extract_answer_from_response(response_text):
    """从response文本中提取答案字母"""
    if not response_text:
        return None
    
    # 清理文本，移除多余的空白
    text = response_text.strip()
    
    # 首先检查：如果response就是单个字母（A-J），直接返回
    if len(text) == 1 and text.upper() in 'ABCDEFGHIJ':
        return text.upper()
    
    # 如果文本很短（少于10个字符），尝试提取其中的字母
    if len(text) <= 10:
        match = re.search(r'\b([A-J])\b', text, re.IGNORECASE)
        if match:
            answer = match.group(1).upper()
            if answer in 'ABCDEFGHIJ':
                return answer
    
    # 尝试多种模式匹配答案，按优先级排序
    patterns = [
        # 高优先级：明确的答案标记
        r'(?:best\s+)?answer\s+is\s*[:\-]?\s*\(?([A-J])\)?',  # "answer is (A)" or "best answer is A"
        r'Answer\s*[:\-]?\s*\(?([A-J])\)?',  # "Answer: (A)" or "Answer: A"
        r'Final\s+answer\s*[:\-]?\s*\(?([A-J])\)?',  # "Final answer: (A)"
        r'选择\s*[:\-]?\s*\(?([A-J])\)?',  # "选择(A)"
        r'答案\s*[:\-]?\s*\(?([A-J])\)?',  # "答案(A)"
        # 粗体标记的答案
        r'\*\*\(([A-J])\)\*\*',  # **(A)**
        r'\*\*([A-J])\*\*',  # **A**
        # 括号中的答案（但排除选项列表中的）
        r'\(([A-J])\)\s*[:\-]',  # (A): or (A)-
        r'\(([A-J])\)\s*$',  # (A) at end of line
        # 最后尝试：查找所有括号中的字母，取最后一个（通常是答案）
        r'\(([A-J])\)',  # (A), (B), etc.
    ]
    
    # 按顺序尝试匹配
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        if matches:
            # 返回最后一个匹配（通常是最终答案）
            answer = matches[-1].upper()
            if answer in 'ABCDEFGHIJ':
                return answer
    
    # 如果还是没找到，尝试查找文本末尾附近的答案
    # 查找最后几行中的答案模式
    lines = text.split('\n')
    for line in reversed(lines[-5:]):  # 检查最后5行
        # 查找 "答案是"、"选择" 等关键词后的答案
        match = re.search(r'(?:答案|选择|answer|Answer)\s*[:\-]?\s*\(?([A-J])\)?', line, re.IGNORECASE)
        if match:
            answer = match.group(1).upper()
            if answer in 'ABCDEFGHIJ':
                return answer
    
    return None

def process_result_file(result_file, ground_truth):
    """处理单个结果文件"""
    with open(result_file, 'r', encoding='utf-8') as f:
        data = json.loads(f.read())
    
    mode_name = data.get('metadata', {}).get('mode_name', 'Unknown')
    results = data.get('results', [])
    
    correct = 0
    total = 0
    failed_extract = 0
    details = []
    
    for result in results:
        prompt_id = result.get('prompt_id')
        response = result.get('response', '')
        
        if not prompt_id or prompt_id not in ground_truth:
            continue
        
        total += 1
        predicted = extract_answer_from_response(response)
        actual = ground_truth[prompt_id]
        
        if predicted is None:
            failed_extract += 1
        
        is_correct = (predicted == actual) if predicted else False
        if is_correct:
            correct += 1
        
        details.append({
            'prompt_id': prompt_id,
            'predicted': predicted,
            'actual': actual,
            'correct': is_correct
        })
    
    accuracy = (correct / total * 100) if total > 0 else 0
    
    return {
        'mode_name': mode_name,
        'total': total,
        'correct': correct,
        'failed_extract': failed_extract,
        'accuracy': accuracy,
        'details': details
    }

def get_rainbow_colors(n):
    """生成彩虹配色"""
    # 使用matplotlib的rainbow colormap
    cmap = plt.cm.rainbow
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]
    return colors

def visualize_results(results_data, output_file='accuracy_visualization.png'):
    """可视化结果"""
    modes = [r['mode_name'] for r in results_data]
    accuracies = [r['accuracy'] for r in results_data]
    corrects = [r['correct'] for r in results_data]
    totals = [r['total'] for r in results_data]
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 获取彩虹配色
    colors = get_rainbow_colors(len(modes))
    
    # 左图：柱状图
    bars = ax1.bar(range(len(modes)), accuracies, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Experiment Mode', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy Comparison by Experiment Mode', fontsize=14, fontweight='bold', pad=20)
    ax1.set_xticks(range(len(modes)))
    ax1.set_xticklabels(modes, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_ylim([0, max(accuracies) * 1.15 if accuracies else 100])
    
    # 在柱状图上添加数值标签
    for i, (bar, acc, cor, tot) in enumerate(zip(bars, accuracies, corrects, totals)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%\n({cor}/{tot})',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 右图：饼图
    # 计算每个模式的占比（基于正确数）
    wedges, texts, autotexts = ax2.pie(accuracies, labels=modes, colors=colors, 
                                        autopct='%1.2f%%', startangle=90,
                                        textprops={'fontsize': 10, 'fontweight': 'bold'})
    ax2.set_title('Accuracy Distribution (Pie Chart)', fontsize=14, fontweight='bold', pad=20)
    
    # 美化饼图文字
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"可视化结果已保存到: {output_file}")
    
    # 创建详细对比图
    fig2, ax3 = plt.subplots(figsize=(14, 8))
    
    # 创建堆叠柱状图显示正确和错误数量
    correct_counts = corrects
    incorrect_counts = [tot - cor for tot, cor in zip(totals, corrects)]
    
    x = np.arange(len(modes))
    width = 0.6
    
    bars1 = ax3.bar(x, correct_counts, width, label='Correct', color=colors, alpha=0.8, edgecolor='black')
    bars2 = ax3.bar(x, incorrect_counts, width, bottom=correct_counts, label='Incorrect', 
                    color=['#ff6b6b' for _ in modes], alpha=0.6, edgecolor='black')
    
    ax3.set_xlabel('Experiment Mode', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Number of Questions', fontsize=12, fontweight='bold')
    ax3.set_title('Correct/Incorrect Question Count Comparison by Experiment Mode', fontsize=14, fontweight='bold', pad=20)
    ax3.set_xticks(x)
    ax3.set_xticklabels(modes, rotation=45, ha='right')
    ax3.legend(fontsize=11)
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 添加总数标签
    for i, (cor, tot, acc) in enumerate(zip(correct_counts, totals, accuracies)):
        ax3.text(i, tot + max(totals) * 0.02, f'{acc:.2f}%', 
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    detailed_file = output_file.replace('.png', '_detailed.png')
    plt.savefig(detailed_file, dpi=300, bbox_inches='tight')
    print(f"详细对比图已保存到: {detailed_file}")
    
    plt.close('all')

def main():
    # 路径配置
    base_dir = Path(__file__).parent
    test_jsonl_dir = base_dir / 'experiment_results' / 'test_jsonl'
    ground_truth_file = base_dir / 'data' / 'test.jsonl'
    
    # 检查文件是否存在
    if not ground_truth_file.exists():
        print(f"错误: 找不到正确答案文件 {ground_truth_file}")
        return
    
    if not test_jsonl_dir.exists():
        print(f"错误: 找不到结果文件夹 {test_jsonl_dir}")
        return
    
    # 加载正确答案
    print("正在加载正确答案...")
    ground_truth = load_ground_truth(ground_truth_file)
    print(f"已加载 {len(ground_truth)} 条正确答案")
    
    # 处理所有结果文件
    print("\n正在处理结果文件...")
    results_data = []
    result_files = list(test_jsonl_dir.glob('results_*.json'))
    
    if not result_files:
        print(f"错误: 在 {test_jsonl_dir} 中未找到结果文件")
        return
    
    for result_file in sorted(result_files):
        print(f"  处理: {result_file.name}")
        result = process_result_file(result_file, ground_truth)
        results_data.append(result)
        failed_info = f", 无法提取: {result['failed_extract']}" if result.get('failed_extract', 0) > 0 else ""
        print(f"    - {result['mode_name']}: {result['accuracy']:.2f}% ({result['correct']}/{result['total']}{failed_info})")
    
    # 打印汇总
    print("\n" + "="*70)
    print("正确率汇总")
    print("="*70)
    for result in sorted(results_data, key=lambda x: x['accuracy'], reverse=True):
        failed_info = f", 无法提取: {result.get('failed_extract', 0)}" if result.get('failed_extract', 0) > 0 else ""
        print(f"{result['mode_name']:50s} {result['accuracy']:6.2f}% ({result['correct']:3d}/{result['total']:3d}{failed_info})")
    print("="*70)
    
    # 可视化
    print("\n正在生成可视化图表...")
    output_file = base_dir / 'accuracy_visualization.png'
    visualize_results(results_data, str(output_file))
    
    # 保存详细结果到JSON
    output_json = base_dir / 'accuracy_results.json'
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': [
                {
                    'mode_name': r['mode_name'],
                    'total': r['total'],
                    'correct': r['correct'],
                    'accuracy': round(r['accuracy'], 2)
                }
                for r in results_data
            ],
            'details': {
                r['mode_name']: {
                    'total': r['total'],
                    'correct': r['correct'],
                    'accuracy': round(r['accuracy'], 2),
                    'details': r['details']
                }
                for r in results_data
            }
        }, f, ensure_ascii=False, indent=2)
    print(f"详细结果已保存到: {output_json}")

if __name__ == '__main__':
    main()

