#!/usr/bin/env python3
"""
构建知识库索引脚本
将所有 textbooks 文件夹中的内容加入到向量数据库中
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

print("=" * 60)
print("开始构建知识库索引")
print("=" * 60)

# 检查知识库文件
from ehr_agent_tools.config import KNOWLEDGE_BASE_PATH
base_path = Path(KNOWLEDGE_BASE_PATH)
text_files = list(base_path.rglob("*.txt"))
print(f"\n找到 {len(text_files)} 个 .txt 文件在知识库中")

if len(text_files) == 0:
    print("❌ 错误: 没有找到任何 .txt 文件")
    sys.exit(1)

# 构建索引
print("\n开始构建索引...")
print("注意: 这可能需要 10-30 分钟，取决于数据大小和硬件性能")
print("-" * 60)

try:
    from ehr_agent_tools.ehr_agent import EHRAgent
    
    # 创建 agent（不加载 embedding，因为我们会在 build_indices 中加载）
    print("\n1. 初始化 EHRAgent...")
    agent = EHRAgent(mode="medagent", load_embedding=True)
    
    # 构建索引
    # sample_size=None 表示加载所有文件，不限制数量
    print("\n2. 构建向量索引（包含稠密检索和稀疏检索）...")
    print("   这将处理所有 40 个文件，生成向量嵌入...")
    agent.build_indices(sample_size=None, rebuild=True)
    
    print("\n" + "=" * 60)
    print("索引构建完成！")
    print("=" * 60)
    
    # 验证索引
    print("\n验证索引...")
    dense_tool = agent.dense_tool
    sparse_tool = agent.sparse_tool
    
    if dense_tool and dense_tool.retriever:
        dense_count = dense_tool.retriever.collection.count()
        print(f"✓ 稠密检索索引: {dense_count:,} 个文档块")
    else:
        print("❌ 稠密检索索引未初始化")
    
    if sparse_tool and sparse_tool.retriever:
        sparse_count = len(sparse_tool.retriever.documents)
        print(f"✓ 稀疏检索索引: {sparse_count:,} 个文档")
    else:
        print("❌ 稀疏检索索引未初始化")
    
    print("\n" + "=" * 60)
    print("索引构建成功！现在可以使用知识库进行检索了。")
    print("=" * 60)
    
except Exception as e:
    print(f"\n❌ 构建索引时出错: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

