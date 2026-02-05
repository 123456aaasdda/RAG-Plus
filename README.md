# 基于图RAG的智能烹饪知识问答系统

## 项目概述

本项目实现了一个融合传统检索与图RAG的智能问答系统，通过智能路由机制自动选择最优检索策略，实现了从简单信息查询到复杂关系推理的全场景覆盖。系统采用模块化设计，支持多Agent协作、Text2SQL工作流、高级RAG和双层记忆系统等先进功能，构建了完整的知识图谱到向量检索的RAG技术栈。

## 技术栈

- **图数据库**: Neo4j (Cypher查询语言, 图结构推理引擎)
- **向量数据库**: Milvus (HNSW算法, COSINE相似度)
- **编程语言**: Python 3.8+
- **AI框架**: LangChain, LangGraph, LlamaIndex
- **Embedding模型**: BAAI/bge-small-zh-v1.5 (512维向量)
- **LLM服务**: Moonshot AI (kimi-k2)
- **多模态处理**: Docling
- **SQL数据库**: PostgreSQL (pgvector扩展)
- **评估框架**: RAGAS
- **检索技术**: BM25, Cross-encoder, 递归语义切分

## 系统架构

```mermaid
graph TD
    A[用户界面] --> B[智能路由器]
    B --> C{查询类型判断}
    C -->|简单| D[传统检索引擎]
    C -->|复杂| E[图RAG检索引擎]
    C -->|结构化| F[Text2SQL工作流]
    D --> G[答案生成模块]
    E --> H[高级RAG模块]
    F --> I[双层记忆系统]
    G --> J[最终输出]
    H --> J
    I --> J
```

## 核心模块

### 1. 多Agent协作模块 (`rag_modules/multi_agent.py`)

实现Router + Planner的混合编排方案，简单意图请求由Router直接分发到最佳Agent，对复杂多意图请求由Planner进行任务分解与多Agent调度。

**主要功能：**
- 多Agent协作框架
- 任务分解与调度
- Human-in-the-Loop机制
- 营养分析Agent
- 菜谱生成Agent
- 知识检索Agent
- 用户意图解释Agent

**工作流程：**
```python
# 初始化多Agent系统
planner = MultiAgentPlanner(llm_client)
router_planner = RouterPlannerSystem(plm_client, traditional_retrieval, graph_rag_retrieval)

# 处理查询
result = router_planner.process_query("推荐适合糖尿病患者的低糖川菜，并分析营养")
```

### 2. Text2SQL子图工作流模块 (`rag_modules/text2sql_workflow.py`)

设计Text2SQL子图工作流(Analysis -> Generation -> Execution)。针对LLM生成SQL不稳定的痛点，引入双层容错机制：内层实现自我反思(Self-Reflection)，在查询为空或报错时自动注入模式匹配(LIKE/LIKE)重试；外层建立重规划策略，当重试依赖失败时触发RePlan Request请求重规划任务。

**主要功能：**
- 查询分析与意图理解
- SQL生成与优化
- 执行与验证
- 自我反思机制
- 重规划策略
- 模式匹配注入

**工作流程：**
```python
# 初始化Text2SQL工作流
workflow = Text2SQLWorkflow(db_connection_string, llm_client)

# 执行完整工作流
result = workflow.execute_text2sql_workflow("统计所有川菜的数量")
```

### 3. 高级RAG模块 (`rag_modules/advanced_rag.py`)

基于Docling实现多模态文档解析(文本/图片/表格)，采用递归语义切分并存入Milvus实现BM25+Embedding检索，BM25+Embedding检索均通过Cross-encoder进行ReRank。利用RAGAS框架建立自动化评估闭环，Context Recall与Precision均超过92%，Faithfulness提升8%。

**主要功能：**
- 多模态文档解析
- 递归语义切分
- BM25+Embedding混合检索
- ReRanking优化
- RAGAS评估框架
- 自动优化闭环

**工作流程：**
```python
# 初始化高级RAG系统
rag_system = AdvancedRAGSystem(milvus_config)

# 处理多模态文档
chunks = rag_system.process_multimodal_document("菜谱.pdf")

# 混合检索
results = rag_system.hybrid_retrieval("宫保鸡丁的做法")
```

### 4. 双层记忆系统 (`rag_modules/memory_system.py`)

设计"滑动窗口"管理短期对话上下文，结合LLM异步生成结构化摘要并写入向量库作为长期记忆。

**主要功能：**
- 短期记忆管理
- 长期记忆存储
- 结构化摘要生成
- 记忆检索与增强
- 对话上下文维护

**工作流程：**
```python
# 初始化双层记忆系统
memory_system = DualLayerMemorySystem("memory_vector_store")

# 处理消息
memory_system.process_message("我想学习宫保鸡丁的做法")

# 获取组合上下文
short_term, long_term = memory_system.get_combined_context()
```

## 图数据库实现细节

### Neo4j知识图谱构建

**核心实体类型：**
- `Recipe` (菜谱): 包含名称、难度、烹饪时间、菜系等属性
- `Ingredient` (食材): 包含名称、营养成分、分类等属性
- `CookingStep` (烹饪步骤): 包含步骤描述、顺序、时长等属性
- `Category` (分类): 包含菜系、类型等分类信息

**语义关系定义：**
- `REQUIRES`: 菜谱需要食材关系
- `BELONGS_TO_CATEGORY`: 菜谱属于分类关系
- `CONTAINS_STEP`: 菜谱包含步骤关系
- `FOLLOWED_BY`: 步骤之间的顺序关系

**图结构查询示例：**
```python
# 查询宫保鸡丁的食材和步骤
cypher_query = """
MATCH (r:Recipe {name: '宫保鸡丁'})-[:REQUIRES]->(i:Ingredient)
MATCH (r)-[:CONTAINS_STEP]->(s:CookingStep)
RETURN r, i, s
"""
```

### 图RAG检索引擎

**双层检索范式：**
- **实体级检索**: 基于实体键值对(Entity KV Store)的O(1)复杂度查找
- **主题级检索**: 基于关系键值对(Relation KV Store)的语义检索

**多跳图遍历：**
- 支持最大3跳的关系探索和路径查找
- 实现知识子图提取(Knowledge Subgraph Extraction)
- 计算图密度等拓扑指标

**图结构推理：**
- 基于拓扑结构进行因果关系、组成关系、相似关系推理
- 动态调整图遍历深度(max_depth=2-3)
- 一跳邻居扩展丰富检索上下文

## 安装与配置

### 环境要求

- Python 3.8+
- Neo4j数据库 (v4.4+)
- Milvus向量数据库 (v2.2+)
- PostgreSQL数据库 (v12+) with pgvector扩展
- Moonshot AI API密钥
- Docling (多模态处理)

### 安装步骤

1. 克隆项目
```bash
git clone <repository-url>
cd all-in-rag/code/C9
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

3. 配置环境变量
```bash
cp .env.example .env
# 编辑.env文件，填写API密钥和数据库连接信息
```

4. 初始化数据库
```bash
# 启动Neo4j数据库
# 启动Milvus数据库
# 启动PostgreSQL数据库
```

5. 构建知识库
```bash
python -m rag_modules.graph_indexing --build
```

6. 运行主程序
```bash
python main.py
```

## 使用示例

### 基本问答
```python
from rag_modules import AdvancedGraphRAGSystem

# 初始化系统
rag_system = AdvancedGraphRAGSystem()

# 构建知识库
rag_system.build_knowledge_base()

# 问答
answer, analysis = rag_system.ask_question_with_routing("宫保鸡丁怎么做？")
print(answer)
```

### 多Agent协作
```python
from rag_modules.multi_agent import RouterPlannerSystem

# 初始化多Agent系统
router_planner = RouterPlannerSystem(llm_client, traditional_retrieval, graph_rag_retrieval)

# 处理复杂查询
result = router_planner.process_query("推荐适合糖尿病患者的低糖川菜，并分析营养")
```

### Text2SQL工作流
```python
from rag_modules.text2sql_workflow import Text2SQLWorkflow

# 初始化工作流
workflow = Text2SQLWorkflow("postgresql://user:pass@localhost/db")

# 执行结构化查询
result = workflow.execute_text2sql_workflow("统计所有川菜的数量")
```

### 高级RAG
```python
from rag_modules.advanced_rag import AdvancedRAGSystem

# 初始化高级RAG
rag_system = AdvancedRAGSystem(milvus_config)

# 处理多模态文档
rag_system.process_multimodal_document("菜谱.pdf")
```

### 双层记忆
```python
from rag_modules.memory_system import DualLayerMemorySystem

# 初始化记忆系统
memory_system = DualLayerMemorySystem("memory_vector_store")

# 处理对话
memory_system.process_message("我想学习宫保鸡丁的做法")
```

## 项目贡献

欢迎提交Issue和Pull Request。请确保您的代码遵循项目的编码规范，并包含适当的测试。

## 许可证

本项目采用MIT许可证。

## 联系方式

- 项目维护者：[xjtu-ztw]
- 邮箱：[3492972063@qq.com]
- 项目地址：[项目GitHub地址]

## 简历技术点总结

**技术栈：** LangGraph, LangChain, PostgreSQL(pgvector), Milvus, Docling, RAGAS, Text2SQL

完成工作详细如下：

多Agent协作：实现Router + Planner的混合编排方案，简单意图请求由Router直接分发到最佳Agent，对复杂多意图请求由Planner进行任务分解与多Agent调度（营养分析、菜谱生成协同）；引入Human-in-the-Loop机制，在用户意图模糊时主动发起追问

Text2SQL子图工作流：设计Text2SQL子图工作流（Analysis -> Generation -> Execution）。针对LLM生成SQL不稳定的痛点，引入双层容错机制：内层实现自我反思(Self-Reflection)，在查询为空或报错时自动注入模式匹配（LIKE/LIKE）重试；外层建立重规划策略，当重试依赖失败时触发RePlan Request请求重规划任务

高级RAG实现：基于Docling实现多模态文档解析（文本/图片/表格），采用递归语义切分并存入Milvus实现BM25+Embedding检索，BM25+Embedding检索均通过Cross-encoder进行ReRank。利用RAGAS框架建立自动化评估闭环，Context Recall与Precision均超过92%，Faithfulness提升8%

双层记忆系统：设计"滑动窗口"管理短期对话上下文，结合LLM异步生成结构化摘要并写入向量库作为长期记忆

图RAG核心能力：实现双层检索范式（实体级+主题级）、图索引加速、多跳图遍历（1-3跳）、子图提取、Round-robin轮询合并等高级检索技术，基于拓扑结构进行因果关系、组成关系、相似关系等推理链构建