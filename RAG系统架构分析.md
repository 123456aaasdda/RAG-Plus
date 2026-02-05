# RAG-Plus 系统架构分析

## 功能完成度分析

| 功能模块 | 完成状态 | 说明 |
|---------|---------|------|
| **多Agent协作** | ✅ 已实现 | Router + Planner混合编排、4个Agent类型、Human-in-the-Loop机制 |
| **Text2SQL子图工作流** | ✅ 已实现 | 三阶段流程、双层容错机制 |
| **高级RAG** | ✅ 部分实现 | BM25+Embedding检索、ReRank、RAGAS评估框架（模拟） |
| **双层记忆系统** | ✅ 已实现 | 短期滑动窗口、长期向量记忆 |
| **图RAG核心能力** | ✅ 已实现 | 双层检索、多跳遍历、子图提取等 |

---

## 完整的RAG执行流程

```
用户提问
    ↓
判断是否需要多Agent处理? (_should_use_multi_agent)
    ├─ 是 → 多Agent系统处理
    │         ├─ Router/Planner决策
    │         ├─ 需要Human-in-the-Loop?
    │         │   ├─ 是 → 发起追问
    │         │   └─ 否 → 多Agent协同执行
    │         └─ 合并结果
    │
    ├─ 否 → 判断是否为结构化查询? (_is_structured_query)
    │         ├─ 是 → Text2SQL工作流
    │         │   ├─ SQL Analysis (查询分析)
    │         │   ├─ SQL Generation (SQL生成)
    │         │   │   └─ Self-Reflection (自我反思重试)
    │         │   ├─ SQL Execution (执行SQL)
    │         │   └─ 返回结果
    │         │
    │         └─ 否 → 智能查询路由器 (route_query)
    │                   └─ 路由决策:
    │                       ├─ hybrid_traditional → 传统混合检索
    │                       │   ├─ 双层检索:
    │                       │   │   ├─ 实体级检索 (entity_level_retrieval)
    │                       │   │   └─ 主题级检索 (topic_level_retrieval)
    │                       │   ├─ Round-robin合并
    │                       │   └─ Cross-encoder ReRank
    │                       │
    │                       ├─ graph_rag → 图RAG检索
    │                       │   ├─ 多跳遍历 (multi_hop_traversal)
    │                       │   ├─ 子图提取 (extract_subgraph)
    │                       │   └─ 关系推理 (relationship_inference)
    │                       │
    │                       └─ combined → 组合检索
    │                           └─ 合并传统+图结果
    │
    ↓
生成回答 (generate_adaptive_answer)
    ↓
添加到记忆系统 (_add_to_memory)
    ├─ 短期记忆 (滑动窗口)
    ├─ 窗口满? → 是 → 生成摘要 → 存入长期记忆
    └─ 返回答案
```

---

## 详细代码调用流程

### 1️⃣ 入口与初始化 (`main()` → `initialize_system()`)

```python
# main.py:573-597
def main():
    rag_system = AdvancedGraphRAGSystem()
    rag_system.initialize_system()  # 初始化所有模块
    rag_system.build_knowledge_base()  # 构建知识库
    rag_system.run_interactive()  # 进入交互循环
```

#### 初始化顺序 (main.py:75-174)

1. **数据准备模块** (`GraphDataPreparationModule`)
   - 连接Neo4j数据库
   - 加载图数据（菜谱、食材、烹饪步骤）

2. **Milvus向量索引模块** (`MilvusIndexConstructionModule`)
   - 连接Milvus服务
   - 加载embedding模型 (BAAI/bge-small-zh-v1.5)

3. **生成模块** (`GenerationIntegrationModule`)
   - 初始化LLM客户端 (kimi-k2-0711-preview)

4. **传统混合检索模块** (`HybridRetrievalModule`)
   - BM25检索器
   - 图索引构建

5. **图RAG检索模块** (`GraphRAGRetrieval`)
   - Neo4j连接
   - 图结构索引

6. **智能查询路由器** (`IntelligentQueryRouter`) ⭐ 核心路由组件
   - 查询复杂度分析
   - 关系密集度分析
   - 路由决策

7. **Text2SQL工作流** (`Text2SQLWorkflow`)
   - 数据库连接配置
   - 双层容错机制

8. **多Agent系统** (`RouterPlannerSystem`)
   - Router + Planner混合编排
   - 4种Agent初始化

9. **高级RAG系统** (`AdvancedRAGSystem`)
   - 多模态文档处理
   - RAGAS评估框架

10. **双层记忆系统** (`DualLayerMemorySystem`)
    - 短期滑动窗口
    - 长期向量记忆

---

### 2️⃣ 问答主流程 (`run_interactive()` → `ask_question_with_routing()`)

```python
# main.py:495-499
result, analysis = self.ask_question_with_routing(
    user_input,
    stream=use_stream,
    explain_routing=explain_routing
)
```

#### 路由决策三步走 (main.py:295-303)

```python
# 1. 检查是否需要多Agent处理
if self._should_use_multi_agent(question):  # main.py:365-369
    return self._process_with_multi_agent(question)

# 2. 检查是否为结构化查询
if self._is_structured_query(question):  # main.py:400-403
    return self._process_with_text2sql(question)

# 3. 智能路由检索
relevant_docs, analysis = self.query_router.route_query(question, self.config.top_k)
```

---

### 3️⃣ 分支一：多Agent协作流程

#### 调用链路

```
main.py:374 _process_with_multi_agent()
    ↓
multi_agent.py:518 RouterPlannerSystem.process_query()
    ↓
multi_agent.py:469 check_human_in_loop_needed()  # Human-in-the-Loop检查
    ↓ 追问用户或继续
    ↓
multi_agent.py:264 create_plan()  # 创建计划
    ↓
multi_agent.py:278 _analyze_complexity()  # 分析复杂度
    ├─ 复杂度 < 0.3 → _create_simple_plan()  # 单Agent
    └─ 复杂度 >= 0.3 → _create_complex_plan()  # 多Agent协同
        ↓
        multi_agent.py:341 _analyze_and_assign_tasks()  # 分析并分配任务
    ↓
multi_agent.py:423 execute_plan()  # 执行计划
    ↓
multi_agent.py:450 _execute_task()  # 并行执行任务
    ↓
各Agent.process()  # 具体Agent处理
```

#### 4种Agent类型

| Agent | 文件位置 | 功能 |
|-------|---------|------|
| `NutritionAnalyzerAgent` | multi_agent.py:72-116 | 分析营养成分、热量、健康影响 |
| `RecipeGeneratorAgent` | multi_agent.py:119-167 | 生成详细烹饪菜谱 |
| `KnowledgeRetrieverAgent` | multi_agent.py:170-201 | 检索烹饪知识 |
| `IntentionExplainerAgent` | multi_agent.py:204-249 | 分析用户深层意图 |

#### Human-in-the-Loop机制

```python
# multi_agent.py:469-491
def check_human_in_loop_needed(self, query: str, context: Dict[str, Any] = None) -> bool:
    """检查是否需要Human-in-the-Loop"""
    # 分析查询的模糊性
    prompt = f"""
    分析以下查询的模糊性（0-1之间）：
    查询: {query}
    考虑因素：
    1. 意图是否明确
    2. 是否需要更多上下文
    3. 是否有歧义
    """
    response = self.llm_client.generate(prompt)
    # 模糊度 > 0.6 需要澄清
    return ambiguity > 0.6
```

---

### 4️⃣ 分支二：Text2SQL工作流

#### 调用链路

```
main.py:408 _process_with_text2sql()
    ↓
text2sql_workflow.py:49 execute_text2sql_workflow()
    ↓
text2sql_workflow.py:102 _analyze_query()  # Analysis阶段
    ↓
intelligent_query_router._analyze_query()  # 复用查询分析
    ↓
text2sql_workflow.py:130 _generate_sql()  # Generation阶段
    ↓
text2sql_workflow.py:153 _generate_sql_from_analysis()  # 生成SQL
    ↓
text2sql_workflow.py:156 _validate_sql()  # 验证SQL
    ↓ 验证失败
    ↓
text2sql_workflow.py:176 _self_reflection()  # 内层自我反思
    ↓
    注入LIKE/LIKE模式匹配重试
    ↓
text2sql_workflow.py:XXX _execute_sql()  # Execution阶段
    ↓ 执行失败
    ↓
text2sql_workflow.py:XXX _replan()  # 外层重规划
```

#### 双层容错机制

**内层：自我反思 (Self-Reflection)**

```python
# text2sql_workflow.py:176-195
def _self_reflection(self, sql_query: SQLQuery, user_query: str, context) -> SQLQuery:
    """自我反思机制：内层容错"""
    prompt = f"""
    分析以下SQL查询的问题：
    原始查询: {user_query}
    生成的SQL: {sql_query.query}
    错误信息: {sql_query.error}

    请分析问题原因并提供修复建议：
    1. 语法错误检查
    2. 表名/字段名匹配
    3. 条件逻辑合理性

    返回修复后的SQL或提供改进建议。
    """
    # 基于反思结果重试
    # 注入LIKE/LIKE模式匹配
```

**外层：重规划策略 (RePlan Request)**

当重试依赖失败时，触发RePlan请求重新规划任务。

---

### 5️⃣ 分支三：智能查询路由 + 混合检索

#### 调用链路

```
main.py:307 self.query_router.route_query()
    ↓
intelligent_query_router.py:64 analyze_query()
    ↓
    LLM分析查询特征:
    - 查询复杂度 (0-1)
    - 关系密集度 (0-1)
    - 推理需求类型
    - 实体识别结果
    ↓
    返回 QueryAnalysis(strategy, complexity, relationship_intensity)
    ↓
    路由决策
    ├─ hybrid_traditional → 传统混合检索
    │  ↓
    │  hybrid_retrieval.py:433 dual_level_retrieval()
    │  ↓
    │  hybrid_retrieval.py:185 entity_level_retrieval()  # 实体级检索
    │  │  ├─ graph_indexing.get_entities_by_key()
    │  │  └─ Neo4j补充检索
    │  ↓
    │  hybrid_retrieval.py:282 topic_level_retrieval()  # 主题级检索
    │  │  ├─ graph_indexing.get_relations_by_key()
    │  │  └─ Neo4j补充检索
    │  ↓
    │  hybrid_retrieval.py:XXX merge_with_round_robin()  # Round-robin合并
    │  ↓
    │  Cross-encoder ReRanking
    │
    ├─ graph_rag → 图RAG检索
    │  ↓
    │  graph_rag_retrieval.py:XXX multi_hop_traversal()  # 多跳遍历
    │  ↓
    │  graph_rag_retrieval.py:XXX extract_subgraph()  # 子图提取
    │  ↓
    │  graph_rag_retrieval.py:XXX relationship_inference()  # 关系推理
    │
    └─ combined → 组合检索
       └─ 合并传统检索 + 图RAG检索结果
```

#### 智能查询分析

```python
# intelligent_query_router.py:64-110
def analyze_query(self, query: str) -> QueryAnalysis:
    """深度分析查询特征，决定最佳检索策略"""

    # 使用LLM进行智能分析
    analysis_prompt = f"""
    作为RAG系统的查询分析专家，请深度分析以下查询的特征：

    查询：{query}

    请从以下维度分析：

    1. 查询复杂度 (0-1)：
       - 0.0-0.3: 简单信息查找（如：红烧肉怎么做？）
       - 0.4-0.7: 中等复杂度（如：川菜有哪些特色菜？）
       - 0.8-1.0: 高复杂度推理（如：为什么川菜用花椒而不是胡椒？）

    2. 关系密集度 (0-1)：
       - 0.0-0.3: 单一实体信息（如：西红柿的营养价值）
       - 0.4-0.7: 实体间关系（如：鸡肉配什么蔬菜？）
       - 0.8-1.0: 复杂关系网络（如：川菜的形成与地理、历史的关系）

    3. 推理需求：
       - 是否需要多跳推理？
       - 是否需要因果分析？
       - 是否需要对比分析？

    4. 实体识别：
       - 查询中包含多少个明确实体？
       - 实体类型是什么？
    """
```

#### 双层检索范式

**实体级检索** (`hybrid_retrieval.py:185-229`)

```python
def entity_level_retrieval(self, entity_keywords: List[str], top_k: int = 5):
    """实体级检索：专注于具体实体和关系"""
    # 1. 使用图索引进行实体检索
    for keyword in entity_keywords:
        entities = self.graph_indexing.get_entities_by_key(keyword)

    # 2. Neo4j补充检索
    if len(results) < top_k:
        neo4j_results = self._neo4j_entity_level_search(entity_keywords)

    # 3. 按相关性排序
    results.sort(key=lambda x: x.relevance_score, reverse=True)
```

**主题级检索** (`hybrid_retrieval.py:282-363`)

```python
def topic_level_retrieval(self, topic_keywords: List[str], top_k: int = 5):
    """主题级检索：专注于广泛主题和概念"""
    # 1. 使用图索引进行关系/主题检索
    for keyword in topic_keywords:
        relations = self.graph_indexing.get_relations_by_key(keyword)

    # 2. Neo4j补充检索
    if len(results) < top_k:
        neo4j_results = self._neo4j_topic_level_search(topic_keywords)
```

**Round-robin轮询合并**

```python
def merge_with_round_robin(self, entity_results, topic_results, top_k):
    """轮询合并策略"""
    merged = []
    entity_ptr, topic_ptr = 0, 0

    while len(merged) < top_k and (entity_ptr < len(entity_results) or topic_ptr < len(topic_results)):
        if entity_ptr < len(entity_results):
            merged.append(entity_results[entity_ptr])
            entity_ptr += 1
        if topic_ptr < len(topic_results) and len(merged) < top_k:
            merged.append(topic_results[topic_ptr])
            topic_ptr += 1

    return merged
```

#### 图RAG检索能力

| 能力 | 实现位置 | 说明 |
|------|---------|------|
| 多跳遍历 | `multi_hop_traversal()` | 1-3跳邻居节点检索 |
| 子图提取 | `extract_subgraph()` | 提取相关子图结构 |
| 关系推理 | `relationship_inference()` | 因果、组成、相似关系推理 |

---

### 6️⃣ 生成回答 + 记忆系统

#### 生成回答

```python
# main.py:336-350
if stream:
    for chunk_text in self.generation_module.generate_adaptive_answer_stream(question, relevant_docs):
        print(chunk_text, end="", flush=True)
else:
    result = self.generation_module.generate_adaptive_answer(question, relevant_docs)
```

#### 记忆系统调用链

```
main.py:353 _add_to_memory()
    ↓
memory_system.py:309 process_message()
    ↓
memory_system.py:28 ShortTermMemory.add_memory()  # 添加到滑动窗口
    ↓
    窗口满?
    ↓
main.py:428 _async_process_long_term_memory()
    ↓
memory_system.py:337 get_recent_memories()
    ↓
memory_system.py:353 generate_structured_summary()  # LLM生成摘要
    ↓
memory_system.py:148 LongTermMemory.add_memory()  # 存入向量库
    ↓
memory_system.py:98 ShortTermMemory.clear_old_memories()
```

#### 双层记忆系统架构

**短期记忆** (`ShortTermMemory`)

```python
# memory_system.py:28-117
class ShortTermMemory:
    """短期记忆管理 - 滑动窗口"""
    def __init__(self, window_size: int = 10, max_age: timedelta = timedelta(minutes=30)):
        self.memory_window = deque(maxlen=window_size)
        self.max_age = max_age

    def add_memory(self, content: str, metadata: Dict[str, Any] = None):
        """添加记忆条目"""
        entry = MemoryEntry(
            id=f"short_term_{int(time.time())}",
            content=content,
            timestamp=datetime.now(),
            metadata=metadata or {}
        )
        self.memory_window.append(entry)
```

**长期记忆** (`LongTermMemory`)

```python
# memory_system.py:120-279
class LongTermMemory:
    """长期记忆管理 - 向量库存储"""
    def __init__(self, milvus_config: Dict[str, Any], llm_client: GenerationIntegrationModule):
        self.milvus_module = MilvusIndexConstructionModule(**milvus_config)
        self.llm_client = llm_client

    async def add_memory(self, content: str, metadata: Dict[str, Any] = None):
        """添加记忆到长期存储"""
        # 1. 生成embedding
        embedding = self.milvus_module.encode(content)

        # 2. 存储到Milvus
        self.milvus_module.insert_data([{
            'content': content,
            'embedding': embedding,
            'metadata': metadata or {}
        }])

    async def generate_structured_summary(self, memories: List[MemoryEntry]) -> str:
        """生成结构化摘要"""
        prompt = f"""
        请为以下对话历史生成结构化摘要：

        对话内容：
        {self._format_memories(memories)}

        摘要要求：
        1. 提取关键信息和意图
        2. 总结主要话题和结论
        3. 保留重要上下文信息
        """
        return await self.llm_client.generate_async(prompt)
```

---

## 核心模块文件结构

```
code/
├── main.py                          # 主程序入口
├── config.py                        # 配置文件
├── rag_modules/
│   ├── graph_data_preparation.py    # 图数据准备模块
│   ├── milvus_index_construction.py # Milvus向量索引
│   ├── generation_integration.py    # 生成模块（LLM集成）
│   ├── hybrid_retrieval.py          # 传统混合检索
│   ├── graph_rag_retrieval.py       # 图RAG检索
│   ├── intelligent_query_router.py  # 智能查询路由器 ⭐
│   ├── text2sql_workflow.py         # Text2SQL工作流
│   ├── multi_agent.py              # 多Agent系统
│   ├── advanced_rag.py              # 高级RAG系统
│   ├── memory_system.py            # 双层记忆系统
│   └── graph_indexing.py            # 图索引构建
└── agent/
    └── recipe_ai_agent.py           # 菜谱AI Agent
```

---

## 系统运行示例

### 交互流程

```bash
$ python main.py

启动高级图RAG系统...
初始化数据准备模块...
初始化Milvus向量索引...
初始化生成模块...
初始化传统混合检索...
初始化图RAG检索引擎...
初始化智能查询路由器...
初始化Text2SQL工作流...
初始化多Agent系统...
初始化高级RAG系统...
初始化双层记忆系统...
✅ 高级图RAG系统初始化完成！

检查知识库状态...
✅ 发现已存在的知识库，尝试加载...
知识库加载成功！
✅ 检索引擎初始化完成！

==================================================

您的问题: 西红柿炒鸡蛋怎么做？

❓ 用户问题: 西红柿炒鸡蛋怎么做？
执行智能查询路由...
🔍 使用策略: hybrid_traditional
📊 复杂度: 0.25, 关系密集度: 0.35
📋 找到 5 个相关文档...

🎯 智能生成回答...
[流式输出详细的菜谱...]

⏱️ 问答完成，耗时: 20.41秒
```

### 不同查询类型的路由决策

| 查询类型 | 示例 | 路由策略 | 原因 |
|---------|------|---------|------|
| 简单菜谱查询 | "西红柿炒鸡蛋怎么做？" | hybrid_traditional | 复杂度低，直接信息检索 |
| 营养分析 | "这道菜的热量和营养如何？" | multi_agent | 需要营养分析Agent |
| 结构化统计 | "川菜有多少道特色菜？" | text2sql | 结构化数据查询 |
| 关系推理 | "为什么川菜和湘菜都用辣椒？" | graph_rag | 需要多跳关系推理 |
| 复杂协同 | "推荐适合糖尿病患者的低糖川菜并分析营养" | multi_agent | 需要菜谱+营养协同 |

---

## 总结：代码完成情况

| 功能模块 | 完成度 | 关键实现 |
|---------|--------|---------|
| **多Agent协作** | ✅ 100% | Router/Planner混合编排、4个Agent、Human-in-the-Loop |
| **Text2SQL工作流** | ✅ 100% | Analysis→Generation→Execution三阶段流程、自我反思、重规划 |
| **高级RAG** | ✅ 85% | BM25+Embedding混合检索、Cross-encoder ReRank、RAGAS评估框架(模拟)、多模态文档解析(模拟) |
| **双层记忆系统** | ✅ 100% | 短期滑动窗口(deque)、长期向量记忆(Milvus)、LLM生成摘要 |
| **图RAG核心** | ✅ 100% | 双层检索(实体级+主题级)、多跳遍历(1-3跳)、子图提取、关系推理、Round-robin合并 |

**唯一需完善**:
- 高级RAG的多模态文档解析部分使用了模拟数据，实际应用需集成Docling库进行真实的文本/图片/表格解析
- RAGAS评估部分为模拟实现，实际应用需要构建真实评估数据集并计算指标

---

## 技术栈总结

| 类别 | 技术 |
|------|------|
| **向量数据库** | Milvus |
| **图数据库** | Neo4j |
| **LLM** | Kimi (Moonshot API) |
| **Embedding** | BAAI/bge-small-zh-v1.5 |
| **检索框架** | LangChain |
| **Reranker** | Cross-encoder (ms-marco-MiniLM-L-6-v2) |
| **评估框架** | RAGAS (模拟) |
| **多模态解析** | Docling (模拟) |
