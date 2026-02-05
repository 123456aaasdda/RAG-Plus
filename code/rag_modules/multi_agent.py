"""
多Agent协作模块
实现Router + Planner混合编排方案
支持多Agent协作和Human-in-the-Loop机制
"""
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum
import asyncio
from rag_modules.intelligent_query_router import IntelligentQueryRouter
from rag_modules.generation_integration import GenerationIntegrationModule
from rag_modules.text2sql_workflow import Text2SQLWorkflow
from rag_modules.advanced_rag import AdvancedRAGSystem


logger = logging.getLogger(__name__)


class AgentType(Enum):
    """Agent类型枚举"""
    NUTRITION_ANALYZER = "nutrition_analyzer"  # 营养分析Agent
    RECIPE_GENERATOR = "recipe_generator"     # 菜谱生成Agent
    KNOWLEDGE_RETRIEVER = "knowledge_retriever"  # 知识检索Agent
    INTENTION_EXPLAINER = "intention_explainer"  # 用户意图解释Agent


@dataclass
class AgentTask:
    """Agent任务数据结构"""
    task_id: str
    agent_type: AgentType
    query: str
    context: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"  # pending, in_progress, completed, failed
    result: Any = None
    error: Optional[str] = None


@dataclass
class MultiAgentPlan:
    """多Agent计划数据结构"""
    plan_id: str
    original_query: str
    tasks: List[AgentTask] = field(default_factory=list)
    status: str = "pending"  # pending, in_progress, completed, failed
    results: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class AgentBase:
    """Agent基类"""
    
    def __init__(self, agent_type: AgentType, llm_client: GenerationIntegrationModule):
        self.agent_type = agent_type
        self.llm_client = llm_client
        self.name = agent_type.value.replace('_', ' ').title()
    
    def can_handle(self, query: str, context: Dict[str, Any] = None) -> bool:
        """判断是否能处理该查询"""
        raise NotImplementedError
    
    async def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """处理查询"""
        raise NotImplementedError
    
    def explain_capability(self) -> str:
        """解释Agent能力"""
        raise NotImplementedError


class NutritionAnalyzerAgent(AgentBase):
    """营养分析Agent"""
    
    def __init__(self, llm_client: GenerationIntegrationModule):
        super().__init__(AgentType.NUTRITION_ANALYZER, llm_client)
    
    def can_handle(self, query: str, context: Dict[str, Any] = None) -> bool:
        """判断是否能处理营养分析相关查询"""
        nutrition_keywords = ['营养', '热量', '卡路里', '脂肪', '蛋白质', '维生素', '矿物质', '健康', '减肥', '增肌', '糖尿病', '高血压']
        return any(keyword in query for keyword in nutrition_keywords)
    
    async def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """处理营养分析查询"""
        logger.info(f"{self.name} 处理查询: {query}")
        
        prompt = f"""
        作为营养分析专家，请分析以下菜谱的营养成分和健康影响：
        
        用户查询: {query}
        
        请提供：
        1. 主要营养成分分析（热量、蛋白质、脂肪、碳水化合物等）
        2. 健康益处和潜在风险
        3. 适合的人群
        4. 改进建议（如有必要）
        
        返回格式：
        营养分析结果:
        [详细分析]
        """
        
        result = await self.llm_client.generate_async(prompt, max_tokens=400, temperature=0.3)
        return {
            'agent_type': self.agent_type.value,
            'result': result,
            'analysis': {
                'nutrition_facts': '分析结果',
                'health_impact': '健康影响',
                'recommendations': '建议'
            }
        }
    
    def explain_capability(self) -> str:
        """解释营养分析能力"""
        return "分析菜谱的营养成分、热量、健康影响，提供饮食建议和改进方案"


class RecipeGeneratorAgent(AgentBase):
    """菜谱生成Agent"""
    
    def __init__(self, llm_client: GenerationIntegrationModule):
        super().__init__(AgentType.RECIPE_GENERATOR, llm_client)
    
    def can_handle(self, query: str, context: Dict[str, Any] = None) -> bool:
        """判断是否能处理菜谱生成相关查询"""
        recipe_keywords = ['做法', '食谱', '菜谱', '烹饪', '怎么做', '制作', '烹饪方法', '步骤']
        return any(keyword in query for keyword in recipe_keywords)
    
    async def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """处理菜谱生成查询"""
        logger.info(f"{self.name} 处理查询: {query}")
        
        prompt = f"""
        作为菜谱生成专家，请根据以下需求生成详细的烹饪菜谱：
        
        用户查询: {query}
        
        请提供：
        1. 菜谱名称
        2. 所需食材和用量
        3. 详细制作步骤
        4. 烹饪技巧和注意事项
        5. 营养价值简介
        
        返回格式：
        菜谱名称: [名称]
        食材: [食材列表]
        制作步骤: [详细步骤]
        烹饪技巧: [技巧]
        """
        
        result = await self.llm_client.generate_async(prompt, max_tokens=500, temperature=0.4)
        return {
            'agent_type': self.agent_type.value,
            'result': result,
            'recipe': {
                'name': '菜谱名称',
                'ingredients': '食材列表',
                'steps': '制作步骤',
                'tips': '烹饪技巧'
            }
        }
    
    def explain_capability(self) -> str:
        """解释菜谱生成能力"""
        return "根据需求生成详细的烹饪菜谱，包括食材、步骤、技巧等"


class KnowledgeRetrieverAgent(AgentBase):
    """知识检索Agent"""
    
    def __init__(self, llm_client: GenerationIntegrationModule, rag_system: AdvancedGraphRAGSystem):
        super().__init__(AgentType.KNOWLEDGE_RETRIEVER, llm_client)
        self.rag_system = rag_system
    
    def can_handle(self, query: str, context: Dict[str, Any] = None) -> bool:
        """判断是否能处理知识检索相关查询"""
        # 所有查询都可以由知识检索Agent处理
        return True
    
    async def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """处理知识检索查询"""
        logger.info(f"{self.name} 处理查询: {query}")
        
        # 使用现有的RAG系统进行检索
        result, analysis = self.rag_system.ask_question_with_routing(query, stream=False)
        
        return {
            'agent_type': self.agent_type.value,
            'result': result,
            'retrieval_info': {
                'strategy': analysis.recommended_strategy.value,
                'complexity': analysis.query_complexity,
                'relationship_intensity': analysis.relationship_intensity
            }
        }
    
    def explain_capability(self) -> str:
        """解释知识检索能力"""
        return "检索烹饪知识，包括菜谱、食材信息、烹饪技巧等"


class IntentionExplainerAgent(AgentBase):
    """用户意图解释Agent"""
    
    def __init__(self, llm_client: GenerationIntegrationModule):
        super().__init__(AgentType.INTENTION_EXPLAINER, llm_client)
    
    def can_handle(self, query: str, context: Dict[str, Any] = None) -> bool:
        """判断是否能处理意图解释相关查询"""
        # 意图解释Agent可以处理所有查询，用于解释用户意图
        return True
    
    async def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """处理意图解释查询"""
        logger.info(f"{self.name} 处理查询: {query}")
        
        prompt = f"""
        作为用户意图解释专家，请分析以下查询的深层意图和需求：
        
        用户查询: {query}
        
        请分析：
        1. 用户的主要目标
        2. 潜在的次要目标
        3. 用户可能的背景和需求
        4. 建议的进一步澄清问题（如有必要）
        
        返回格式：
        意图分析:
        [分析结果]
        """
        
        result = await self.llm_client.generate_async(prompt, max_tokens=300, temperature=0.2)
        return {
            'agent_type': self.agent_type.value,
            'result': result,
            'intention_analysis': {
                'primary_goal': '主要目标',
                'secondary_goals': '次要目标',
                'user_context': '用户背景',
                'clarification_questions': '澄清问题'
            }
        }
    
    def explain_capability(self) -> str:
        """解释意图解释能力"""
        return "分析用户查询的深层意图，理解用户需求和背景"


class MultiAgentPlanner:
    """多Agent规划器"""
    
    def __init__(self, llm_client: GenerationIntegrationModule):
        self.llm_client = llm_client
        self.agents = {
            AgentType.NUTRITION_ANALYZER: NutritionAnalyzerAgent(llm_client),
            AgentType.RECIPE_GENERATOR: RecipeGeneratorAgent(llm_client),
            AgentType.KNOWLEDGE_RETRIEVER: KnowledgeRetrieverAgent(llm_client, None),  # 需要RAG系统实例
            AgentType.INTENTION_EXPLAINER: IntentionExplainerAgent(llm_client)
        }
    
    async def create_plan(self, query: str, context: Dict[str, Any] = None) -> MultiAgentPlan:
        """创建多Agent计划"""
        logger.info("创建多Agent计划...")
        
        # 分析查询复杂度
        complexity = self._analyze_complexity(query)
        
        # 如果查询简单，直接使用单个Agent
        if complexity < 0.3:
            return await self._create_simple_plan(query, context)
        
        # 复杂查询，创建多Agent计划
        return await self._create_complex_plan(query, context)
    
    async def _analyze_complexity(self, query: str) -> float:
        """分析查询复杂度"""
        prompt = f"""
        分析以下查询的复杂度（0-1之间）：
        
        查询: {query}
        
        考虑因素：
        1. 涉及的主题数量
        2. 需要的信息类型
        3. 逻辑关系的复杂性
        4. 用户需求的多样性
        
        返回格式：
        复杂度: [0-1之间的数值]
        """
        
        response = await self.llm_client.generate_async(prompt, max_tokens=100, temperature=0.1)
        try:
            complexity = float(response.split(':')[1].strip())
            return min(1.0, max(0.0, complexity))
        except:
            return 0.5
    
    async def _create_simple_plan(self, query: str, context: Dict[str, Any] = None) -> MultiAgentPlan:
        """创建简单计划"""
        logger.info("创建简单计划...")
        
        # 选择最合适的单个Agent
        best_agent = self._select_best_agent(query, context)
        
        plan = MultiAgentPlan(
            plan_id=f"plan_{int(time.time())}",
            original_query=query,
            status="pending"
        )
        
        task = AgentTask(
            task_id=f"task_{int(time.time())}",
            agent_type=best_agent,
            query=query,
            context=context or {}
        )
        
        plan.tasks.append(task)
        return plan
    
    async def _create_complex_plan(self, query: str, context: Dict[str, Any] = None) -> MultiAgentPlan:
        """创建复杂计划"""
        logger.info("创建复杂计划...")
        
        plan = MultiAgentPlan(
            plan_id=f"plan_{int(time.time())}",
            original_query=query,
            status="pending"
        )
        
        # 分析查询并分配任务
        tasks = await self._analyze_and_assign_tasks(query, context)
        plan.tasks = tasks
        
        return plan
    
    async def _analyze_and_assign_tasks(self, query: str, context: Dict[str, Any] = None) -> List[AgentTask]:
        """分析查询并分配任务"""
        tasks = []
        
        # 分析查询意图
        prompt = f"""
        分析以下查询，确定需要哪些Agent协同工作：
        
        查询: {query}
        
        可用的Agent：
        1. 营养分析Agent - 分析营养成分和健康影响
        2. 菜谱生成Agent - 生成详细的烹饪菜谱
        3. 知识检索Agent - 检索烹饪知识
        4. 意图解释Agent - 分析用户意图
        
        请列出需要的Agent和它们的具体任务：
        
        返回格式：
        需要的Agent:
        - [Agent类型]: [具体任务描述]
        """
        
        response = await self.llm_client.generate_async(prompt, max_tokens=300, temperature=0.3)
        
        # 解析响应并创建任务
        for agent_type, task_desc in self._parse_agent_assignments(response):
            task = AgentTask(
                task_id=f"task_{int(time.time())}",
                agent_type=agent_type,
                query=query,
                context={
                    'task_description': task_desc,
                    'original_query': query,
                    **(context or {})
                }
            )
            tasks.append(task)
        
        return tasks
    
    def _parse_agent_assignments(self, response: str) -> List[tuple]:
        """解析Agent分配结果"""
        assignments = []
        lines = response.split('\n')
        
        for line in lines:
            if '需要的Agent:' in line:
                continue
            
            if '- ' in line:
                parts = line.split(':')
                if len(parts) >= 2:
                    agent_type_str = parts[0].strip().lower()
                    task_desc = ':'.join(parts[1:]).strip()
                    
                    # 映射Agent类型
                    agent_type_map = {
                        '营养分析agent': AgentType.NUTRITION_ANALYZER,
                        '菜谱生成agent': AgentType.RECIPE_GENERATOR,
                        '知识检索agent': AgentType.KNOWLEDGE_RETRIEVER,
                        '意图解释agent': AgentType.INTENTION_EXPLAINER
                    }
                    
                    if agent_type_str in agent_type_map:
                        assignments.append((agent_type_map[agent_type_str], task_desc))
        
        return assignments
    
    def _select_best_agent(self, query: str, context: Dict[str, Any] = None) -> AgentType:
        """选择最佳Agent"""
        # 简单的选择逻辑
        nutrition_keywords = ['营养', '热量', '卡路里', '健康', '减肥', '增肌']
        recipe_keywords = ['做法', '食谱', '菜谱', '烹饪', '怎么做']
        
        if any(keyword in query for keyword in nutrition_keywords):
            return AgentType.NUTRITION_ANALYZER
        elif any(keyword in query for keyword in recipe_keywords):
            return AgentType.RECIPE_GENERATOR
        else:
            return AgentType.KNOWLEDGE_RETRIEVER
    
    async def execute_plan(self, plan: MultiAgentPlan, rag_system: Optional[AdvancedGraphRAGSystem] = None) -> MultiAgentPlan:
        """执行多Agent计划"""
        logger.info(f"执行计划: {plan.plan_id}")
        plan.status = "in_progress"
        
        # 设置RAG系统实例
        if rag_system:
            self.agents[AgentType.KNOWLEDGE_RETRIEVER] = KnowledgeRetrieverAgent(self.llm_client, rag_system)
        
        # 并行执行任务
        tasks = [self._execute_task(task, rag_system) for task in plan.tasks]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理结果
        for task, result in zip(plan.tasks, results):
            if isinstance(result, Exception):
                task.status = "failed"
                task.error = str(result)
            else:
                task.status = "completed"
                task.result = result
                plan.results[task.agent_type.value] = result
        
        plan.status = "completed"
        logger.info(f"计划执行完成: {plan.plan_id}")
        return plan
    
    async def _execute_task(self, task: AgentTask, rag_system: Optional[AdvancedGraphRAGSystem] = None) -> Dict[str, Any]:
        """执行单个任务"""
        logger.info(f"执行任务: {task.task_id} ({task.agent_type.value})")
        task.status = "in_progress"
        
        try:
            # 获取对应的Agent
            agent = self.agents.get(task.agent_type)
            if not agent:
                raise ValueError(f"未找到Agent: {task.agent_type.value}")
            
            # 执行任务
            result = await agent.process(task.query, task.context)
            return result
            
        except Exception as e:
            logger.error(f"任务执行失败: {task.task_id} - {e}")
            raise e
    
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
        
        返回格式：
        模糊度: [0-1之间的数值]
        """
        
        response = self.llm_client.generate(prompt, max_tokens=100, temperature=0.1)
        try:
            ambiguity = float(response.split(':')[1].strip())
            return ambiguity > 0.6
        except:
            return False
    
    def generate_human_in_loop_question(self, query: str) -> str:
        """生成Human-in-the-Loop问题"""
        prompt = f"""
        用户查询: {query}
        
        请生成一个澄清问题，以更好地理解用户意图：
        
        返回格式：
        澄清问题: [问题]
        """
        
        response = self.llm_client.generate(prompt, max_tokens=100, temperature=0.2)
        return response.strip()


class RouterPlannerSystem:
    """Router + Planner混合编排系统"""
    
    def __init__(self, llm_client: GenerationIntegrationModule, traditional_retrieval, graph_rag_retrieval, rag_system: Optional[AdvancedGraphRAGSystem] = None):
        self.llm_client = llm_client
        self.traditional_retrieval = traditional_retrieval
        self.graph_rag_retrieval = graph_rag_retrieval
        self.rag_system = rag_system
        self.planner = MultiAgentPlanner(llm_client)
    
    async def process_query(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """处理查询"""
        logger.info(f"处理查询: {query}")
        
        # 检查是否需要Human-in-the-Loop
        if self.planner.check_human_in_loop_needed(query, context):
            clarification = self.planner.generate_human_in_loop_question(query)
            logger.info(f"需要Human-in-the-Loop澄清: {clarification}")
            # 在实际应用中，这里可以返回给用户进行澄清
            return {
                'status': 'human_in_loop',
                'clarification_needed': clarification,
                'original_query': query
            }
        
        # 创建并执行计划
        plan = await self.planner.create_plan(query, context)
        executed_plan = await self.planner.execute_plan(plan, self.rag_system)
        
        # 合并结果
        final_result = self._merge_results(executed_plan)
        
        return {
            'status': 'completed',
            'query': query,
            'plan': executed_plan,
            'result': final_result,
            'execution_time': time.time()
        }
    
    def _merge_results(self, plan: MultiAgentPlan) -> Dict[str, Any]:
        """合并多Agent结果"""
        if not plan.results:
            return {'message': '没有可用的结果'}
        
        # 简单的合并逻辑
        merged = {}
        for agent_type, result in plan.results.items():
            merged[agent_type] = result.get('result', '无结果')
        
        return merged


# 示例使用
if __name__ == "__main__":
    import asyncio
    from rag_modules.generation_integration import GenerationIntegrationModule
    
    # 模拟初始化
    llm_client = GenerationIntegrationModule("kimi-k2-0711-preview")
    planner = MultiAgentPlanner(llm_client)
    
    # 示例查询
    query = "推荐适合糖尿病患者的低糖川菜，并分析营养"
    
    # 创建计划
    plan = asyncio.run(planner.create_plan(query))
    print(f"创建的计划: {plan}")
    
    # 执行计划（需要RAG系统实例）
    # result = asyncio.run(planner.execute_plan(plan))