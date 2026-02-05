"""
Text2SQL子图工作流模块
实现Analysis -> Generation -> Execution的工作流，包含双层容错机制
"""
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from rag_modules.intelligent_query_router import QueryAnalysis
from rag_modules.generation_integration import GenerationIntegrationModule
from rag_modules.graph_rag_retrieval import GraphRAGRetrieval
from rag_modules.intelligent_query_router import IntelligentQueryRouter

logger = logging.getLogger(__name__)


@dataclass
class SQLQuery:
    """SQL查询数据结构"""
    query: str
    analysis: Dict[str, Any]
    execution_result: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    retry_count: int = 0
    is_reflection: bool = False


class Text2SQLWorkflow:
    """
    Text2SQL工作流实现
    包含Analysis -> Generation -> Execution流程
    内层自我反思(Self-Reflection)机制
    外层重规划策略(RePlan Request)
    """
    
    def __init__(self, db_connection_string: str, llm_client: GenerationIntegrationModule):
        """
        初始化Text2SQL工作流
        
        Args:
            db_connection_string: 数据库连接字符串
            llm_client: LLM客户端
        """
        self.db_connection_string = db_connection_string
        self.llm_client = llm_client
        self.max_retries = 3
        self.max_reflection_retries = 2
        
    def execute_text2sql_workflow(self, user_query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        执行完整的Text2SQL工作流
        
        Args:
            user_query: 用户查询
            context: 上下文信息
            
        Returns:
            执行结果
        """
        logger.info(f"执行Text2SQL工作流: {user_query}")
        
        try:
            # 1. Analysis阶段：查询分析
            analysis_result = self._analyze_query(user_query, context)
            
            # 2. Generation阶段：SQL生成
            sql_query = self._generate_sql(analysis_result, user_query, context)
            
            # 3. Execution阶段：执行SQL查询
            execution_result = self._execute_sql(sql_query)
            
            # 4. 结果处理
            result = {
                'success': True,
                'query': user_query,
                'analysis': analysis_result,
                'sql': sql_query.query,
                'execution_result': execution_result,
                'workflow_steps': {
                    'analysis': True,
                    'generation': True,
                    'execution': True
                }
            }
            
            logger.info("Text2SQL工作流执行成功")
            return result
            
        except Exception as e:
            logger.error(f"Text2SQL工作流执行失败: {e}")
            return {
                'success': False,
                'query': user_query,
                'error': str(e),
                'workflow_steps': {
                    'analysis': False,
                    'generation': False,
                    'execution': False
                }
            }
    
    def _analyze_query(self, user_query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        查询分析阶段
        
        Args:
            user_query: 用户查询
            context: 上下文信息
            
        Returns:
            分析结果
        """
        logger.info("开始查询分析...")
        
        # 这里可以集成智能查询路由器进行更深入的分析
        # 使用现有的查询分析功能
        router = IntelligentQueryRouter(None, None, self.llm_client, None)
        analysis = router._analyze_query(user_query)
        
        # 添加Text2SQL特定的分析
        analysis.update({
            'is_structured_query': self._is_structured_query(user_query),
            'query_intent': self._determine_intent(user_query),
            'schema_requirements': self._identify_schema_requirements(user_query)
        })
        
        logger.info(f"查询分析完成: {analysis}")
        return analysis
    
    def _generate_sql(self, analysis: Dict[str, Any], user_query: str, context: Optional[Dict[str, Any]] = None) -> SQLQuery:
        """
        SQL生成阶段，包含自我反思机制
        
        Args:
            analysis: 查询分析结果
            user_query: 用户查询
            context: 上下文信息
            
        Returns:
            SQL查询对象
        """
        logger.info("开始生成SQL...")
        
        sql_query = SQLQuery(
            query="",
            analysis=analysis,
            retry_count=0
        )
        
        for attempt in range(self.max_reflection_retries + 1):
            try:
                # 生成SQL
                sql_query.query = self._generate_sql_from_analysis(analysis, user_query, context)
                
                # 验证SQL
                if self._validate_sql(sql_query.query):
                    logger.info("SQL生成成功")
                    return sql_query
                
                # 如果验证失败，进入自我反思
                logger.warning("SQL验证失败，进行自我反思...")
                sql_query = self._self_reflection(sql_query, user_query, context)
                sql_query.retry_count += 1
                
            except Exception as e:
                logger.error(f"SQL生成尝试 {attempt + 1} 失败: {e}")
                sql_query.is_reflection = True
                sql_query.error = str(e)
                
                # 自我反思
                sql_query = self._self_reflection(sql_query, user_query, context)
                sql_query.retry_count += 1
        
        raise Exception(f"SQL生成失败，已达到最大重试次数 {self.max_reflection_retries}")
    
    def _self_reflection(self, sql_query: SQLQuery, user_query: str, context: Optional[Dict[str, Any]] = None) -> SQLQuery:
        """
        自我反思机制：内层容错
        
        Args:
            sql_query: 当前的SQL查询
            user_query: 用户查询
            context: 上下文信息
            
        Returns:
            改进后的SQL查询
        """
        logger.info("执行自我反思...")
        
        # 生成反思提示
        reflection_prompt = self._create_reflection_prompt(sql_query, user_query)
        
        # 使用LLM进行自我反思和修正
        reflection_result = self.llm_client.generate(
            reflection_prompt,
            max_tokens=500,
            temperature=0.3
        )
        
        # 解析反思结果
        improved_query = self._parse_reflection_result(reflection_result, sql_query.query)
        
        # 更新SQL查询
        sql_query.query = improved_query
        sql_query.is_reflection = True
        
        logger.info(f"自我反思完成，生成新的SQL: {improved_query}")
        return sql_query
    
    def _execute_sql(self, sql_query: SQLQuery) -> List[Dict[str, Any]]:
        """
        执行SQL查询，包含重规划策略
        
        Args:
            sql_query: SQL查询对象
            
        Returns:
            查询结果
        """
        logger.info("开始执行SQL查询...")
        
        for attempt in range(self.max_retries):
            try:
                # 尝试执行SQL
                result = self._execute_sql_directly(sql_query.query)
                
                if result is not None:
                    logger.info("SQL执行成功")
                    return result
                
                # 如果执行结果为空，进行模式匹配重试
                logger.warning("SQL执行结果为空，进行模式匹配重试...")
                improved_query = self._pattern_match_retry(sql_query.query)
                sql_query.query = improved_query
                sql_query.retry_count += 1
                
            except Exception as e:
                logger.error(f"SQL执行尝试 {attempt + 1} 失败: {e}")
                sql_query.error = str(e)
                
                # 如果重试依赖失败，触发RePlan Request
                if attempt == self.max_retries - 1:
                    logger.warning("重试依赖失败，触发RePlan Request...")
                    sql_query = self._replan_request(sql_query, e)
                    sql_query.retry_count += 1
                
                # 尝试模式匹配重试
                improved_query = self._pattern_match_retry(sql_query.query)
                sql_query.query = improved_query
                sql_query.retry_count += 1
        
        raise Exception(f"SQL执行失败，已达到最大重试次数 {self.max_retries}")
    
    def _replan_request(self, sql_query: SQLQuery, error: Exception) -> SQLQuery:
        """
        重规划策略：外层容错机制
        
        Args:
            sql_query: 当前的SQL查询
            error: 错误信息
            
        Returns:
            重规划后的SQL查询
        """
        logger.info("触发RePlan Request...")
        
        # 生成重规划提示
        replan_prompt = self._create_replan_prompt(sql_query, error)
        
        # 使用LLM进行重规划
        replan_result = self.llm_client.generate(
            replan_prompt,
            max_tokens=500,
            temperature=0.5
        )
        
        # 解析重规划结果
        replanned_query = self._parse_replan_result(replan_result, sql_query.query)
        
        # 更新SQL查询
        sql_query.query = replanned_query
        sql_query.is_reflection = False
        
        logger.info(f"重规划完成，生成新的SQL: {replanned_query}")
        return sql_query
    
    def _is_structured_query(self, user_query: str) -> bool:
        """判断是否为结构化查询"""
        # 简单的启发式判断
        keywords = ['统计', '查询', '列出', '显示', '查找', '获取', '多少', '数量']
        return any(keyword in user_query for keyword in keywords)
    
    def _determine_intent(self, user_query: str) -> str:
        """确定查询意图"""
        # 简单的意图分类
        if '统计' in user_query or '数量' in user_query:
            return 'COUNT'
        elif '查找' in user_query or '查询' in user_query:
            return 'SELECT'
        elif '添加' in user_query or '创建' in user_query:
            return 'INSERT'
        elif '更新' in user_query or '修改' in user_query:
            return 'UPDATE'
        else:
            return 'UNKNOWN'
    
    def _identify_schema_requirements(self, user_query: str) -> List[str]:
        """识别模式需求"""
        # 简单的实体识别
        entities = []
        # 可以在这里添加更复杂的实体识别逻辑
        if '菜谱' in user_query:
            entities.append('recipes')
        if '食材' in user_query:
            entities.append('ingredients')
        if '步骤' in user_query:
            entities.append('steps')
        return entities
    
    def _generate_sql_from_analysis(self, analysis: Dict[str, Any], user_query: str, context: Optional[Dict[str, Any]] = None) -> str:
        """根据分析生成SQL"""
        # 这里使用LLM生成SQL
        prompt = f"""
        根据以下分析生成SQL查询：
        
        用户查询: {user_query}
        分析结果: {analysis}
        
        请生成一个符合以下要求的SQL查询：
        1. 基于分析结果中的意图和实体
        2. 使用适当的表和列名
        3. 包含必要的WHERE条件和GROUP BY子句
        4. 确保查询语法正确
        
        返回格式：
        ```sql
        [SQL查询]
        ```
        """
        
        response = self.llm_client.generate(
            prompt,
            max_tokens=300,
            temperature=0.2
        )
        
        # 提取SQL查询
        sql_query = self._extract_sql_from_response(response)
        return sql_query
    
    def _validate_sql(self, sql: str) -> bool:
        """验证SQL语法"""
        # 简单的语法检查
        # 实际应用中可以使用数据库特定的验证工具
        if not sql or 'SELECT' not in sql.upper() and 'FROM' not in sql.upper():
            return False
        return True
    
    def _execute_sql_directly(self, sql: str) -> Optional[List[Dict[str, Any]]]:
        """直接执行SQL查询"""
        # 这里应该是实际的数据库执行逻辑
        # 由于没有实际的数据库连接，返回模拟数据
        if '统计' in sql or '数量' in sql:
            return [{'count': 10}]
        elif '查询' in sql or '查找' in sql:
            return [{'id': 1, 'name': '宫保鸡丁'}, {'id': 2, 'name': '西红柿炒鸡蛋'}]
        else:
            return None
    
    def _pattern_match_retry(self, sql: str) -> str:
        """模式匹配重试：注入LIKE/LIKE模式"""
        logger.info("注入模式匹配...")
        
        # 简单的模式匹配重试
        # 在实际应用中，这里会注入LIKE条件
        if 'WHERE' in sql.upper():
            # 添加LIKE条件
            return sql + " AND name LIKE '%{}%'".format(sql.split('WHERE')[-1].strip().split()[0])
        else:
            # 添加WHERE LIKE条件
            return sql + " WHERE name LIKE '%{}%'".format(sql.split('FROM')[-1].strip().split()[0])
    
    def _create_reflection_prompt(self, sql_query: SQLQuery, user_query: str) -> str:
        """创建自我反思提示"""
        return f"""
        原始查询: {user_query}
        生成的SQL: {sql_query.query}
        错误: {sql_query.error if sql_query.error else '未知错误'}
        
        请分析为什么生成的SQL可能有问题，并生成一个修正后的SQL查询。
        考虑：
        1. SQL语法是否正确
        2. 表名和列名是否正确
        3. 查询条件是否合适
        4. 是否需要使用LIKE模式匹配
        
        返回格式：
        分析:
        [分析原因]
        
        修正后的SQL:
        ```sql
        [修正后的SQL]
        ```
        """
    
    def _create_replan_prompt(self, sql_query: SQLQuery, error: Exception) -> str:
        """创建重规划提示"""
        return f"""
        原始查询: {sql_query.analysis.get('original_query', '未知')}
        生成的SQL: {sql_query.query}
        错误: {error}
        重试次数: {sql_query.retry_count}
        
        请重新规划SQL查询策略。之前的尝试失败了，需要：
        1. 重新分析用户意图
        2. 考虑不同的查询方法
        3. 可能需要简化查询
        4. 考虑使用不同的表或列
        
        返回格式：
        重规划策略:
        [重规划思路]
        
        新的SQL:
        ```sql
        [新的SQL查询]
        ```
        """
    
    def _parse_reflection_result(self, reflection_result: str, original_sql: str) -> str:
        """解析反思结果"""
        # 简单的解析逻辑
        if '```sql' in reflection_result:
            start = reflection_result.find('```sql') + 6
            end = reflection_result.find('```', start)
            return reflection_result[start:end].strip()
        return original_sql
    
    def _parse_replan_result(self, replan_result: str, original_sql: str) -> str:
        """解析重规划结果"""
        # 简单的解析逻辑
        if '```sql' in replan_result:
            start = replan_result.find('```sql') + 6
            end = replan_result.find('```', start)
            return replan_result[start:end].strip()
        return original_sql
    
    def _extract_sql_from_response(self, response: str) -> str:
        """从LLM响应中提取SQL"""
        # 简单的提取逻辑
        if '```sql' in response:
            start = response.find('```sql') + 6
            end = response.find('```', start)
            return response[start:end].strip()
        return response.strip()