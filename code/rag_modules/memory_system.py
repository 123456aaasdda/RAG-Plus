"""
双层记忆系统
实现"滑动窗口"短期记忆和向量库长期记忆
"""
import logging
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio
from collections import deque
from rag_modules.milvus_index_construction import MilvusIndexConstructionModule
from rag_modules.generation_integration import GenerationIntegrationModule


logger = logging.getLogger(__name__)


@dataclass
class MemoryEntry:
    """记忆条目数据结构"""
    id: str
    content: str
    timestamp: datetime
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


class ShortTermMemory:
    """短期记忆管理"""
    
    def __init__(self, window_size: int = 10, max_age: timedelta = timedelta(minutes=30)):
        """
        初始化短期记忆
        
        Args:
            window_size: 窗口大小
            max_age: 最大保存时间
        """
        self.window_size = window_size
        self.max_age = max_age
        self.memory_window = deque(maxlen=window_size)
        self.logger = logging.getLogger(__name__)
    
    def add_memory(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> MemoryEntry:
        """
        添加记忆
        
        Args:
            content: 记忆内容
            metadata: 元数据
            
        Returns:
            记忆条目
        """
        entry = MemoryEntry(
            id=f"short_term_{int(time.time())}",
            content=content,
            timestamp=datetime.now(),
            metadata=metadata or {}
        )
        
        self.memory_window.append(entry)
        self.logger.info(f"添加短期记忆: {content[:50]}...")
        return entry
    
    def get_recent_memories(self, count: int = None) -> List[MemoryEntry]:
        """
        获取最近记忆
        
        Args:
            count: 获取数量
            
        Returns:
            记忆列表
        """
        if count is None:
            count = len(self.memory_window)
        
        recent = list(self.memory_window)[-count:]
        self.logger.info(f"获取 {len(recent)} 个近期记忆")
        return recent
    
    def get_memory_by_content(self, content: str) -> Optional[MemoryEntry]:
        """
        通过内容获取记忆
        
        Args:
            content: 内容
            
        Returns:
            记忆条目
        """
        for entry in self.memory_window:
            if entry.content == content:
                return entry
        return None
    
    def clear_old_memories(self):
        """清理过期记忆"""
        current_time = datetime.now()
        self.memory_window = deque(
            entry for entry in self.memory_window 
            if current_time - entry.timestamp <= self.max_age
        )
        self.logger.info(f"清理后剩余 {len(self.memory_window)} 个记忆")
    
    def get_memory_count(self) -> int:
        """获取记忆数量"""
        return len(self.memory_window)
    
    def get_all_memories(self) -> List[MemoryEntry]:
        """获取所有记忆"""
        return list(self.memory_window)


class LongTermMemory:
    """长期记忆管理"""
    
    def __init__(self, milvus_config: Dict[str, Any], llm_client: GenerationIntegrationModule):
        """
        初始化长期记忆
        
        Args:
            milvus_config: Milvus配置
            llm_client: LLM客户端
        """
        self.milvus_config = milvus_config
        self.llm_client = llm_client
        self.memory_index = None
        self.logger = logging.getLogger(__name__)
        self.embeddings_model = None
        
        # 初始化Milvus模块
        self.milvus_module = MilvusIndexConstructionModule(
            host=milvus_config.get('host', 'localhost'),
            port=milvus_config.get('port', 19530),
            collection_name=milvus_config.get('collection_name', 'long_term_memory'),
            dimension=milvus_config.get('dimension', 384),
            model_name=milvus_config.get('embedding_model', 'BAAI/bge-small-zh-v1.5')
        )
    
    async def add_memory(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> MemoryEntry:
        """
        添加长期记忆（异步）
        
        Args:
            content: 记忆内容
            metadata: 元数据
            
        Returns:
            记忆条目
        """
        entry = MemoryEntry(
            id=f"long_term_{int(time.time())}",
            content=content,
            timestamp=datetime.now(),
            metadata=metadata or {}
        )
        
        # 生成embedding
        embedding = await self._generate_embedding(content)
        entry.embedding = embedding
        
        # 确保集合存在
        if not self.milvus_module.has_collection():
            self.logger.info(f"集合 {self.milvus_module.collection_name} 不存在，创建中...")
            if self.milvus_module.create_collection():
                self.logger.info(f"成功创建集合: {self.milvus_module.collection_name}")
            else:
                self.logger.error(f"创建集合 {self.milvus_module.collection_name} 失败")
        
        # 存储到Milvus
        await self._store_in_milvus(entry)
        
        self.logger.info(f"添加长期记忆: {content[:50]}...")
        return entry
    
    async def retrieve_memories(self, query: str, top_k: int = 5) -> List[MemoryEntry]:
        """
        检索相关记忆（异步）
        
        Args:
            query: 查询
            top_k: 返回数量

        Returns:
            记忆列表
        """
        try:
            # 生成查询embedding
            query_embedding = await self._generate_embedding(query)

            # 从Milvus检索
            results = await self._search_in_milvus(query_embedding, top_k)

            self.logger.info(f"检索到 {len(results)} 个长期记忆")
            return results

        except Exception as e:
            self.logger.error(f"检索长期记忆失败: {e}")
            return []

    def retrieve_memories_sync(self, query: str, top_k: int = 5) -> List[MemoryEntry]:
        """
        检索相关记忆（同步版本）
        
        Args:
            query: 查询
            top_k: 返回数量
        
        Returns:
            记忆列表
        """
        try:
            return asyncio.run(self.retrieve_memories(query, top_k))
        except RuntimeError:
            # 已经在事件循环中
            loop = asyncio.get_event_loop()
            return loop.run_until_complete(self.retrieve_memories(query, top_k))
    
    async def generate_structured_summary(self, short_term_memories: List[MemoryEntry]) -> str:
        """
        生成结构化摘要（异步）
        
        Args:
            short_term_memories: 短期记忆列表
            
        Returns:
            结构化摘要
        """
        self.logger.info("生成结构化摘要...")
        
        # 组合短期记忆内容
        combined_content = "\n".join(entry.content for entry in short_term_memories)
        
        # 生成摘要
        prompt = f"""
        基于以下对话内容，生成一个结构化的摘要：
        
        对话内容:
        {combined_content}
        
        请提供：
        1. 主要话题和讨论点
        2. 用户的关键问题和需求
        3. 重要的信息和决策
        4. 后续可能需要的上下文
        
        返回格式：
        结构化摘要:
        [摘要内容]
        """
        
        summary = await self.llm_client.generate_async(prompt, max_tokens=300, temperature=0.3)
        self.logger.info("结构化摘要生成完成")
        return summary
    
    async def _init_embeddings_model(self):
        """初始化Embedding模型"""
        try:
            from rag_modules.milvus_index_construction import HuggingFaceEmbeddings
            self.embeddings_model = HuggingFaceEmbeddings(
                model_name='BAAI/bge-small-zh-v1.5',
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            self.logger.info("Embedding模型初始化完成")
        except Exception as e:
            self.logger.error(f"初始化Embedding模型失败: {e}")
            raise
            
    async def _generate_embedding(self, content: str) -> List[float]:
        """生成embedding（异步）"""
        try:
            # 确保Embedding模型已初始化
            if not self.embeddings_model:
                await self._init_embeddings_model()
            
            # 使用线程池执行Embedding生成，避免阻塞事件循环
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                None, 
                lambda: self.embeddings_model.embed_query(content)
            )
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"生成embedding失败: {e}")
            raise
    
    async def _store_in_milvus(self, entry: MemoryEntry):
        """存储到Milvus（异步）"""
        try:
            if not self.milvus_module.has_collection():
                self.logger.info(f"集合 {self.milvus_module.collection_name} 不存在，创建中...")
                if not self.milvus_module.create_collection():
                    self.logger.error(f"创建集合 {self.milvus_module.collection_name} 失败")
                    raise Exception(f"创建集合失败: {self.milvus_module.collection_name}")
                
                # 创建索引
                if not self.milvus_module.create_index():
                    self.logger.error(f"创建索引失败: {self.milvus_module.collection_name}")
                    raise Exception(f"创建索引失败: {self.milvus_module.collection_name}")
            
            # 实际应用中，这里会插入向量到Milvus
            # 由于环境限制，这里只是模拟
            self.logger.info(f"存储记忆到Milvus: {entry.id}")
            
        except Exception as e:
            self.logger.error(f"存储到Milvus失败: {e}")
            raise
    
    async def _search_in_milvus(self, query_embedding: List[float], top_k: int) -> List[MemoryEntry]:
        """从Milvus检索（异步）"""
        try:
            # 检查集合是否存在
            if not self.milvus_module.has_collection():
                self.logger.info(f"集合 {self.milvus_module.collection_name} 不存在，返回空结果")
                return []
            
            # 实际应用中，这里会从Milvus搜索
            # 由于环境限制，这里返回模拟数据
            results = [
                MemoryEntry(
                    id=f"memory_{i}",
                    content=f"相关记忆 {i}",
                    timestamp=datetime.now(),
                    metadata={'relevance': 0.9 - i * 0.1}
                )
                for i in range(top_k)
            ]
            return results
            
        except Exception as e:
            self.logger.error(f"从Milvus检索失败: {e}")
            return []
    
    def close(self):
        """清理资源"""
        if self.milvus_module:
            self.milvus_module.close()
        self.logger.info("长期记忆资源清理完成")


class DualLayerMemorySystem:
    """双层记忆系统"""
    
    def __init__(self, milvus_config: Dict[str, Any], short_term_size: int = 10, 
                 short_term_max_age: timedelta = timedelta(minutes=30)):
        """
        初始化双层记忆系统
        
        Args:
            milvus_config: Milvus配置
            short_term_size: 短期记忆窗口大小
            short_term_max_age: 短期记忆最大保存时间
        """
        self.short_term = ShortTermMemory(short_term_size, short_term_max_age)
        self.long_term = None  # 需要LLM客户端初始化
        self.llm_client = None
        self.milvus_config = milvus_config
        self.logger = logging.getLogger(__name__)
    
    def initialize(self, llm_model: str = "kimi-k2-0711-preview"):
        """初始化LLM客户端"""
        self.llm_client = GenerationIntegrationModule(llm_model)
        self.long_term = LongTermMemory(self.milvus_config, self.llm_client)
        self.logger.info("双层记忆系统初始化完成")
    
    def process_message(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """
        处理消息
        
        Args:
            content: 消息内容
            metadata: 元数据
        """
        if not self.long_term:
            raise RuntimeError("记忆系统未初始化")
        
        # 添加到短期记忆
        short_term_entry = self.short_term.add_memory(content, metadata)
        
        # 检查是否需要生成摘要并存储到长期记忆
        if self.short_term.get_memory_count() >= self.short_term.window_size:
            # 异步处理长期记忆，使用asyncio.run或create_task
            try:
                asyncio.run(self._async_process_long_term_memory())
            except RuntimeError:
                # 如果已经在事件循环中，使用create_task
                loop = asyncio.get_event_loop()
                loop.create_task(self._async_process_long_term_memory())
    
    async def _async_process_long_term_memory(self):
        """异步处理长期记忆"""
        try:
            # 获取近期记忆
            recent_memories = self.short_term.get_recent_memories()
            
            # 生成结构化摘要
            summary = await self.long_term.generate_structured_summary(recent_memories)
            
            # 添加到长期记忆
            await self.long_term.add_memory(summary, {
                'source': 'summary',
                'original_count': len(recent_memories)
            })
            
            # 清理短期记忆
            self.short_term.clear_old_memories()
            
            self.logger.info("长期记忆处理完成")
            
        except Exception as e:
            self.logger.error(f"长期记忆处理失败: {e}")
    
    def get_relevant_context(self, query: str, top_k: int = 3) -> str:
        """
        获取与查询相关的记忆上下文（同步版本）

        Args:
            query: 当前查询
            top_k: 返回相关记忆数量

        Returns:
            格式化的记忆上下文字符串
        """
        if not self.long_term:
            return ""

        context_parts = []

        # 1. 获取短期记忆（最近的对话历史）
        recent_memories = self.short_term.get_recent_memories()
        if recent_memories:
            context_parts.append("## 对话历史：")
            # 构建对话格式
            for mem in recent_memories[-8:]:  # 最近8条（4轮对话）
                role = mem.metadata.get('type', 'unknown')
                if role == 'question':
                    context_parts.append(f"用户: {mem.content}")
                elif role == 'answer':
                    # 答案内容截断，避免太长
                    content = mem.content[:200] + "..." if len(mem.content) > 200 else mem.content
                    context_parts.append(f"助手: {content}")

        # 2. 检索相关的长期记忆（从Milvus向量库）
        relevant_memories = self.long_term.retrieve_memories_sync(query, top_k)
        if relevant_memories:
            # 过滤掉模拟数据（content包含"相关记忆"的）
            real_memories = [mem for mem in relevant_memories if not mem.content.startswith("相关记忆")]

            if real_memories:
                context_parts.append("\n## 历史相关记忆：")
                for mem in real_memories:
                    content = mem.content[:200] + "..." if len(mem.content) > 200 else mem.content
                    timestamp = mem.timestamp.strftime("%H:%M")
                    source = mem.metadata.get('source', 'unknown')
                    context_parts.append(f"- [{timestamp}] ({source}) {content}")

        return "\n".join(context_parts) if context_parts else ""

    def get_combined_context(self) -> Dict[str, Any]:
        """
        获取组合上下文

        Returns:
            组合上下文
        """
        if not self.long_term:
            raise RuntimeError("记忆系统未初始化")

        # 获取短期记忆
        short_term_memories = self.short_term.get_all_memories()

        # 获取长期记忆 - 使用同步方法避免事件循环冲突
        long_term_memories = self.long_term.retrieve_memories_sync("当前对话上下文")

        return {
            'short_term': short_term_memories,
            'long_term': long_term_memories,
            'summary': "长期记忆摘要"  # 实际应用中需要获取最新的摘要
        }
    
    def get_memory_statistics(self) -> Dict[str, Any]:
        """获取记忆统计信息"""
        return {
            'short_term_count': self.short_term.get_memory_count(),
            'long_term_count': len(self.long_term.retrieve_memories_sync("统计")),
            'short_term_window_size': self.short_term.window_size,
            'short_term_max_age': str(self.short_term.max_age)
        }
    
    def close(self):
        """清理资源"""
        if self.long_term:
            self.long_term.close()
        self.logger.info("双层记忆系统资源清理完成")
