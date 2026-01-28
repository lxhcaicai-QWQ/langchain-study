# LangChain 学习项目

完整的LangChain学习教程，使用Ollama本地模型。

## 环境要求
- Python 3.11+
- Ollama服务运行在 `http://192.168.31.218:11434`
- 模型：qwen2.5:3b（或其他兼容模型）

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 测试配置
```bash
python config.py
```

### 3. 开始学习
按顺序运行各教程文件：

```bash
# 基础：模型调用与提示词模板
python 01_basic.py

# 链式调用
python 02_chains.py

# 记忆
python 03_memory.py

# 工具使用
python 04_tools.py

# 代理
python 05_agents.py

# RAG检索增强
python 06_rag.py

# LangGraph工作流
python 07_langgraph.py
```

## 学习内容

### 01_basic.py - 基础
- ✓ 模型基本调用（invoke、batch、stream）
- ✓ PromptTemplate
- ✓ ChatPromptTemplate
- ✓ 输出解析器
- ✓ 少样本提示（Few-Shot）

### 02_chains.py - 链式调用
- ✓ LCEL表达式语言
- ✓ RunnablePassthrough
- ✓ RunnableLambda
- ✓ 并行链
- ✓ 顺序链
- ✓ 路由链

### 03_memory.py - 记忆
- ✓ ConversationBufferMemory
- ✓ ConversationBufferWindowMemory
- ✓ ConversationSummaryMemory
- ✓ 在链中使用记忆

### 04_tools.py - 工具使用
- ✓ 自定义工具
- ✓ 结构化工具
- ✓ 工具与链结合
- ✓ API调用工具

### 05_agents.py - 代理
- ✓ ReAct Agent
- ✓ 工具调用Agent
- ✓ 多步推理Agent
- ✓ 带记忆的Agent

### 06_rag.py - RAG检索增强
- ✓ 文档加载
- ✓ 文本分割
- ✓ 向量存储
- ✓ 检索和生成
- ✓ 完整RAG链

### 07_langgraph.py - LangGraph
- ✓ 状态图基础
- ✓ 节点和边
- ✓ 条件边
- ✓ 循环
- ✓ 人在环工作流
- ✓ 多代理系统

## 配置说明

### 修改模型配置
编辑 `config.py` 文件：

```python
MODEL_CONFIG = {
    "base_url": "http://192.168.31.218:11434/v1",  # Ollama API地址
    "api_key": "ollama",                            # API密钥
    "model": "qwen2.5:3b",                          # 模型名称
    "temperature": 0.7,                             # 温度参数
}
```

### 常用Ollama命令
```bash
# 查看已安装的模型
ollama list

# 拉取新模型
ollama pull qwen2.5:3b

# 运行模型
ollama run qwen2.5:3b

# 启动Ollama服务
ollama serve
```

## 注意事项

1. **模型兼容性**
   - Agent功能需要模型支持工具调用
   - 如果模型不支持，某些Agent演示可能失败
   - 建议使用支持function calling的模型

2. **RAG功能**
   - 完整RAG需要向量嵌入模型
   - 在Ollama中：`ollama pull nomic-embed-text`
   - 或者使用在线嵌入API

3. **性能优化**
   - 本地小模型响应可能较慢
   - 可以调整temperature参数控制输出随机性
   - 批量调用可以提高效率

## 学习建议

1. **按顺序学习**
   - 每个主题都有前后依赖关系
   - 先掌握基础再进阶

2. **动手实践**
   - 运行每个demo函数
   - 修改参数观察效果
   - 尝试组合不同概念

3. **理解原理**
   - 不要只看结果
   - 理解每个组件的作用
   - 理解数据如何流动

4. **构建项目**
   - 完成学习后尝试构建自己的应用
   - 可以做一个聊天机器人
   - 或者文档问答系统

## 故障排除

### 连接错误
```
Error: Connection refused
```
解决：检查Ollama服务是否启动

### 模型错误
```
Error: model not found
```
解决：检查模型名称是否正确，或下载所需模型

### 依赖错误
```
Error: No module named 'langchain'
```
解决：重新安装依赖 `pip install -r requirements.txt`

## 进阶学习

掌握基础后可以学习：
- LangServe（部署LangChain应用）
- LangSmith（调试和监控）
- 自定义链和代理
- 性能优化技巧
- 生产环境最佳实践

## 参考资源

- [LangChain官方文档](https://python.langchain.com/)
- [LangGraph文档](https://langchain-ai.github.io/langgraph/)
- [Ollama文档](https://ollama.ai/)

## 许可

仅供学习使用
