"""
LangChain RAG（检索增强生成）教程

本教程涵盖：
1. 文档加载
2. 文本分割
3. 向量存储
4. 检索和生成
"""

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from config import get_llm


def demo_1_text_splitter():
    """演示1：文本分割器"""
    print("=" * 60)
    print("演示1：文本分割器")
    print("=" * 60)

    # 示例文本
    text = """
    Python是一种高级编程语言，由Guido van Rossum于1991年首次发布。
    Python的设计哲学强调代码的可读性和简洁的语法。
    Python支持多种编程范式，包括面向对象、命令式、函数式和过程式编程。

    Java是一种面向对象编程语言，由Sun Microsystems于1995年发布。
    Java的设计理念是"一次编写，到处运行"（Write Once, Run Anywhere）。
    Java广泛应用于企业级应用开发、安卓应用开发等领域。

    JavaScript是一种脚本语言，主要用于网页开发。
    JavaScript由Netscape公司的Brendan Eich于1995年创建。
    JavaScript是Web开发的三大核心技术之一，与HTML和CSS并列。
    """

    # 方式1：按字符分割
    char_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=100,
        chunk_overlap=20,
        length_function=len
    )

    chunks = char_splitter.split_text(text)
    print(f"分割成 {len(chunks)} 个块:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n块{i} (长度{len(chunk)}): {chunk[:50]}...")

    # 方式2：递归分割（推荐）
    print("\n" + "-" * 40)
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        length_function=len,
        separators=["\n\n", "\n", "。", "，", " ", ""]
    )

    chunks_recursive = recursive_splitter.split_text(text)
    print(f"\n递归分割成 {len(chunks_recursive)} 个块")
    print()


def demo_2_create_sample_docs():
    """演示2：创建示例文档"""
    print("=" * 60)
    print("演示2：创建示例文档")
    print("=" * 60)

    # 创建示例文档目录
    os.makedirs("sample_docs", exist_ok=True)

    docs = {
        "sample_docs/python.txt": """
Python是一种广泛使用的高级编程语言。

特点：
1. 语法简洁清晰
2. 丰富的标准库
3. 跨平台
4. 社区活跃

应用领域：
- Web开发（Django、Flask）
- 数据科学（Pandas、NumPy）
- 人工智能（TensorFlow、PyTorch）
- 自动化脚本
        """,

        "sample_docs/java.txt": """
Java是一种面向对象编程语言。

特点：
1. 跨平台（JVM）
2. 强类型
3. 多线程
4. 自动内存管理

应用领域：
- 企业级应用
- Android开发
- 大数据处理（Hadoop）
- 桌面应用
        """,

        "sample_docs/javascript.txt": """
JavaScript是一种脚本语言。

特点：
1. 动态类型
2. 函数式编程
3. 事件驱动
4. 解释执行

应用领域：
- 网页开发
- Node.js后端
- 移动应用（React Native）
- 桌面应用（Electron）
        """
    }

    for filename, content in docs.items():
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content.strip())
        print(f"创建文档: {filename}")

    print()


def demo_3_load_and_split():
    """演示3：加载和分割文档"""
    print("=" * 60)
    print("演示3：加载和分割文档")
    print("=" * 60)

    # 先创建示例文档
    demo_2_create_sample_docs()

    # 加载文档
    loader = TextLoader("sample_docs/python.txt", encoding="utf-8")
    documents = loader.load()

    print(f"加载的文档数: {len(documents)}")
    print(f"文档内容长度: {len(documents[0].page_content)}")

    # 分割文档
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )

    splits = text_splitter.split_documents(documents)
    print(f"\n分割后的块数: {len(splits)}")

    for i, split in enumerate(splits[:3], 1):
        print(f"\n块{i}: {split.page_content[:50]}...")
    print()


def demo_4_vector_store():
    """演示4：向量存储"""
    print("=" * 60)
    print("演示4：向量存储")
    print("=" * 60)

    # 创建示例文档
    demo_2_create_sample_docs()

    # 加载文档
    loader = TextLoader("sample_docs/python.txt", encoding="utf-8")
    documents = loader.load()

    # 分割
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )
    splits = text_splitter.split_documents(documents)

    # 创建向量存储（使用简单的嵌入）
    print("创建向量存储...")

    try:
        # 使用OpenAI兼容的嵌入
        embeddings = OpenAIEmbeddings(
            base_url="http://192.168.31.218:11434/v1",
            api_key="ollama"
        )

        # 创建FAISS索引
        vectorstore = FAISS.from_documents(
            documents=splits,
            embedding=embeddings
        )

        print("向量存储创建成功！")

        # 检索测试
        query = "Python有什么特点？"
        print(f"\n查询: {query}")
        print("相关文档:")

        docs = vectorstore.similarity_search(query, k=2)
        for i, doc in enumerate(docs, 1):
            print(f"\n结果{i}:")
            print(doc.page_content)

    except Exception as e:
        print(f"向量存储创建失败（可能需要嵌入模型）: {e}")
        print("提示：Ollama需要单独运行嵌入模型，如 nomic-embed-text")
    print()


def demo_5_simple_rag():
    """演示5：简单RAG系统"""
    print("=" * 60)
    print("演示5：简单RAG系统")
    print("=" * 60)

    llm = get_llm()

    # 创建示例文档
    demo_2_create_sample_docs()

    # 加载和分割
    loader = TextLoader("sample_docs/python.txt", encoding="utf-8")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    splits = text_splitter.split_documents(documents)

    print("注意：完整RAG需要向量嵌入功能")
    print("如果Ollama没有嵌入模型，将使用简化版本\n")

    # 简化版：直接使用文档作为上下文
    context = documents[0].page_content

    prompt = PromptTemplate.from_template("""
    根据以下上下文回答问题：

    上下文：
    {context}

    问题：{question}

    答案：
    """)

    chain = prompt | llm | StrOutputParser()

    question = "Python有哪些应用领域？"
    print(f"问题: {question}")

    result = chain.invoke({
        "context": context,
        "question": question
    })

    print(f"\n答案: {result}")
    print()


def demo_6_rag_with_retriever():
    """演示6：带检索器的RAG"""
    print("=" * 60)
    print("演示6：带检索器的RAG")
    print("=" * 60)

    llm = get_llm()

    # 创建示例文档
    demo_2_create_sample_docs()

    # 加载多个文档
    loaders = [
        TextLoader("sample_docs/python.txt", encoding="utf-8"),
        TextLoader("sample_docs/java.txt", encoding="utf-8"),
    ]

    all_docs = []
    for loader in loaders:
        all_docs.extend(loader.load())

    # 分割
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    splits = text_splitter.split_documents(all_docs)

    print(f"总文档数: {len(all_docs)}")
    print(f"分割后的块数: {len(splits)}")

    # 简化版：使用关键词匹配检索
    def simple_retriever(query, k=2):
        """简单的关键词检索器"""
        results = []
        for split in splits:
            # 计算查询中关键词在文档中的出现次数
            score = sum(1 for word in query.split() if word in split.page_content)
            if score > 0:
                results.append((score, split))

        # 按相关性排序
        results.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in results[:k]]

    # 测试检索
    query = "Python的应用领域"
    print(f"\n查询: {query}")
    print("检索到的文档:")

    retrieved_docs = simple_retriever(query)
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\n文档{i}: {doc.page_content[:80]}...")

    print("\n提示：生产环境应使用向量嵌入进行语义检索")
    print()


def demo_7_rag_chain():
    """演示7：完整的RAG链"""
    print("=" * 60)
    print("演示7：完整的RAG链")
    print("=" * 60)

    llm = get_llm()

    # RAG提示词模板
    prompt = PromptTemplate.from_template("""
    你是一个有帮助的助手。根据以下检索到的上下文回答问题。

    上下文：
    {context}

    问题：{question}

    如果上下文中没有相关信息，请说"根据提供的上下文，我无法回答这个问题"。

    答案：
    """)

    # 模拟检索结果
    mock_context = """
    Python是一种广泛使用的高级编程语言。
    应用领域包括：
    - Web开发（Django、Flask）
    - 数据科学（Pandas、NumPy）
    - 人工智能（TensorFlow、PyTorch）
    - 自动化脚本
    """

    # 创建RAG链
    rag_chain = (
        {
            "context": lambda x: mock_context,
            "question": lambda x: x["question"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # 测试
    questions = [
        "Python有哪些应用领域？",
        "Python适合做Web开发吗？"
    ]

    for q in questions:
        print(f"\n问题: {q}")
        answer = rag_chain.invoke({"question": q})
        print(f"答案: {answer}")

    print()


if __name__ == "__main__":
    demo_1_text_splitter()
    demo_2_create_sample_docs()
    demo_3_load_and_split()
    demo_4_vector_store()
    demo_5_simple_rag()
    demo_6_rag_with_retriever()
    demo_7_rag_chain()

    print("\n" + "=" * 60)
    print("所有RAG演示完成！")
    print("=" * 60)
    print("\n提示：")
    print("1. 完整的RAG需要向量嵌入模型（如nomic-embed-text）")
    print("2. 在Ollama中运行：ollama pull nomic-embed-text")
    print("3. 或者使用在线API（如OpenAI embeddings）")
