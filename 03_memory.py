"""
LangChain记忆（Memory）教程

本教程涵盖：
1. 使用消息历史
2. 简单的对话记忆
3. 在链中使用记忆
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from config import get_llm


def demo_1_message_history():
    """演示1：基本的消息历史"""
    print("=" * 60)
    print("演示1：基本的消息历史")
    print("=" * 60)

    # 创建内存中的消息历史
    history = InMemoryChatMessageHistory()

    # 添加消息
    history.add_user_message("我叫张三")
    history.add_ai_message("你好张三，很高兴认识你！")
    history.add_user_message("我是一名程序员")

    # 查看历史
    print("消息历史:")
    for msg in history.messages:
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        print(f"{role}: {msg.content}")
    print()


def demo_2_simple_chat_with_history():
    """演示2：带历史的简单对话"""
    print("=" * 60)
    print("演示2：带历史的简单对话")
    print("=" * 60)

    llm = get_llm()

    # 创建提示词模板
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个有帮助的AI助手。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    # 创建链
    chain = prompt | llm

    # 初始历史
    history = InMemoryChatMessageHistory()
    history.add_user_message("我叫李四")
    history.add_ai_message("你好李四！")

    # 测试
    response = chain.invoke({
        "history": history.messages,
        "input": "我刚才说我叫什么名字？"
    })

    print(f"回答: {response.content}\n")


def demo_3_runnable_with_history():
    """演示3：使用RunnableWithMessageHistory"""
    print("=" * 60)
    print("演示3：使用RunnableWithMessageHistory")
    print("=" * 60)

    llm = get_llm()

    # 创建提示词
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个有帮助的AI助手。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    chain = prompt | llm

    # 创建历史存储
    store = {}

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    # 包装链
    runnable_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    # 多轮对话
    print("用户: 我叫王五")
    response1 = runnable_with_history.invoke(
        {"input": "我叫王五"},
        config={"configurable": {"session_id": "test_session"}}
    )
    print(f"助手: {response1.content}\n")

    print("用户: 我是一名医生")
    response2 = runnable_with_history.invoke(
        {"input": "我是一名医生"},
        config={"configurable": {"session_id": "test_session"}}
    )
    print(f"助手: {response2.content}\n")

    print("用户: 我刚才说我叫什么名字？")
    response3 = runnable_with_history.invoke(
        {"input": "我刚才说我叫什么名字？"},
        config={"configurable": {"session_id": "test_session"}}
    )
    print(f"助手: {response3.content}\n")

    print(f"会话中存储了 {len(store['test_session'].messages)} 条消息\n")


def demo_4_multiple_sessions():
    """演示4：多个独立会话"""
    print("=" * 60)
    print("演示4：多个独立会话")
    print("=" * 60)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个有帮助的AI助手。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    chain = prompt | llm

    # 多个会话存储
    store = {}

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    runnable_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    # 会话1
    print("=== 会话1 (用户A) ===")
    response1 = runnable_with_history.invoke(
        {"input": "我叫赵六"},
        config={"configurable": {"session_id": "user_a"}}
    )
    print(f"用户A: 我叫赵六")
    print(f"助手: {response1.content}\n")

    response2 = runnable_with_history.invoke(
        {"input": "我住在北京"},
        config={"configurable": {"session_id": "user_a"}}
    )
    print(f"用户A: 我住在北京")
    print(f"助手: {response2.content}\n")

    # 会话2（独立的）
    print("=== 会话2 (用户B) ===")
    response3 = runnable_with_history.invoke(
        {"input": "我叫什么名字？"},
        config={"configurable": {"session_id": "user_b"}}
    )
    print(f"用户B: 我叫什么名字？")
    print(f"助手: {response3.content}\n")

    # 回到会话1
    print("=== 回到会话1 (用户A) ===")
    response4 = runnable_with_history.invoke(
        {"input": "我住在哪里？"},
        config={"configurable": {"session_id": "user_a"}}
    )
    print(f"用户A: 我住在哪里？")
    print(f"助手: {response4.content}\n")


def demo_5_manual_history_management():
    """演示5：手动管理历史"""
    print("=" * 60)
    print("演示5：手动管理历史")
    print("=" * 60)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个有帮助的AI助手。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    chain = prompt | llm

    # 手动维护历史
    history = []

    def chat(user_input: str, history: list) -> str:
        """处理对话并更新历史"""
        # 添加用户消息
        history.append(HumanMessage(content=user_input))

        # 调用链
        response = chain.invoke({"input": user_input, "history": history})

        # 添加AI回复到历史
        history.append(response)

        return response.content

    # 对话
    inputs = ["我叫孙七", "我今年25岁", "我刚才说我叫什么名字？今年多大？"]

    for user_input in inputs:
        print(f"用户: {user_input}")
        response = chat(user_input, history)
        print(f"助手: {response}\n")

    print(f"历史中共有 {len(history)} 条消息\n")


if __name__ == "__main__":
    demo_1_message_history()
    demo_2_simple_chat_with_history()
    demo_3_runnable_with_history()
    demo_4_multiple_sessions()
    demo_5_manual_history_management()

    print("\n" + "=" * 60)
    print("所有记忆演示完成！")
    print("=" * 60)
