"""
LangGraph教程：构建复杂的工作流

本教程涵盖：
1. 状态图基础
2. 节点和边
3. 条件边
4. 循环和记忆
5. 实际应用示例
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, Literal
from config import get_llm


def demo_1_simple_state_graph():
    """演示1：简单的状态图"""
    print("=" * 60)
    print("演示1：简单的状态图")
    print("=" * 60)

    # 定义状态
    class State(TypedDict):
        message: str
        count: int

    # 定义节点函数
    def node_a(state: State) -> State:
        print(f"节点A收到: {state['message']}")
        return {"message": state["message"] + " -> A", "count": state["count"] + 1}

    def node_b(state: State) -> State:
        print(f"节点B收到: {state['message']}")
        return {"message": state["message"] + " -> B", "count": state["count"] + 1}

    # 创建图
    workflow = StateGraph(State)

    # 添加节点
    workflow.add_node("node_a", node_a)
    workflow.add_node("node_b", node_b)

    # 设置入口
    workflow.set_entry_point("node_a")

    # 添加边
    workflow.add_edge("node_a", "node_b")
    workflow.add_edge("node_b", END)

    # 编译图
    app = workflow.compile()

    # 执行
    result = app.invoke({"message": "开始", "count": 0})
    print(f"\n最终结果: {result}")
    print()


def demo_2_conditional_edges():
    """演示2：条件边"""
    print("=" * 60)
    print("演示2：条件边")
    print("=" * 60)

    class State(TypedDict):
        number: int
        result: str

    def process(state: State) -> State:
        num = state["number"]
        print(f"处理数字: {num}")
        return state

    def decide_next(state: State) -> Literal["even", "odd"]:
        """决策函数：根据数字奇偶性决定下一步"""
        num = state["number"]
        return "even" if num % 2 == 0 else "odd"

    def handle_even(state: State) -> State:
        print(f"{state['number']} 是偶数")
        return {"result": f"{state['number']}是偶数"}

    def handle_odd(state: State) -> State:
        print(f"{state['number']} 是奇数")
        return {"result": f"{state['number']}是奇数"}

    # 创建图
    workflow = StateGraph(State)

    workflow.add_node("process", process)
    workflow.add_node("even", handle_even)
    workflow.add_node("odd", handle_odd)

    workflow.set_entry_point("process")

    # 添加条件边
    workflow.add_conditional_edges(
        "process",
        decide_next,
        {
            "even": "even",
            "odd": "odd"
        }
    )

    workflow.add_edge("even", END)
    workflow.add_edge("odd", END)

    app = workflow.compile()

    # 测试不同数字
    for num in [4, 7, 10]:
        print(f"\n--- 测试数字 {num} ---")
        result = app.invoke({"number": num, "result": ""})
        print(f"结果: {result['result']}")

    print()


def demo_3_chatbot_with_memory():
    """演示3：带记忆的聊天机器人"""
    print("=" * 60)
    print("演示3：带记忆的聊天机器人")
    print("=" * 60)

    llm = get_llm()

    class State(TypedDict):
        messages: Annotated[list, add_messages]

    def chatbot_node(state: State) -> State:
        """聊天机器人节点"""
        messages = state["messages"]
        # 调用LLM
        response = llm.invoke(messages)
        return {"messages": [response]}

    # 创建图
    workflow = StateGraph(State)

    workflow.add_node("chatbot", chatbot_node)
    workflow.set_entry_point("chatbot")
    workflow.add_edge("chatbot", END)

    app = workflow.compile()

    # 模拟对话
    print("开始对话...\n")

    messages = [
        SystemMessage(content="你是一个有帮助的助手。")
    ]

    user_inputs = ["你好", "我叫张三", "我刚才说我叫什么？"]

    for user_input in user_inputs:
        print(f"用户: {user_input}")
        messages.append(HumanMessage(content=user_input))

        result = app.invoke({"messages": messages})
        messages = result["messages"]

        assistant_message = messages[-1]
        print(f"助手: {assistant_message.content}\n")

    print()


def demo_4_multi_agent_workflow():
    """演示4：多代理工作流"""
    print("=" * 60)
    print("演示4：多代理工作流")
    print("=" * 60)

    class State(TypedDict):
        task: str
        research: str
        draft: str
        review: str
        final_output: str

    llm = get_llm()

    def researcher(state: State) -> State:
        """研究节点：收集信息"""
        print(f"[研究] 正在研究: {state['task']}")
        # 模拟研究
        research = f"关于'{state['task']}'的研究信息：这是一个重要话题，需要深入了解。"
        print(f"[研究] 完成")
        return {"research": research}

    def writer(state: State) -> State:
        """写作节点：起草内容"""
        print(f"[写作] 根据研究起草内容")
        # 模拟写作
        draft = f"草稿：基于研究，{state['research']}"
        print(f"[写作] 完成")
        return {"draft": draft}

    def reviewer(state: State) -> State:
        """审核节点：审核内容"""
        print(f"[审核] 审核草稿")
        # 模拟审核
        review = f"审核意见：草稿内容完整，建议：可以进一步详细阐述。"
        print(f"[审核] 完成")
        return {"review": review}

    def finalizer(state: State) -> State:
        """最终节点：整合输出"""
        print(f"[整合] 整合最终输出")
        final = f"""
        任务：{state['task']}
        研究：{state['research']}
        草稿：{state['draft']}
        审核：{state['review']}
        """
        print(f"[整合] 完成")
        return {"final_output": final}

    # 创建工作流
    workflow = StateGraph(State)

    # 添加节点
    workflow.add_node("researcher", researcher)
    workflow.add_node("writer", writer)
    workflow.add_node("reviewer", reviewer)
    workflow.add_node("finalizer", finalizer)

    # 设置流程
    workflow.set_entry_point("researcher")
    workflow.add_edge("researcher", "writer")
    workflow.add_edge("writer", "reviewer")
    workflow.add_edge("reviewer", "finalizer")
    workflow.add_edge("finalizer", END)

    app = workflow.compile()

    # 执行
    result = app.invoke({"task": "人工智能的发展"})
    print(f"\n最终输出:\n{result['final_output']}")
    print()


def demo_5_loop_with_condition():
    """演示5：带循环的工作流"""
    print("=" * 60)
    print("演示5：带循环的工作流")
    print("=" * 60)

    class State(TypedDict):
        target: int
        current: int
        attempts: int
        status: str

    def attempt(state: State) -> State:
        """尝试节点"""
        current = state["current"]
        target = state["target"]
        attempts = state["attempts"]

        print(f"尝试 {attempts}: current={current}, target={target}")

        # 模拟：每次增加1
        new_current = current + 1
        return {"current": new_current, "attempts": attempts + 1}

    def should_continue(state: State) -> Literal["continue", "end"]:
        """判断是否继续"""
        if state["current"] >= state["target"]:
            return "end"
        return "continue"

    def finish(state: State) -> State:
        """结束节点"""
        print(f"完成！经过 {state['attempts']} 次尝试")
        return {"status": "completed"}

    # 创建图
    workflow = StateGraph(State)

    workflow.add_node("attempt", attempt)
    workflow.add_node("finish", finish)

    workflow.set_entry_point("attempt")

    # 添加条件边（循环）
    workflow.add_conditional_edges(
        "attempt",
        should_continue,
        {
            "continue": "attempt",  # 循环回attempt
            "end": "finish"
        }
    )

    workflow.add_edge("finish", END)

    app = workflow.compile()

    # 执行
    result = app.invoke({"target": 3, "current": 0, "attempts": 1, "status": "running"})
    print(f"\n最终状态: {result}")
    print()


def demo_6_human_in_loop():
    """演示6：人在环中的工作流"""
    print("=" * 60)
    print("演示6：人在环中的工作流")
    print("=" * 60)

    class State(TypedDict):
        input_text: str
        feedback: str
        approved: bool
        output: str

    llm = get_llm()

    def generate(state: State) -> State:
        """生成节点：LLM生成内容"""
        print(f"\n[生成] 输入: {state['input_text']}")

        prompt = f"请改进以下文本：{state['input_text']}"
        response = llm.invoke(prompt)

        print(f"[生成] 改进版本: {response.content}")
        return {"output": response.content}

    def human_review(state: State) -> State:
        """人工审核节点（模拟）"""
        # 在实际应用中，这里会等待人工输入
        print(f"\n[审核] 需要人工审核")
        print(f"生成的文本: {state['output']}")

        # 模拟人工决策
        import random
        approved = random.choice([True, False])
        feedback = "看起来不错" if approved else "需要修改"

        print(f"[审核] 决策: {'通过' if approved else '拒绝'}")
        print(f"[审核] 反馈: {feedback}")

        return {"approved": approved, "feedback": feedback}

    def should_regenerate(state: State) -> Literal["regenerate", "finish"]:
        """决定是否重新生成"""
        if not state["approved"]:
            return "regenerate"
        return "finish"

    def update_input(state: State) -> State:
        """根据反馈更新输入"""
        new_input = f"{state['input_text']} (要求: {state['feedback']})"
        return {"input_text": new_input}

    # 创建图
    workflow = StateGraph(State)

    workflow.add_node("generate", generate)
    workflow.add_node("human_review", human_review)
    workflow.add_node("update_input", update_input)

    workflow.set_entry_point("generate")

    # 添加条件边
    workflow.add_conditional_edges(
        "generate",
        lambda x: "review",  # 总是进入审核
        {"review": "human_review"}
    )

    workflow.add_conditional_edges(
        "human_review",
        should_regenerate,
        {
            "regenerate": "update_input",
            "finish": END
        }
    )

    workflow.add_edge("update_input", "generate")

    app = workflow.compile()

    # 执行（带限制防止无限循环）
    print("开始人在环工作流（最多3次迭代）\n")
    print("注意：这是演示，实际应用中需要真正的人工输入接口\n")

    # 由于是演示，我们手动控制迭代次数
    state = {"input_text": "写一段关于AI的文字", "feedback": "", "approved": False, "output": ""}

    for i in range(3):  # 最多3次
        print(f"--- 迭代 {i+1} ---")

        # 生成
        # 生成
        result = generate(state)
        state.update(result)

        # 模拟人工审核（第三次强制通过）
        if i == 2:
            state["approved"] = True
            state["feedback"] = "可以了"
        else:
            import random
            state["approved"] = random.choice([True, False])
            state["feedback"] = "再详细一点" if not state["approved"] else "很好"

        result = human_review(state)
        state.update(result)

        if state["approved"]:
            print(f"\n最终输出: {state.get('output', 'N/A')}")
            break
        else:
            result = update_input(state)
            state.update(result)

    print()


if __name__ == "__main__":
    print("LangGraph教程")
    print("=" * 60)
    print()

    demo_1_simple_state_graph()
    demo_2_conditional_edges()
    demo_3_chatbot_with_memory()
    demo_4_multi_agent_workflow()
    demo_5_loop_with_condition()
    demo_6_human_in_loop()

    print("\n" + "=" * 60)
    print("所有LangGraph演示完成！")
    print("=" * 60)
    print("\n关键概念总结：")
    print("1. State（状态）：工作流中传递的数据")
    print("2. Node（节点）：处理状态的函数")
    print("3. Edge（边）：连接节点，控制流程")
    print("4. Conditional Edge（条件边）：根据状态决定走向")
    print("5. 循环：通过条件边实现循环")
