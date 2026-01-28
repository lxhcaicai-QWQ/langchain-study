"""
LangChain基础教程：模型调用与提示词模板

本教程涵盖：
1. 基本的模型调用
2. 提示词模板（PromptTemplate）
3. 聊天提示词模板（ChatPromptTemplate）
4. 输出解析器
5. 少样本提示（Few-Shot Prompting）
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder, FewShotPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.output_parsers import CommaSeparatedListOutputParser, StrOutputParser
from config import get_llm


def demo_1_basic_invoke():
    """演示1：最基本的模型调用"""
    print("=" * 60)
    print("演示1：基本模型调用")
    print("=" * 60)

    llm = get_llm()

    # 方式1：使用invoke
    response = llm.invoke("什么是Python？请用一句话回答。")
    print(f"回答: {response.content}\n")

    # 方式2：使用batch批量调用
    responses = llm.batch([
        "什么是JavaScript？",
        "什么是Java？"
    ])
    for i, resp in enumerate(responses, 1):
        print(f"问题{i}回答: {resp.content}")
    print()

    # 方式3：使用stream流式输出
    print("流式输出示例:")
    for chunk in llm.stream("请用三个词形容AI"):
        print(chunk.content, end="", flush=True)
    print("\n")


def demo_2_prompt_template():
    """演示2：使用提示词模板"""
    print("=" * 60)
    print("演示2：提示词模板")
    print("=" * 60)

    llm = get_llm()

    # 创建提示词模板
    prompt = PromptTemplate(
        input_variables=["product", "audience"],
        template="为{product}产品写一条面向{audience}的广告语。"
    )

    # 格式化提示词
    formatted_prompt = prompt.format(product="智能手表", audience="年轻人")
    print(f"提示词: {formatted_prompt}")

    # 使用模板调用模型
    response = llm.invoke(formatted_prompt)
    print(f"生成结果: {response.content}\n")


def demo_3_chat_prompt_template():
    """演示3：聊天提示词模板"""
    print("=" * 60)
    print("演示3：聊天提示词模板")
    print("=" * 60)

    llm = get_llm()

    # 创建聊天提示词模板
    chat_template = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的{role}。"),
        ("human", "{user_input}")
    ])

    # 格式化并调用
    messages = chat_template.format_messages(
        role="编程助手",
        user_input="Python中列表和元组有什么区别？"
    )

    response = llm.invoke(messages)
    print(f"回答: {response.content}\n")


def demo_4_chat_template_with_history():
    """演示4：带历史记录的聊天模板"""
    print("=" * 60)
    print("演示4：带历史记录的聊天模板")
    print("=" * 60)

    llm = get_llm()

    # 创建包含历史消息占位符的模板
    chat_template = ChatPromptTemplate.from_messages([
        ("system", "你是一个有帮助的AI助手。"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{user_input}")
    ])

    # 模拟对话历史
    history = [
        HumanMessage(content="我叫张三"),
        AIMessage(content="你好张三，很高兴认识你！")
    ]

    # 格式化消息
    messages = chat_template.format_messages(
        history=history,
        user_input="我刚才说我叫什么名字？"
    )

    response = llm.invoke(messages)
    print(f"回答: {response.content}\n")


def demo_5_output_parser():
    """演示5：输出解析器"""
    print("=" * 60)
    print("演示5：输出解析器")
    print("=" * 60)

    llm = get_llm()

    # 创建输出解析器
    output_parser = CommaSeparatedListOutputParser()
    format_instructions = output_parser.get_format_instructions()
    print(f"格式要求: {format_instructions}")

    # 创建提示词模板
    prompt = PromptTemplate(
        template="列出3种{topic}。\n{format_instructions}",
        input_variables=["topic"],
        partial_variables={"format_instructions": format_instructions}
    )

    # 调用
    chain = prompt | llm | output_parser
    result = chain.invoke({"topic": "编程语言"})

    print(f"解析后的结果: {result}")
    print(f"结果类型: {type(result)}\n")


def demo_6_str_output_parser():
    """演示6：字符串输出解析器（最常用）"""
    print("=" * 60)
    print("演示6：字符串输出解析器")
    print("=" * 60)

    llm = get_llm()

    prompt = PromptTemplate(
        template="用简单的语言解释{concept}。",
        input_variables=["concept"]
    )

    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({"concept": "递归"})

    print(f"解释: {result}")
    print(f"结果类型: {type(result)}\n")


def demo_7_few_shot_prompting():
    """演示7：少样本提示"""
    print("=" * 60)
    print("演示7：少样本提示")
    print("=" * 60)

    llm = get_llm()

    # 定义示例
    examples = [
        {"input": "苹果", "output": "红色"},
        {"input": "香蕉", "output": "黄色"},
        {"input": "菠菜", "output": "绿色"},
    ]

    # 创建示例提示词模板
    example_prompt = PromptTemplate(
        input_variables=["input", "output"],
        template="输入: {input}\n输出: {output}"
    )

    # 创建少样本提示模板
    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="根据以下示例回答问题：",
        suffix="输入: {input}\n输出:",
        input_variables=["input"]
    )

    formatted_prompt = few_shot_prompt.format(input="胡萝卜")
    print(f"格式化的提示词:\n{formatted_prompt}\n")

    response = llm.invoke(formatted_prompt)
    print(f"回答: {response.content}\n")


if __name__ == "__main__":
    demo_1_basic_invoke()
    demo_2_prompt_template()
    demo_3_chat_prompt_template()
    demo_4_chat_template_with_history()
    demo_5_output_parser()
    demo_6_str_output_parser()
    demo_7_few_shot_prompting()

    print("\n" + "=" * 60)
    print("所有基础演示完成！")
    print("=" * 60)
