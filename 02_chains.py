"""
LangChain链式调用（Chains）教程

本教程涵盖：
1. LCEL（LangChain Expression Language）基础
2. RunnablePassthrough
3. RunnableLambda
4. 并行链
5. 顺序链
6. 路由链
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableBranch, RunnableParallel
from config import get_llm


def demo_1_lcel_basics():
    """演示1：LCEL基础"""
    print("=" * 60)
    print("演示1：LCEL基础")
    print("=" * 60)

    llm = get_llm()

    prompt = PromptTemplate(
        template="解释以下概念：{topic}",
        input_variables=["topic"]
    )

    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({"topic": "机器学习"})
    print(f"结果: {result}\n")


def demo_2_runnable_passthrough():
    """演示2：RunnablePassthrough"""
    print("=" * 60)
    print("演示2：RunnablePassthrough")
    print("=" * 60)

    llm = get_llm()

    prompt = PromptTemplate(
        template="将以下文本翻译成英文：{text}",
        input_variables=["text"]
    )

    chain = (
        {"text": RunnablePassthrough()} |
        prompt |
        llm |
        StrOutputParser()
    )

    result = chain.invoke("你好世界")
    print(f"翻译结果: {result}\n")


def demo_3_runnable_lambda():
    """演示3：RunnableLambda"""
    print("=" * 60)
    print("演示3：RunnableLambda")
    print("=" * 60)

    llm = get_llm()

    def process_text(text: str) -> dict:
        return {"text": text, "length": len(text)}

    chain = (
        RunnableLambda(process_text) |
        (lambda x: f"文本：{x['text']}，长度：{x['length']}") |
        llm |
        StrOutputParser()
    )

    result = chain.invoke("LangChain")
    print(f"结果: {result}\n")


def demo_4_parallel_chain():
    """演示4：并行链"""
    print("=" * 60)
    print("演示4：并行链")
    print("=" * 60)

    llm = get_llm()

    summary_prompt = PromptTemplate.from_template(
        "一句话总结：{content}"
    )

    critique_prompt = PromptTemplate.from_template(
        "一句话点评：{content}"
    )

    chain = RunnableParallel(
        summary=summary_prompt | llm | StrOutputParser(),
        critique=critique_prompt | llm | StrOutputParser()
    )

    result = chain.invoke({"content": "AI正在改变世界"})
    print(f"总结: {result['summary']}")
    print(f"点评: {result['critique']}\n")


def demo_5_sequential_chain():
    """演示5：顺序链"""
    print("=" * 60)
    print("演示5：顺序链")
    print("=" * 60)

    llm = get_llm()

    outline_prompt = PromptTemplate.from_template(
        "为{topic}写一个简短大纲"
    )

    story_prompt = PromptTemplate.from_template(
        "根据大纲写故事：{outline}"
    )

    chain = (
        RunnablePassthrough.assign(
            outline=outline_prompt | llm | StrOutputParser()
        )
        | RunnablePassthrough.assign(
            story=story_prompt | llm | StrOutputParser()
        )
    )

    result = chain.invoke({"topic": "勇敢的小猫"})
    print(f"大纲: {result['outline']}")
    print(f"故事: {result['story'][:100]}...\n")


def demo_6_routing_chain():
    """演示6：路由链"""
    print("=" * 60)
    print("演示6：路由链")
    print("=" * 60)

    llm = get_llm()

    math_prompt = PromptTemplate.from_template("数学题：{q}")
    general_prompt = PromptTemplate.from_template("通用问题：{q}")

    def route(inputs):
        return "math" if "计算" in inputs["q"] else "general"

    chain = (
        RunnablePassthrough.assign(category=route)
        | RunnableBranch(
            (lambda x: x["category"] == "math", math_prompt | llm | StrOutputParser()),
            general_prompt | llm | StrOutputParser(),
        )
    )

    result1 = chain.invoke({"q": "计算1+1"})
    result2 = chain.invoke({"q": "你好吗"})

    print(f"数学题: {result1}")
    print(f"通用问题: {result2}\n")


if __name__ == "__main__":
    demo_1_lcel_basics()
    demo_2_runnable_passthrough()
    demo_3_runnable_lambda()
    demo_4_parallel_chain()
    demo_5_sequential_chain()
    demo_6_routing_chain()

    print("\n" + "=" * 60)
    print("所有链式调用演示完成！")
    print("=" * 60)
