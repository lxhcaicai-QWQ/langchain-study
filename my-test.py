"""
LangChain学习项目配置文件
使用自定义的LLM类来兼容Ollama
"""
import os

from langchain_core.language_models.llms import LLM
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from typing import Optional, List, Any

from langchain_openai import ChatOpenAI




# 全局配置
MYMODEL_CONFIG = {
    "base_url": "http://192.168.31.218:11434/v1",
    "model": "qwen3:1.7b",
    "temperature": 0.7,
}


def get_llm1(temperature=0.7):
    """获取配置好的LLM实例"""
    return ChatOpenAI(
        base_url=MYMODEL_CONFIG["base_url"],
        model=MYMODEL_CONFIG["model"],
        temperature=temperature,
        api_key="ollama",
        streaming=False
    )


if __name__ == "__main__":
    # 测试配置是否正确
    print("测试模型连接...")
    try:
        llm = get_llm1()
        response = llm.invoke("你好，请简单介绍一下你自己。")
        print("\n模型回答:")
        print(response)
        print("\n✓ 配置测试成功！")
    except Exception as e:
        print(f"\n✗ 配置测试失败: {e}")
        print("\n请检查:")
        print("1. Ollama服务是否启动")
        print("2. 模型名称是否正确")
        print("3. API地址是否可访问")
