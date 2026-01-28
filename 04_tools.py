"""
LangChain工具使用（Tools）教程

本教程涵盖：
1. 内置工具
2. 自定义工具
3. 结构化工具
4. 工具与链结合
"""

from langchain_openai import ChatOpenAI
from langchain_core.tools import StructuredTool, tool
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import requests
from datetime import datetime
from pydantic import BaseModel, Field
from config import get_llm


def demo_1_custom_tool():
    """演示1：创建自定义工具"""
    print("=" * 60)
    print("演示1：自定义工具")
    print("=" * 60)

    @tool
    def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
        """获取当前时间

        Args:
            format: 时间格式字符串

        Returns:
            格式化的当前时间
        """
        return datetime.now().strftime(format)

    @tool
    def calculate(expression: str) -> str:
        """计算数学表达式

        Args:
            expression: 数学表达式，如 "2+2" 或 "3*4"

        Returns:
            计算结果
        """
        try:
            result = eval(expression)
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算错误: {e}"

    # 测试工具
    print(get_current_time.invoke({"format": "%Y年%m月%d日"}))
    print(calculate.invoke({"expression": "123 * 456"}))
    print()


def demo_2_structured_tool():
    """演示2：结构化工具"""
    print("=" * 60)
    print("演示2：结构化工具")
    print("=" * 60)

    from pydantic import BaseModel, Field

    class WeatherInput(BaseModel):
        """天气查询输入"""
        city: str = Field(description="城市名称")
        unit: str = Field(description="温度单位：celsius 或 fahrenheit", default="celsius")

    def get_weather(city: str, unit: str = "celsius") -> str:
        """模拟获取天气信息"""
        # 这里是模拟数据，实际应用中可以调用真实API
        temp_c = 25 if city == "北京" else 20
        if unit == "fahrenheit":
            temp_f = temp_c * 9/5 + 32
            return f"{city}的天气: {temp_f}°F"
        return f"{city}的天气: {temp_c}°C"

    weather_tool = StructuredTool.from_function(
        func=get_weather,
        name="get_weather",
        description="获取指定城市的天气信息",
        args_schema=WeatherInput
    )

    print(weather_tool.invoke({"city": "北京", "unit": "celsius"}))
    print(weather_tool.invoke({"city": "上海", "unit": "fahrenheit"}))
    print()


def demo_3_tool_with_chain():
    """演示3：工具与链结合"""
    print("=" * 60)
    print("演示3：工具与链结合")
    print("=" * 60)

    llm = get_llm()

    @tool
    def search_wikipedia(query: str) -> str:
        """搜索维基百科（模拟）"""
        # 模拟搜索结果
        mock_results = {
            "Python": "Python是一种高级编程语言...",
            "AI": "人工智能是计算机科学的一个分支...",
        }
        return mock_results.get(query, f"未找到{query}的相关信息")

    # 创建让LLM决定是否使用工具的链
    prompt = ChatPromptTemplate.from_template("""
    你是一个助手。如果用户询问信息，使用search_wikipedia工具。
    用户问题：{question}
    """)

    # 注意：这需要agent才能真正实现工具调用
    # 这里仅展示工具的使用
    result = search_wikipedia.invoke({"query": "Python"})
    print(f"工具调用结果: {result}\n")


def demo_4_api_tool():
    """演示4：API调用工具"""
    print("=" * 60)
    print("演示4：API调用工具")
    print("=" * 60)

    @tool
    def get_ip_info() -> str:
        """获取本机IP信息（使用免费API）"""
        try:
            response = requests.get("https://api.ipify.org?format=json", timeout=5)
            data = response.json()
            return f"公网IP: {data.get('ip', 'Unknown')}"
        except Exception as e:
            return f"获取失败: {e}"

    @tool
    def get_joke() -> str:
        """获取一个随机笑话（模拟）"""
        jokes = [
            "为什么程序员总是混淆圣诞节和万圣节？因为 Oct 31 == Dec 25",
            "一个SQL查询走进酒吧，看到两张表，问：我可以JOIN你们吗？",
        ]
        import random
        return random.choice(jokes)

    print(get_ip_info.invoke({}))
    print(get_joke.invoke({}))
    print()


def demo_5_multi_tool():
    """演示5：多个工具组合"""
    print("=" * 60)
    print("演示5：多个工具组合")
    print("=" * 60)

    @tool
    def get_length(text: str) -> str:
        """计算文本长度"""
        return f"文本长度: {len(text)}"

    @tool
    def to_uppercase(text: str) -> str:
        """转换为大写"""
        return text.upper()

    @tool
    def reverse_text(text: str) -> str:
        """反转文本"""
        return text[::-1]

    text = "Hello LangChain"

    print(f"原文: {text}")
    print(get_length.invoke({"text": text}))
    print(to_uppercase.invoke({"text": text}))
    print(reverse_text.invoke({"text": text}))
    print()


def demo_6_tool_error_handling():
    """演示6：工具错误处理"""
    print("=" * 60)
    print("演示6：工具错误处理")
    print("=" * 60)

    @tool
    def safe_divide(a: float, b: float) -> str:
        """安全除法，处理除零错误"""
        try:
            if b == 0:
                return "错误：除数不能为零"
            return f"结果: {a / b:.2f}"
        except Exception as e:
            return f"计算错误: {e}"

    print(safe_divide.invoke({"a": 10, "b": 2}))
    print(safe_divide.invoke({"a": 10, "b": 0}))
    print()


if __name__ == "__main__":
    demo_1_custom_tool()
    demo_2_structured_tool()
    demo_3_tool_with_chain()
    demo_4_api_tool()
    demo_5_multi_tool()
    demo_6_tool_error_handling()

    print("\n" + "=" * 60)
    print("所有工具演示完成！")
    print("=" * 60)
