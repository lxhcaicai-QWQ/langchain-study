"""
LangChain代理（Agents）教程 - 简化版

本教程演示：
1. 工具定义
2. 工具绑定
3. 基本工具调用
注意：完整Agent功能需要模型支持function calling
"""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import get_llm


def demo_1_basic_tools():
    """演示1：基本工具定义和使用"""
    print("=" * 60)
    print("演示1：基本工具定义和使用")
    print("=" * 60)

    # 定义工具
    @tool
    def calculator(expression: str) -> str:
        """计算数学表达式，例如: 2+2 或 3*4"""
        try:
            result = eval(expression)
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算错误: {e}"

    @tool
    def get_weather(city: str) -> str:
        """获取指定城市的天气信息"""
        weather_data = {
            "北京": "晴天，25°C",
            "上海": "多云，28°C",
            "深圳": "阴天，30°C"
        }
        return weather_data.get(city, f"{city}的天气信息暂无")

    @tool
    def get_current_time() -> str:
        """获取当前时间"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 直接使用工具
    print("工具1 - 计算器:")
    print(calculator.invoke({"expression": "123 + 456"}))

    print("\n工具2 - 天气:")
    print(get_weather.invoke({"city": "北京"}))

    print("\n工具3 - 时间:")
    print(get_current_time.invoke({}))
    print()


def demo_2_tool_with_llm():
    """演示2：让LLM决定是否使用工具"""
    print("=" * 60)
    print("演示2：让LLM决定是否使用工具")
    print("=" * 60)

    llm = get_llm(temperature=0)

    # 定义工具
    @tool
    def search_database(query: str) -> str:
        """搜索数据库中的编程语言信息"""
        database = {
            "Python": "Python发布于1991年，是一种高级编程语言，以简洁易读著称",
            "Java": "Java发布于1995年，是一种面向对象编程语言，跨平台",
            "JavaScript": "JavaScript发布于1995年，主要用于网页开发"
        }
        # 简单的模糊匹配
        for key, value in database.items():
            if query.lower() in key.lower() or key.lower() in query.lower():
                return f"{key}: {value}"
        return f"未找到关于'{query}'的信息"

    # 创建提示词，引导LLM使用工具
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个编程助手。当用户询问编程语言时，你需要告诉他们使用这个工具：

available_tool: search_database - 搜索编程语言信息

如果工具返回了结果，请基于工具结果回答。
如果工具未找到信息，请基于你的知识回答。"""),
        ("human", "{input}")
    ])

    chain = prompt | llm | StrOutputParser()

    # 测试
    questions = [
        "Python是什么时候发布的？",
        "告诉我关于Go语言的信息"
    ]

    for q in questions:
        print(f"\n问题: {q}")
        # 注意：这里我们手动决定是否使用工具
        # 在生产环境中，应该使用完整的Agent系统
        if any(lang in q for lang in ["Python", "Java", "JavaScript"]):
            # 使用工具
            tool_result = search_database.invoke({"query": q})
            print(f"工具结果: {tool_result}")
        else:
            # 直接使用LLM
            result = chain.invoke({"input": q})
            print(f"LLM回答: {result[:100]}...")
    print()


def demo_3_multi_tool_scenario():
    """演示3：多工具协作场景"""
    print("=" * 60)
    print("演示3：多工具协作场景")
    print("=" * 60)

    # 定义多个工具
    @tool
    def get_length(text: str) -> str:
        """计算文本长度"""
        return f"文本长度: {len(text)} 个字符"

    @tool
    def to_uppercase(text: str) -> str:
        """将文本转为大写"""
        return text.upper()

    @tool
    def to_lowercase(text: str) -> str:
        """将文本转为小写"""
        return text.lower()

    @tool
    def reverse_text(text: str) -> str:
        """反转文本"""
        return text[::-1]

    # 模拟处理流程
    text = "Hello LangChain"

    print(f"原始文本: {text}\n")

    # 依次使用多个工具
    print("使用多个工具处理文本:")

    result1 = get_length.invoke({"text": text})
    print(f"1. {result1}")

    result2 = to_uppercase.invoke({"text": text})
    print(f"2. 转大写: {result2}")

    result3 = to_lowercase.invoke({"text": text})
    print(f"3. 转小写: {result3}")

    result4 = reverse_text.invoke({"text": text})
    print(f"4. 反转: {result4}")
    print()


def demo_4_structured_tool():
    """演示4：结构化工具（带多个参数）"""
    print("=" * 60)
    print("演示4：结构化工具")
    print("=" * 60)

    from pydantic import BaseModel, Field

    # 定义输入schema
    class WeatherInput(BaseModel):
        """天气查询输入"""
        city: str = Field(description="城市名称")
        unit: str = Field(description="温度单位：celsius 或 fahrenheit", default="celsius")

    @tool
    def get_weather_detailed(city: str, unit: str = "celsius") -> str:
        """获取指定城市的详细天气信息"""
        temps = {
            "北京": 25,
            "上海": 28,
            "深圳": 30
        }

        temp = temps.get(city, 20)

        if unit == "fahrenheit":
            temp_f = temp * 9/5 + 32
            return f"{city}的天气: {temp_f}°F"
        else:
            return f"{city}的天气: {temp}°C"

    # 测试不同参数组合
    print("测试1: 北京（摄氏度）")
    print(get_weather_detailed.invoke({"city": "北京", "unit": "celsius"}))

    print("\n测试2: 上海（华氏度）")
    print(get_weather_detailed.invoke({"city": "上海", "unit": "fahrenheit"}))

    print("\n测试3: 深圳（使用默认单位）")
    print(get_weather_detailed.invoke({"city": "深圳"}))
    print()


def demo_5_tool_error_handling():
    """演示5：工具错误处理"""
    print("=" * 60)
    print("演示5：工具错误处理")
    print("=" * 60)

    @tool
    def safe_divide(a: float, b: float) -> str:
        """安全除法，处理各种错误情况"""
        try:
            if b == 0:
                return "错误: 除数不能为零"
            result = a / b
            return f"结果: {result:.2f}"
        except TypeError:
            return "错误: 参数必须是数字"
        except Exception as e:
            return f"错误: {str(e)}"

    @tool
    def validate_email(email: str) -> str:
        """验证邮箱格式"""
        import re
        pattern = r'^[\w\.-]+@[\w\.-]+\.\w+$'
        if re.match(pattern, email):
            return f"✓ 邮箱格式正确: {email}"
        else:
            return f"✗ 邮箱格式错误: {email}"

    # 测试各种情况
    print("测试安全除法:")
    print(f"10 / 2 = {safe_divide.invoke({'a': 10, 'b': 2})}")
    print(f"10 / 0 = {safe_divide.invoke({'a': 10, 'b': 0})}")
    # 注意：pydantic会在调用前验证类型，所以字符串会被拒绝
    # print(f"'abc' / 2 = {safe_divide.invoke({'a': 'abc', 'b': 2})}")

    print("\n测试邮箱验证:")
    print(validate_email.invoke({"email": "user@example.com"}))
    print(validate_email.invoke({"email": "invalid-email"}))
    print()


def demo_6_tool_chaining():
    """演示6：工具链式调用"""
    print("=" * 60)
    print("演示6：工具链式调用")
    print("=" * 60)

    @tool
    def fetch_data(source: str) -> str:
        """从数据源获取数据"""
        mock_data = {
            "api1": "用户数据: Alice, Bob, Charlie",
            "api2": "产品数据: iPhone, MacBook, iPad"
        }
        return mock_data.get(source, f"未找到数据源: {source}")

    @tool
    def filter_data(data: str, keyword: str) -> str:
        """过滤数据"""
        lines = data.split(": ")
        if len(lines) > 1:
            items = lines[1].split(", ")
            filtered = [item for item in items if keyword.lower() in item.lower()]
            if filtered:
                return f"过滤结果: {', '.join(filtered)}"
        return "未找到匹配项"

    @tool
    def transform_data(data: str) -> str:
        """转换数据格式"""
        # 简单示例：转换为大写
        if ":" in data:
            parts = data.split(": ")
            if len(parts) == 2:
                return f"{parts[0].upper()}: {parts[1].upper()}"
        return data.upper()

    # 链式调用
    print("工具链式调用示例:")
    print(f"步骤1 - 获取数据: {fetch_data.invoke({'source': 'api1'})}")

    data1 = fetch_data.invoke({'source': 'api1'})
    data2 = transform_data.invoke({'data': data1})
    print(f"步骤2 - 转换数据: {data2}")

    data3 = filter_data.invoke({'data': data1, 'keyword': 'alice'})
    print(f"步骤3 - 过滤数据: {data3}")
    print()


if __name__ == "__main__":
    print("LangChain工具和Agent教程\n")
    print("注意：完整的Agent功能需要模型支持function calling")
    print("本教程演示工具的定义和使用\n")

    demo_1_basic_tools()
    demo_2_tool_with_llm()
    demo_3_multi_tool_scenario()
    demo_4_structured_tool()
    demo_5_tool_error_handling()
    demo_6_tool_chaining()

    print("\n" + "=" * 60)
    print("所有工具演示完成！")
    print("=" * 60)
    print("\n提示：")
    print("- 工具是Agent的基础组件")
    print("- 生产环境应使用支持function calling的模型")
    print("- 完整Agent系统可以自动决策何时使用哪个工具")
