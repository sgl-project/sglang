"""Fresh OpenAI function tools for detector and grammar tests."""

from sglang.srt.entrypoints.openai.protocol import Function, Tool


def function_tool(**fields) -> Tool:
    return Tool(type="function", function=Function(**fields))


def weather_and_search_tools():
    return [
        function_tool(
            name="get_weather",
            description="Get weather information",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                    },
                },
                "required": ["city"],
            },
        ),
        function_tool(
            name="search",
            description="Search the web",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query",
                    },
                },
                "required": ["query"],
            },
        ),
    ]
