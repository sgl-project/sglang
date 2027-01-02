# SPDX-License-Identifier: Apache-2.0

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sglang.srt.entrypoints.openai import tool_server as tool_server_module
from sglang.srt.entrypoints.openai.tool_server import MCPToolServer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _fake_mcp_server_response(
    *,
    server_name: str,
    instructions: str,
    tool_name: str,
    tool_description: str,
):
    init_resp = SimpleNamespace(
        serverInfo=SimpleNamespace(name=server_name),
        instructions=instructions,
    )
    list_resp = SimpleNamespace(
        tools=[
            SimpleNamespace(
                name=tool_name,
                description=tool_description,
                annotations=None,
                inputSchema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ]
    )
    return init_resp, list_resp


class TestMCPToolServer(CustomTestCase):
    def test_init_initializes_empty_state(self):
        server = MCPToolServer()
        self.assertEqual(server.urls, {})
        self.assertEqual(server.harmony_tool_descriptions, {})
        self.assertFalse(server.has_tool("browser"))
        self.assertIsNone(server.get_tool_description("browser"))

    def test_duplicate_server_keeps_first_description_and_url(self):
        first = _fake_mcp_server_response(
            server_name="browser",
            instructions="First browser server",
            tool_name="search_v1",
            tool_description="Primary search tool",
        )
        second = _fake_mcp_server_response(
            server_name="browser",
            instructions="Second browser server",
            tool_name="search_v2",
            tool_description="Duplicate search tool",
        )

        server = MCPToolServer()
        with (
            patch.object(
                tool_server_module,
                "list_server_and_tools",
                new=AsyncMock(side_effect=[first, second]),
            ),
            self.assertLogs(tool_server_module.logger, level="WARNING") as logs,
        ):
            asyncio.run(server.add_tool_server("host1:8000,host2:8001"))

        self.assertEqual(server.urls, {"browser": "http://host1:8000/sse"})
        desc = server.get_tool_description("browser")
        self.assertIsNotNone(desc)
        self.assertEqual(desc.description, "First browser server")
        self.assertEqual([t.name for t in desc.tools], ["search_v1"])
        self.assertTrue(
            any("Ignoring duplicate tool server" in msg for msg in logs.output)
        )

    def test_distinct_servers_register_independently(self):
        browser = _fake_mcp_server_response(
            server_name="browser",
            instructions="Browser server",
            tool_name="open_url",
            tool_description="Open a URL",
        )
        python_srv = _fake_mcp_server_response(
            server_name="python",
            instructions="Python server",
            tool_name="exec_code",
            tool_description="Run Python code",
        )

        server = MCPToolServer()
        with patch.object(
            tool_server_module,
            "list_server_and_tools",
            new=AsyncMock(side_effect=[browser, python_srv]),
        ):
            asyncio.run(server.add_tool_server("host1:8000,host2:8001"))

        self.assertEqual(
            server.urls,
            {
                "browser": "http://host1:8000/sse",
                "python": "http://host2:8001/sse",
            },
        )
        self.assertTrue(server.has_tool("browser"))
        self.assertTrue(server.has_tool("python"))
        self.assertEqual(
            [t.name for t in server.get_tool_description("browser").tools],
            ["open_url"],
        )
        self.assertEqual(
            [t.name for t in server.get_tool_description("python").tools],
            ["exec_code"],
        )


if __name__ == "__main__":
    unittest.main()
