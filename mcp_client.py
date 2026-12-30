import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client

SERVER_SCRIPT = str(Path(__file__).resolve().parent / "mcp_server.py")


class MCPClientAdapter:
    """ "极简的 MCP 客户端： 动态发现MCP Server 工具并转换为openai tools模块"""

    def __init__(self, server_script: str = SERVER_SCRIPT) -> None:
        self.server_params = StdioServerParameters(
            command=sys.executable, args=[server_script]
        )
        self._schemas: list[dict[str, Any]] | None = None
        self._tools_names: set[str] = set()

    async def _list_tools_async(self) -> list[dict[str, Any]]:
        async with (
            stdio_client(self.server_params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            resp = await session.list_tools()

            schemas: list[dict[str, Any]] = []
            for tool in resp.tools:
                self._tools_names.add(tool.name)
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": tool.input_schema,
                        },
                    }
                )
        return schemas

    async def _call_tool_async(self, name: str, arguments: dict[str, Any]) -> str:
        async with (
            stdio_client(self.server_params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool(name, arguments=arguments)

            texts = [getattr(block, "text", str(block)) for block in result.content]
            return "\n".join(texts)

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """懒加载并缓存MPC工具Schema"""
        if self._schemas is None:
            self._schemas = asyncio.run(self._list_tools_async())
        return self._schemas

    def has_tool(self, name: str) -> bool:
        if self._schemas is None:
            return False
        return name in self._tools_names

    def execute(self, name: str, arguments: str | dict[str, Any]) -> str:
        kwargs = (
            json.loads(arguments)
            if isinstance(arguments, str) and arguments.strip()
            else (arguments if isinstance(arguments, dict) else {})
        )
        return asyncio.run(self._call_tool_async(name, kwargs))

if __name__ == "__main__":
    client = MCPClientAdapter()
    print("===动态发现mcp工具schemas===")
    print(json.dumps(client.schemas, ensure_ascii=False, indent=2))
    print("\n===测试调用mcp工具===")
    print(client.execute("list_project_files", "{}"))

