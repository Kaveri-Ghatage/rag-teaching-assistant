import asyncio
import json

from mcp.shared.memory import create_connected_server_and_client_session

import mcp_server


def use_client(action):
    async def run():
        async with create_connected_server_and_client_session(mcp_server.server._mcp_server) as client:
            return await action(client)

    return asyncio.run(run())


def test_client_can_find_the_tool():
    listed = use_client(lambda client: client.list_tools())
    assert [tool.name for tool in listed.tools] == ["search_lectures"]


def test_client_can_call_the_tool(monkeypatch):
    fake = {"in_course": True, "chunks": [{"title": "CSS Selectors", "number": "1"}]}
    monkeypatch.setattr(mcp_server, "run_search", lambda query: fake)

    reply = use_client(lambda client: client.call_tool("search_lectures", {"query": "selector"}))

    assert not reply.isError
    assert json.loads(reply.content[0].text) == fake
