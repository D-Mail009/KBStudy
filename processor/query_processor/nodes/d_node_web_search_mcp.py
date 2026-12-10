import asyncio
import json

from agents.mcp import MCPServerStreamableHttp

from config.bailian_mcp_config import mcp_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from tool.logger import logger


class NodeWebSearchMcp(NodeBase):
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("联网搜索 is running ...")
        query = state.get('rewritten_query')
        item_names = state.get('item_names')
        docs = []
        if query:
            result = asyncio.run(self._mcp_call(query))
            if result:
                pages = json.loads(result.content[0].text).get('pages') or []
                print(pages)
                for page in pages:
                    snippet = (page.get('snippet') or '').strip()
                    url = (page.get('url') or '').strip()
                    title = (page.get('title') or '').strip()
                    if not snippet:
                        continue
                    docs.append({'title': title, 'url': url,'snippet': snippet })

        if docs:
            return {"web_search_docs": docs}
        return {}

    async def _mcp_call(self, query):
        search_mcp = MCPServerStreamableHttp(
            name='search_mcp',
            params={
                'url': mcp_config.mcp_base_url,
                'headers': {'Authorization': f'Bearer{mcp_config.api_key}'}
            },
            client_session_timeout_seconds=10,
            cache_tools_list=True,
            max_retry_attempts=3
        )
        try:
            await search_mcp.connect()
            result = await search_mcp.call_tool(
                tool_name='bailian_web_search',
                arguments={'query': query, 'count': 5}
            )
            return result
        finally:
            await search_mcp.cleanup()
if __name__ == "__main__":

    init_state = {
        "rewritten_query": "关于brother HAK180烫金机，如何调节转印温度？"
    }

    # 执行节点的业务调用
    node_web_search_mcp = NodeWebSearchMcp()
    result = node_web_search_mcp(init_state)