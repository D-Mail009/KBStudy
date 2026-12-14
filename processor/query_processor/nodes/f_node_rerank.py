from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from utils.reranker_http_utils import rerank_documents


class NodeRerank(NodeBase):

    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("结果重排序 is running ...")
        merged_multi_docs = self._step_1_merge_multi_source_docs(state)
        reranked_docs = self._step_2_rerank_merged_docs(state,merged_multi_docs)
        cutoff_docs = self._step_3_cliff_cutoff(reranked_docs)
        state["reranked_docs"] = cutoff_docs
        return state

    def _step_1_merge_multi_source_docs(self, state):
        print("重排序节点,_step_1_merge_multi_source_docs...")
        rrf_chunks = state["rrf_chunks"]
        web_search_docs = state["web_search_docs"]
        final_docs = []

        for docs in rrf_chunks:
            format_rrf_doc = {
                'content': docs.get('content'),
                'title': docs.get('item_name'),
                'chunk_id': docs.get('chunk_id'),
                'url':None,
                'source':'local'
            }
            final_docs.append(format_rrf_doc)
        for docs in web_search_docs:
            format_web_doc = {
                'content': docs.get('snippet'),
                'title': docs.get('title'),
                'chunk_id': None,
                'url':docs.get('url'),
                'source':'web'
            }
            final_docs.append(format_web_doc)
        return final_docs

    def _step_2_rerank_merged_docs(self, state, merged_multi_docs):
        print("重排序节点,_step_2_rerank_merged_docs，调用重排序模型对搜索结果进行重排序...")
        rewritten_query = state.get("rewritten_query")
        content = [doc.get('content') for doc in merged_multi_docs]

        rerank_scores = rerank_documents(rewritten_query, content)

        scored_docs = [{**doc,'score':score} for doc,score in zip(merged_multi_docs,rerank_scores)]
        sorted_result = sorted(
            scored_docs,
            key = lambda x:x['score'],
            reverse = True
        )
        return sorted_result
    def _step_3_cliff_cutoff(self, reranked_docs):
        print("重排序节点,_step_3_cliff_cutoff，断崖测试，丢弃低分段文档...")
        upper_bound = min(10,len(reranked_docs))
        lower_bound = min(3,len(reranked_docs))

        cutoff_pos = lower_bound
        for index in range(lower_bound-1,upper_bound-1):
            current_score = reranked_docs[index]['score']
            next_score = reranked_docs[index+1]['score']

            abs_gap = current_score - next_score
            rel_gap = abs_gap/(current_score + 1e-6)

            if abs_gap >= 0.5 or rel_gap >= 0.25:
                cutoff_pos = index+1
                break
        return reranked_docs[:cutoff_pos]

if __name__ == "__main__":
    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {
                "chunk_id": "local_1",
                "item_name": "主板维修手册",
                "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"
            },
            {
                "chunk_id": "local_2",
                "item_name": "闲聊",
                "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"
            },
        ],
        "web_search_docs": [
            {
                "url": "https://example.com/repair",
                "title": "短路查修指南",
                "snippet": "主板通电前先打各主供电电感对地阻值，阻值偏低就是短路。"
            },
            {
                "url": "https://example.com/news",
                "title": "科技新闻",
                "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"
            },
        ],
    }

    response = NodeRerank().process(mock_state)
    print(response)
