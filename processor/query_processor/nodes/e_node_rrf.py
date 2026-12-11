from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState


class NodeRrf(NodeBase):

    name: str = "node_rrf"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("rrf算法融合 is running ...")

        embedding_chunks_list = [doc.get('entity') for doc in state.get('embedding_chunks')]
        hyde_chunks_list = [doc.get('entity') for doc in state.get('hyde_embedding_chunks')]

        rrf_inputs = [
            (embedding_chunks_list, 1.0),
            (hyde_chunks_list, 1.0)
        ]
        rrf_merge_results = self._rrf_merge(rrf_inputs)
        rrf_chunks = [doc for doc, _ in rrf_merge_results]
        state['rrf_chunks'] = rrf_chunks
        return state

    def _rrf_merge(self, rrf_inputs, k=60, max_result=5):
        chunk_scores = {}
        chunk_data = {}
        for rrf_input, weight in rrf_inputs:
            for rank, doc in enumerate(rrf_input):
                chunk_id = doc.get('chunk_id')
                if not chunk_id:
                    continue
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0) + weight / (k + rank)
                chunk_data.setdefault(chunk_id, doc)

        unsorted_result = [(chunk_data[cid], score) for cid, score in chunk_scores.items()]
        sorted_result = sorted(unsorted_result, key=lambda x: x[1], reverse=True)
        return sorted_result[:max_result] if max_result else sorted_result

if __name__ == '__main__':

    # 模拟两路检索结果
    mock_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#3"}},
        ]
    }

    node_rrf = NodeRrf()
    result = node_rrf(mock_state)
    print(result)
