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
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0) + weight / (k + rank)
                chunk_data.setdefault(chunk_id, doc)

        unsorted_result = [(chunk_data[cid], score) for cid, score in chunk_scores.items()]
        sorted_result = sorted(unsorted_result, key=lambda x: x[1], reverse=True)
        return sorted_result[:max_result] if max_result else sorted_result