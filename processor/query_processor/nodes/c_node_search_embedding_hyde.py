from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search


class NodeSearchEmbeddingHyde(NodeBase):
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("假设性问题向量检索 is running ...")
        item_names = state.get("item_names")
        query = state.get('rewritten_query')


        #llm生成假设性文档
        hyde_doc = self._step_1_create_embedding_hyde_doc(query)
        #向量搜索
        response = self._step_2_search_embedding_hyde(
            rewritten_query=query,
            hyde_doc=hyde_doc,
            item_names=item_names,
        )
        # return state
        return {"hyde_embedding_chunks": [response[0] if response else []],'hyde_doc':hyde_doc}

    def _step_1_create_embedding_hyde_doc(self, query):
        print("假设性文档节点,_step_1_create_embedding_hyde_doc...")
        ai_client = get_llm_client()

        hyde_prompt = HYDE_PROMPT.format(rewritten_query=query)
        hyde_doc = ai_client.invoke(hyde_prompt).content
        return hyde_doc


    def _step_2_search_embedding_hyde(self, rewritten_query, hyde_doc, item_names):
        embeddings_context = rewritten_query+''+hyde_doc
        embeddings = generate_embeddings([embeddings_context])
        dense_vector = embeddings.get('dense')[0]
        sparse_vector = embeddings.get('sparse')[0]
        milvus_client = get_milvus_client()
        collection_name = milvus_config.chunks_collection

        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            expr = f'item_name in {item_names}'
        )

        response = hybrid_search(
            client=milvus_client,
            collection_name=collection_name,
            reqs=reqs,
            ranker_weights=(0.8,0.2),
            output_fields=['chunk_id','content','item_name']
        )
        return response

if __name__ == "__main__":
    init_state = {
        "item_names": ["华为擎云G740笔记本电脑", "百度一下"],
        "rewritten_query": "你好，帮我查询一下G740电脑的安装流程?"
    }
    response = NodeSearchEmbeddingHyde().process(init_state)
    print(response)
