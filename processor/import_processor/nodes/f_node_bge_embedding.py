import json
from pathlib import Path

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.embedding_utils import generate_embeddings


class NodeBGEEmbedding(BaseNode):
    """
    混合向量化节点：使用 BGE-M3 模型将文本转换为向量
    """

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        print("node_bge_embedding is running...")
        chunks = self._step_1_validate_path(state)
        #生成向量
        output_data = self._step_2_generate_embedding(chunks)
        path = Path(state.get('md_path')).parent / f'{state.get("file_title")}_new_new_new_chunks_json'
        with open(path, 'w',encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        #状态更新
        state['chunks'] = output_data
        return state

    def _step_1_validate_path(self, state):
        print("向量化节点,_step_1_validate_paths ...")
        chunks = state.get('chunks')
        if not chunks:
            raise StateFieldError('chunks field is empty')
        if not isinstance(chunks, list):
            raise StateFieldError('chunks field is not a list')
        return chunks
    def _step_2_generate_embedding(self, chunks):
        print("向量化节点,_step_2_generate_embeddings ...")
        #批处理
        barh_size = 5
        output_data = []
        for i in range(0,len(chunks),barh_size):
            five_texts = chunks[i:i+barh_size]
            five_ready_texts = []
            for doc in five_texts:
                item_name = doc['item_name']
                content = doc['content']
                five_ready_texts.append(f'{item_name}\n {content}')
            embeddings = generate_embeddings(five_ready_texts)
            for i,doc in enumerate(five_texts):
                item = doc.copy()
                dense = embeddings['dense'][i]
                sparse = embeddings['sparse'][i]
                item['dense_vector'] = dense
                item['sparse_vector'] = sparse
                output_data.append(item)
        return output_data

