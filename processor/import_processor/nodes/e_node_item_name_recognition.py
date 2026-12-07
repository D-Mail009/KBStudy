import json
from pathlib import Path
from typing import List

from functorch import dim
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pymilvus import DataType

from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.prompt.item_name_recognition import ITEM_NAME_SYSTEM_PROMPT, \
    ITEM_NAME_USER_PROMPT_TEMPLATE
from processor.import_processor.state import ImportGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, escape_milvus_string


class NodeItemNameRecognition(BaseNode):
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        print("node_item_name_recognition is running...")
        #参数校验
        file_title,chunks = self._step_1_get_inputs(state)
        #构建上下文
        context = self._step_2_build_context(file_title,chunks)
        #视觉识别
        item_name = self._step_3_call_llm(file_title,context)
        #回填数据
        self._step_4_update_chunks(state,chunks,item_name)
        #向量化
        dense_vector,sparse_vector = self._step_5_generate_vectors(item_name)
        #存入milvus
        self._step_6_save_to_milvus(state,file_title,item_name,dense_vector,sparse_vector)
        return state

    def _step_1_get_inputs(self, state):
        print("node_item_name_recognition,_step_1_get_inputs is running...")
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="file_title不能为空", expected_type=str)

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)
        return file_title, chunks

    def _step_2_build_context(self, file_title, chunks):
        print("node_item_name_recognition,_step_2_build_context is running...")
        k = self.config.item_name_chunk_k
        chunk_size = self.config.item_name_chunk_size

        parts = []
        total_chars = 0
        for index,chunk in enumerate(chunks[:k],start=1):
            chunk_title = chunk.get('title')
            chunk_content = chunk.get('content')
            piece = f'[切片{index}]\n标题:{chunk_title}\n内容:{chunk_content}'
            parts.append(piece)
            total_chars += len(piece)
            if total_chars >chunk_size:
                break
        context = '\n\n'.join(parts).strip()
        final_context = context[:chunk_size]
        return final_context
    def _step_3_call_llm(self, file_title, context):
        print("node_item_name_recognition,_step_3_call_llm is running...")
        if not context:
            return file_title
        ai = get_llm_client()
        prompt = f"""
        请从以下信息中识别出商品名称与型号：
        文件名：{file_title}

        正文切片（用于辅助识别）：
        {context}

        要求：
        1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
        2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
        3. 如果无法识别商品名称,请返回空字符串。
        """
        messages = [
            SystemMessage(ITEM_NAME_SYSTEM_PROMPT),
            HumanMessage(content=prompt)
        ]
        res = ai.invoke(messages)
        item_name = getattr(res,'content','').strip()
        item_name = item_name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")

        if not item_name:
            item_name = file_title
        return item_name

    def _step_4_update_chunks(self, state, chunks, item_name):
        print("node_item_name_recognition,_step_4_update_chunks is running...")
        state['item_name'] = item_name
        for chunk in chunks:
            chunk['item_name'] = item_name

        path = Path(state.get('md_path')).parent / f'{state.get("file_title")}_new_new_chunks.json'
        with open(path,'w',encoding='utf-8') as f:
            json.dump(
                chunks,
                f,
                ensure_ascii=False,
                indent=2,
            )
        return state
    def _step_5_generate_vectors(self, item_name):
        print("node_item_name_recognition,_step_5_generate_vectors is running...")
        embedings = generate_embeddings([item_name])
        item_name_dense_vector = embedings['dense'][0]
        item_name_sparse_vector = embedings['sparse'][0]
        return item_name_dense_vector, item_name_sparse_vector


    def _step_6_save_to_milvus(self, state, file_title, item_name, dense_vector, sparse_vector):
        print("node_item_name_recognition,_step_6_save_to_milvus is running...")
        milvue_url = milvus_config.milvus_url
        collection_name = milvus_config.item_name_collection

        if not milvue_url or not collection_name:
            raise Exception('milvus_url or collection_name not found')
        milvue_client = get_milvus_client()

        schema = milvue_client.create_schema(auto_id=True,enable_dynamic_field=True)
        schema.add_field(field_name = 'pk',datatype = DataType.INT64,is_primary = True,auto_id = True)
        schema.add_field(field_name = 'file_title',datatype = DataType.VARCHAR,max_length = 100)
        schema.add_field(field_name = 'item_name',datatype = DataType.VARCHAR,max_length = 100)
        schema.add_field(field_name = 'dense_vector',datatype = DataType.FLOAT_VECTOR,dim = 1024)
        schema.add_field(field_name = 'sparse_vector',datatype = DataType.SPARSE_FLOAT_VECTOR)

        index = milvue_client.prepare_index_params()
        index.add_index(
            field_name = 'dense_vector',
            index_name = 'dense_vector_index',
            index_type = 'IVF_FLAT',
            metric_type = 'COSINE',
            params = {'nlist': 128}
        )
        index.add_index(
            field_name = 'sparse_vector',
            index_name = 'sparse_vector_index',
            index_type = 'SPARSE_INVERTED_INDEX',
            metric_type = 'IP',
            params = {
                'inverted_index_algo':'DAAT_MAXSCORE',#取最高分
                'normalize':True,#归一化
                'quantization':'none'#关闭精度压缩
            }
        )
        if not milvue_client.has_collection(collection_name):
            milvue_client.create_collection(collection_name=collection_name,schema=schema,index_params=index)

            #幂等性处理
            safe_item_name = escape_milvus_string(item_name)
            filter_expr = f'item_name == "{safe_item_name}"'
            milvue_client.delete(collection_name=collection_name,filter = filter_expr)
            #插入数据
            print('插入数据...')
            data = {'item_name': item_name,'file_title' : file_title,'dense_vector' : dense_vector,'sparse_vector' : sparse_vector}
            milvue_client.insert(collection_name=collection_name,data=[data])
            milvue_client.load_collection(collection_name=collection_name)

            state['item_name'] = item_name
            return state
if __name__ == "__main__":
    path = Path(
        r"E:\AI1015\掌柜智库课件1015\Student\output\hak180产品安全手册\hak180产品安全手册_new_chunks.json")
    with open(path, "r", encoding="utf-8") as f:
        chunks = f.read()
    init_state = {
        "file_title": "hak180产品安全手册",
        "chunks": json.loads(chunks),
        "md_path": r"E:\AI1015\掌柜智库课件1015\Student\output\hak180产品安全手册\hak180产品安全手册_new.md"
    }
    node = NodeItemNameRecognition()
    response = node(init_state)
    print(response)