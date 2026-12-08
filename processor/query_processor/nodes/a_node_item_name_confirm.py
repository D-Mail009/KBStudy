import json
from typing import Dict

from langchain_core.messages import SystemMessage, HumanMessage

from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import ITEM_NAME_EXTRACT_TEMPLATE, \
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from utils.mongo_history_utils import get_recent_messages, save_chat_message


class NodeItemNameConfirm(NodeBase):
    """
    节点功能：确认用户问题中的核心商品名称。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """
        print("意图识别节点 is running ...")

        # 1 参数校验
        session_id,original_query = self._step_1_validate_inputs(state)

        # 2 查询历史聊天
        history = get_recent_messages(session_id)
        state["history"] = history

        # 3 保存用户信息
        message_id = save_chat_message(session_id,'user',original_query)

        # 4 调用llm识别
        extract_res = self._step_4_extract_info(original_query,history)
        item_names = extract_res["item_names"]
        rewritten_query = extract_res["rewritten_query"] # ai提取商品名的同时生成重写问题
        align_result = {}
        if len(item_names)>0:
            # 5 item_name向量化查询，返回的结果每个意图对应的names名称
            query_results = self._step_5_vectorize_and_query(item_names)
            # 6 结果对齐
            align_result = self._step_6_align_item_names(query_results)
        else:
            print("意图识别节点，用户的问题中没有涉及任何商品名称...")
        # 7 状态更新
        state = self._step_7_chek_confirmation(state,align_result,history)
        # 8 保存和更新记忆
        self._step_8_write_history(state,session_id,rewritten_query,message_id)
        return state

    # 步骤1-参数校验
    def _step_1_validate_inputs(self, state):
        print("意图识别,_step_1_validate_inputs ...")
        session_id = state["session_id"]
        original_query = state["original_query"]
        if not session_id:
            raise ValueError("session_id is None")
        if not original_query:
            raise ValueError("original_query is None")
        return session_id,original_query
    # 步骤4-商品提取+问题重写
    def _step_4_extract_info(self, original_query, history):
        print("意图识别,_step_4_extract_info ...")
        ai_client = get_llm_client(json_mode=True)

        history_text = ''
        for msg in history:
            role = msg["role"]
            content = msg["text"]
            history_text = f'{role}:{content}\n'

        user_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(history_text=history_text,query=original_query)
        messages = [
            SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        response = ai_client.invoke(messages)
        response_content = response.content
        print(response_content)
        result = json.loads(response_content)
        if 'item_names' not in result:
            result['item_names'] = []
        if 'rewritten_query' not in result:
            result['rewritten_query'] = original_query



    # 步骤5-向量化搜索商品名称
    def _step_5_vectorize_and_query(self, item_names):
        print("意图识别,_step_5_vectorize_and_query ...")


    # 步骤6-搜索结果整理
    def _step_6_align_item_names(self, query_results):
        print("意图识别,_step_6_align_item_names ...")


    # 步骤7-更新state
    def _step_7_chek_confirmation(self, state, align_result, history):
        print("意图识别,_step_7_chek_confirmation ...")

    # 步骤8-保存记忆
    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        print("意图识别,_step_8_write_history ...")



