import json
from typing import Dict
from unittest import result

from langchain_core.messages import SystemMessage, HumanMessage

from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import ITEM_NAME_EXTRACT_TEMPLATE, \
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from utils.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names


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
        state["rewritten_query"] = rewritten_query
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
            history_text += f'{role}:{content}\n'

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
        if result['item_names']:
            result['item_names'] = [
                name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")
                for name in result["item_names"]
            ]
        return result

    # 步骤5-向量化搜索商品名称
    def _step_5_vectorize_and_query(self, item_names):
        print("意图识别,_step_5_vectorize_and_query ...")
        results = []

        milvus_client = get_milvus_client()
        collection_name = milvus_config.item_name_collection

        embeddings = generate_embeddings(item_names)
        for i in range(len(item_names)):
            dense_vector = embeddings['dense'][i]
            sparse_vector = embeddings['sparse'][i]
            reqs = create_hybrid_search_requests(dense_vector=dense_vector, sparse_vector=sparse_vector)

            search_res = hybrid_search(
                client=milvus_client,
                collection_name=collection_name,
                reqs=reqs,
                norm_score=True,
                output_fields=['item_name'],
                ranker_weights = (0.8,0.2)
            )
            matches = []
            if search_res and len(search_res) > 0:
                for hit in search_res[0]:
                    matches.append(
                        {
                            'item_name':hit.entity.get('item_name'),
                            'score':hit.get('distance')
                        }
                    )
            results.append({
                'extracted_name':item_names[i],
                'matches':matches
            })
        return results

    # 步骤6-搜索结果整理
    def _step_6_align_item_names(self, query_results):
        print("意图识别,_step_6_align_item_names ...")
        #澄清项
        options = []
        #命中项
        confirmed_item_names = []
        for result in query_results:
            extracted_name = result.get('extracted_name','')
            matches = result.get('matches',[]) or []
            if not matches:
                continue

            high_result = [m for m in matches if m.get('score',0) >= 0.8]
            mid_result = [m for m in matches if 0.8>m.get('score',0) >=0.6]

            if len(high_result) == 1:
                confirmed_item_names.append(high_result[0].get('item_name'))
                continue
            if len(high_result) >1 :
                picked = None
                if extracted_name:
                    for hit in high_result:
                        if hit.get('item_name')  == extracted_name:
                            picked = hit
                            break
                if not picked:
                    picked = high_result[0]
                confirmed_item_names.append(picked.get('item_name'))
                continue

            if len(mid_result) >0 :
                for hit in mid_result:
                    options.append(hit.get('item_name'))

        return {
            'confirmed_item_names':list(set(confirmed_item_names)),
            'options':list(set(options))
        }




    # 步骤7-更新state
    def _step_7_chek_confirmation(self, state, align_result, history):
        print("意图识别,_step_7_chek_confirmation ...")
        confirmed_item_names = align_result.get('confirmed_item_names')
        options = align_result.get('options')
        if confirmed_item_names:
            ids_to_update = []
            for msg in history:
                if not msg.get('item_names'):
                    msgid = msg.get('_id')
                    if msgid:
                        ids_to_update.append(msgid)
            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed_item_names)
            state["item_names"] = confirmed_item_names
            state['answer'] = ''
            return state
        if options:
            state['item_names'] = []
            options_str = ','.join(options)
            state['answer'] = f'请问你咨询的是{options_str}这些产品的哪一个，请明确型号'
            return state
        if not confirmed_item_names and not options:
            state['answer'] = '抱歉，未找到相关产品，请提供准确型号以便我为您查询。'
            state['item_names'] = []
            return state

    # 步骤8-保存记忆
    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        print("意图识别,_step_8_write_history ...")
        if state.get('answer'):
            save_chat_message(
                session_id=session_id,
                role='assistant',
                text=state['answer'],
                rewritten_query='',
                item_names=state.get('item_names',[])
            )
        save_chat_message(
            session_id=session_id,
            role='user',
            text=state['original_query'],
            rewritten_query=rewritten_query,
            item_names=state.get('item_names',[]),
            message_id=message_id
        )

if __name__ == "__main__":
    node = NodeItemNameConfirm()
    init_state = {
        "session_id": 123,
        "original_query": "老铁，那啥，华为擎云S540这个东东，咋鼓捣上啊？"
    }
    response = node.process(init_state)
    print(response)
