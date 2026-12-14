import re
from idlelib import history

from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.answer_prompt import ANSWER_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.llm_utils import get_llm_client
from utils.mongo_history_utils import save_chat_message
from utils.sse_utils import push_to_session, SSEEvent
from utils.task_utils import add_done_task, set_task_result

MAX_CONTEXT_CHARS = 12000

class NodeAnswerOutput(NodeBase):

    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """

        print("答案生成 is running ...")
        #判断answer是否有值
        answer_exists = self._step_1_chunk_answer(state)

        #生成提示词
        if not answer_exists:
            prompt = self._step_2_construct_prompt(state)
        #交给llm生成答案
            state = self._step_3_generate_response(state,prompt)
        #将llm调用的本地图片地址换为image_url
        image_urls = self._extract_images_from_docs(state.get('reranked_docs') or [])
        #保存记忆
        if state.get('answer'):
            self._step_4_write_history(state,image_urls = image_urls)
        #结束任务
        add_done_task(state['session_id'],self.name,state.get('is_stream'))

        #answer和images存入sse
        if state.get('is_stream'):
            push_to_session(
                state['session_id'],
                SSEEvent.FINAL,
                {
                    'answer': state.get('answer'),
                    'status':'completed',
                    'image_urls': image_urls,
                }
                            )
        return state

    def _step_1_chunk_answer(self, state):
        print("输出节点,_step_1_check_answer...")
        answer = state.get('answer')
        is_stream = state.get('is_stream')
        if answer:
            if is_stream:
                push_to_session(
                    state['session_id'],
                    SSEEvent.FINAL,
                    {
                        'delta':answer
                    }
                )
            else:
                set_task_result(state['session_id'],'answer',answer)
            return True
        else:
            return False
    def _step_2_construct_prompt(self, state):
        print("输出节点,_step_2_construct_prompt...")
        question = state.get('rewritten_query')
        session_id = state.get('session_id')
        item_names = state.get('item_names')
        history = state.get('history')
        rerank_docs = state.get('reranked_docs')

        char_budget = MAX_CONTEXT_CHARS
        content_str,char_budget = self._format_rerank_docs(rerank_docs,char_budget)
        history_str,char_budget = self._format_chat_history(history,char_budget)
        item_names_str = ','.join(item_names) if item_names else '无指定商品'
        prompt = ANSWER_PROMPT.format(
            context = content_str,
            history = history_str,
            item_names = item_names_str,
            question = question,
        )
        return prompt
    def _step_3_generate_response(self, state, prompt):
        print("输出节点,_step_3_generate_response...")
        ai = get_llm_client()
        session_id = state.get('session_id')
        is_stream = state.get('is_stream')
        if is_stream:
            final_txt = ''
            for chunk in ai.stream(prompt):
                delta = getattr(chunk,'content','')
                if delta:
                    final_txt += delta
                    push_to_session(session_id,SSEEvent.FINAL,{'delta':delta})
            state['answer'] = final_txt
        else:
            response = ai.invoke(prompt)
            content = response.content
            state['answer'] = content
            set_task_result(session_id,'answer',content)

        return state

    def _extract_images_from_docs(self, docs):
        print("输出节点,_extract_images_from_docs...")
        images = []
        seen = set()
        if not docs:
            return []
        md_img_pattern = re.compile(r'!\[.*?\]\((.*?)\)')
        for i,doc in enumerate(docs):
            url = (doc.get('url') or '').strip()
            if url:
                if url.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.svg')):
                    if url not in seen:
                        seen.add(url)
                        images.append(url)
            text = (doc.get('content') or '').strip()
            if text:
                matches = md_img_pattern.findall(text)
                for img_url in matches:
                    img_url = img_url.strip()
                    if img_url and img_url not in seen:
                        seen.add(img_url)
                        images.append(img_url)
        return images

    def _step_4_write_history(self, state, image_urls):
        print("输出节点,_step_4_write_history...")
        session_id = state.get('session_id','default')
        answer = (state.get('answer') or '').strip()
        item_names = state.get('item_names') or []
        try:
            if answer:
                save_chat_message(
                    session_id = session_id,
                    role = 'assistant',
                    text = answer,
                    rewritten_query='',
                    item_names = item_names,
                    image_urls = image_urls,
                    message_id = None
                )
        except Exception as e:
            raise e
        return state
    def _format_rerank_docs(self, rerank_docs, char_budget):
        formatted_lines = []
        used_chars = 0
        for idx, doc in enumerate(rerank_docs, start=1):
            content = doc.get("content")
            meta_tags = [f"[{idx}]"]
            for field, template in [
                ("source", "[source={}]"),
                ("chunk_id", "[chunk_id={}]"),
                ("url", "[url={}]"),
                ("title", "[title={}]"),
            ]:
                field_value = str(doc.get(field)).strip()
                if field_value:
                    meta_tags.append(template.format(field_value))

            relevance_score = doc.get("score")
            if relevance_score is not None:
                meta_tags.append(f"[score={float(relevance_score):.4f}]")

            doc_entry = " ".join(meta_tags) + "\n" + content

            if used_chars + len(doc_entry) > char_budget:
                break

            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2

        return "\n\n".join(formatted_lines), char_budget - used_chars

    def _format_chat_history(self, history, char_budget):
        formatted_lines = []
        used_chars = 0

        role_label_map = {"user": "用户", "assistant": "助手"}

        for message in history:
            role = message.get("role", "")
            text = message.get("text", "")
            if not text or role not in role_label_map:
                continue

            formatted_line = f"{role_label_map[role]}: {text}"
            used_chars += len(formatted_line) + 1

            if used_chars > char_budget:
                return "\n".join(formatted_lines), char_budget - used_chars

            formatted_lines.append(formatted_line)

        return "\n".join(formatted_lines), char_budget - used_chars
