import json
import re
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.import_config import get_config
from processor.import_processor.state import ImportGraphState


class NodeDocumentSplit(BaseNode):
    """
    文档切分节点：智能文档切片
    """

    name = "node_document_split"

    def process(self, state: ImportGraphState):
        print("node_document_split is running...")
        #内容校验
        md_content,file_title,md_path = self._step_1_get_inputs(state)
        #标题初切
        sections,title_count,lines_count = self._step_2_split_by_title(md_content,file_title)
        #无标题兜底
        sections = self._step_3_handle_no_title(md_content,sections,title_count,file_title)
        #长切短合
        chunks = self._step_4_refine_chunks(sections)
        #打印记录
        self._step_5_print_state(lines_count,chunks)
        #保存chunks文档块
        self._step_6_backup(state,chunks)
        state["chunks"] = chunks
        return state

    def _step_1_get_inputs(self, state):
        print("数据校验 is running...")
        file_title = state.get("file_title")
        md_content = state.get("md_content")
        md_path = state.get("md_path")
        md_path_obj = Path(md_path)
        if not file_title:
            raise StateFieldError(field_name='file_title',message='文件标题为空',expected_type=str)
        if not md_content:
            raise StateFieldError(field_name='md_content',message='文件内容不能为空',expected_type=str)
        if not md_path:
            raise StateFieldError(field_name='md_path',message='文件路径不能为空',expected_type=str)
        if not md_path_obj.exists():
            raise StateFieldError(field_name='md_path_obj',message='文件不存在',expected_type=str)
        return md_content,file_title,md_path

    def _step_2_split_by_title(self, md_content, file_title):
        print('标题初切 is running...')
        current_lines = []
        sections = []
        lines = md_content.split('\n')
        current_title = ''
        title_count=0
        in_code_block = False

        title_pattern = r'\s*#{1,6}\s+.+'

        def _flush_section():
            if not current_lines:
                return
            sections.append(
                {
                    'title': current_title,
                    'content': '\n'.join(current_lines),
                    'parent_title': '',
                    'file_title': file_title
                }
            )

        for line in lines:
            strip_line = line.strip()

            if strip_line.startswith('```') or strip_line.startswith('~~~'):
                in_code_block = not in_code_block

            if (not in_code_block) and (re.match(title_pattern, line)):
                _flush_section()
                title_count+=1
                current_title = strip_line
                current_lines = [current_title]
            else:
                current_lines.append(line)

        _flush_section()
        return sections,title_count,len(lines)

    def _step_3_handle_no_title(self, md_content, sections, title_count, file_title):
        print("节点4，_step_3_handle_no_title is running...")
        if title_count == 0:
            return [
                {
                    'title': file_title,
                    'content': md_content,
                    'parent_title': '',
                    'file_title': file_title
                }
            ]
        return sections

    def _step_4_refine_chunks(self, sections):
        print("节点4，_step_4_refine_chunks is running...")
        refined_split=[]
        for section in sections:
            refined_split.extend(self.split_long_section(section))

        final_chunks = self.merge_short_sections(refined_split)

        for chunk in final_chunks:
            if not chunk.get('parent_title'):
                chunk['parent_title'] = chunk.get('title') or ''
        return final_chunks

    def _step_5_print_state(self,lines_count,sections):
        print("节点4，_step_5_print_stats ， 节点日志， is running...")
        chunk_num = len(sections)
        # 输出核心统计信息：原始行数/最终Chunk数/首个Chunk预览
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{chunk_num}")



    def split_long_section(self, section):
        print('长切')
        content = section['content']
        max_len = get_config().max_content_length
        current_len = len(content)

        if current_len <= max_len:
            return [section]

        title = section['title']
        prefix = f'{title}\n\n' if title else ''

        body = content
        if title and body.strip().lstrip().startswith(title):
            body = body[body.find(title)+len(prefix):].lstrip()

        spliter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
            chunk_size=max_len,
            chunk_overlap=10
        )

        sub_sections = []
        for index , chunk in enumerate(spliter.split_text(body), start=1):
            text = chunk.strip()
            if not text:
                continue

            full_text = (prefix + text).strip()
            sub_sections.append({
                'title': f'{title}-{index}'if title else f'chunk-{index}',
                'content': full_text,
                'parent_title': title,
                'file_title':section['file_title'],
                'part': index
            })

        return sub_sections

    def merge_short_sections(self,chunks):
        print('短合')
        merged_chunks = []
        current_chunk = None

        for chunk in chunks:
            if current_chunk is None:
                current_chunk = chunk
                continue

            is_current_shoru =  len(current_chunk['content']) < self.config.min_content_length
            is_same_parent = current_chunk.get('parent_title') == chunk.get('parent_title')
            if is_current_shoru and is_same_parent:
                parent_title = chunk.get('parent_title')
                next_content = chunk.get('content')
                if parent_title and next_content.startswith(parent_title):
                    next_content = next_content[len(parent_title):].lstrip()
                current_chunk['content'] = current_chunk['content']+'\n\n'+next_content
                if 'part' in chunk:
                    current_chunk['part'] = chunk['part']
            else:
                merged_chunks.append(current_chunk)
                current_chunk = chunk

        if current_chunk :
            merged_chunks.append(current_chunk)
        return merged_chunks

    def _step_6_backup(self, state, chunks):
        print("节点4，_step_6_backup ， 文本块chunks输出， is running...")
        path = Path(state.get('md_path')).parent / f'{state.get("file_title")}_new_chunks.json'
        with open(path,'w',encoding='utf-8') as f:
            json.dump(chunks
                      ,f
                      ,ensure_ascii=False
                      ,indent=2
                      )
if __name__ =='__main__':
    node = NodeDocumentSplit()
    md_path = r"E:\AI1015\掌柜智库课件1015\Student\output\hak180产品安全手册\hak180产品安全手册_new.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()
    init_state = {
        "md_content": md_content,
        "file_title": "hak180产品安全手册",
        "md_path": r"E:\AI1015\掌柜智库课件1015\Student\output\hak180产品安全手册\hak180产品安全手册_new.md"
    }
    response = node(init_state)
    # print(response)