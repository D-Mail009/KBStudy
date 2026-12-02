import base64
import os
import re
from collections import deque
import time
from pathlib import Path

from config.lm_config import lm_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.llm_utils import get_llm_client


class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        print("node_md_img is running...")
        md_content,md_path_obj,images_dir = self._step_1_get_content(state)

        traget_images = self._step_2_scan_images(md_content,images_dir)

        summaries = self._step_3_generate_summarise(md_path_obj.stem,traget_images)
        print(summaries)
        return state
     #参数校验
    def _step_1_get_content(self, state: ImportGraphState):
        print("参数校验 is running...")
        md_path = state.get('md_path')
        if not md_path:
            raise StateFieldError(field_name="md_path is empty")
        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            raise StateFieldError(field_name="md_path_obj is empty")
        md_content = state.get('md_content')
        if not md_content:
            with open(md_path,'r',encoding='utf-8') as f:
                md_content = f.read()
        images_dir = md_path_obj.parent / 'images'
        return md_content,md_path_obj, images_dir
    # 图片扫描
    def _step_2_scan_images(self,md_content,images_dir)-> list[tuple[str, str,tuple[str, str]]]:
        print("图片理解节点-图片扫描...")
        target_images = []

        for image_file in os.listdir(images_dir):
            file_ext = os.path.splitext(image_file)[1]
            if file_ext not in self.config.image_extensions:
                print('图片格式不规范')
                continue

            image_path = images_dir / image_file
            #上下文获取
            context = self._find_image_in_md(image_file,md_content)
            if not context:
                print(f'{image_file}没有上下文')
                continue

            target_images.append((image_file,image_path,context))
        return target_images

    #视觉摘要
    def _step_3_generate_summarise(self,title,target_images):
        print("图片理解节点-视觉摘要...")
        summaries = {}
        #滑动窗口限流
        request_queue = deque()
        for image_file,image_path,context in target_images:
            self._apply_api_rate_limit(request_queue,max_requests=10)
            #视觉模型调用
            summaries[image_file] = self._summarise_image(image_path,root_folder=title,image_context=context)
        return summaries

    def _step_4_upload_and_replace(self,title,target_images,summaries,md_content):
        print('图片理解节点-上传和替换')

    def _find_image_in_md(self,image_file, md_content):
        partern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")
        match =  partern.search(md_content)
        if not match:
            return None
        star,end = match.span()
        pre_text = md_content[max(star-100,0):star]
        post_text = md_content[end:min(end+100,len(md_content))]
        return pre_text,post_text

    def _apply_api_rate_limit(self, request_queue, max_requests,window_time = 60):
        print("滑动窗口限流控制...")
        current_time = time.time()
        #计算当前请求时间与最早进入的时间差，如果该时间差大于窗口时间长度，则可以进入新的请求
        while request_queue and current_time - request_queue[0] >= window_time:
            request_queue.popleft()

        if len(request_queue) >= max_requests:
            sleep_time = window_time - (time.time() - request_queue[0])
            if sleep_time > 0:
                time.sleep(sleep_time)
                current_time = time.time()
                while request_queue and current_time - request_queue[0] >= window_time:
                    request_queue.popleft()

        request_queue.append(current_time)

    def _summarise_image(self, image_path, root_folder, image_context):
        print("调用视觉模型...")
        with open(image_path,'rb') as f :
            image_base64_str = base64.b64encode(f.read()).decode('utf8')
        vl_model = get_llm_client(lm_config.vl_model)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"""这是"{root_folder}"文件中的一张图片，图片上文部分为"{image_context[0]}"，下文部分为"{image_context[1]}"，请用中文简要总结这张图片的内容，用于 Markdown 图片标题。"""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64_str}"
                        }
                    }
                ]
            }
        ]

        response = vl_model.invoke(messages)

        return response.content.strip().replace("\n", "")


if __name__ == "__main__":
    md_path = "E:\AI1015\掌柜智库课件1015\Student\output\hak180产品安全手册\hak180产品安全手册.md"
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()
    init_state = {
        "md_content": md_content,
        "md_path": "E:\AI1015\掌柜智库课件1015\Student\output\hak180产品安全手册\hak180产品安全手册.md",
    }

    node = NodeMDImg()
    response = node(init_state)
    print(response)
