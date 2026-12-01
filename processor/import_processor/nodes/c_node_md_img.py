import os
import re
from collections import deque
from pathlib import Path

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState



class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        print("node_md_img is running...")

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
        return md_path,md_content, images_dir
    # 图片扫描
    def _step_2_scan_images(self,md_content,images_dir)-> list[tuple[str, str,tuple[str, str]]]:
        print("图片理解节点-图片扫描...")
        target_images = []

