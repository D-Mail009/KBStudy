from config.mineru_config import mineru_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from pathlib import Path
import requests

class NodePDFToMD(BaseNode):
    """
    PDF 转 Markdown 节点：PDF结构化解析
    """

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        print("node_pdf_to_md is running...")
        pdf_path_obj, output_dir_obj = self._step_1_validate_paths(state)  # 返回二元组

        # 2 上传和轮询url
        zip_url = self._step_2_upload_and_pull(pdf_path_obj)  # todo 返回下载url
        return state

    def _step_1_validate_paths(self,state):
        print('NodePDFToMD,_step_1_validate_paths is running...')
        pdf_path = state.get('pdf_path')
        if not pdf_path:
            raise StateFieldError(field_name='_step_1_validate_paths -> pdf_path没有...')
        file_dir = state.get('file_dir')
        if not file_dir:
            raise StateFieldError(field_name='_step_1_validate_paths -> file_dir没有...')
        pdf_path_obj = Path(pdf_path)
        if not pdf_path_obj.exists():
            raise StateFieldError(field_name='_step_1_validate_paths -> pdf路径不存在...')
        file_dir_obj = Path(file_dir)
        if not file_dir_obj.exists():
            raise StateFieldError(field_name='_step_1_validate_paths -> output_dir_obj路径不存在...')
        return pdf_path_obj, file_dir_obj

    def _step_2_upload_and_pull(self,pdf_path_obj):
        api_token = mineru_config.api_token
        base_url = mineru_config.base_url
        header={
            'Content-Type': 'application/json',
            'Authorization': 'Bearer ' + api_token
        }
        data = {
            'files':[
                {'name':pdf_path_obj.name}
            ],
            'model_version':'vlm'
        }
        get_url = f"{base_url}/file-urls/batch"
        get_response = requests.post(get_url,headers=header,json=data)
        if get_response.status_code == 200:
            print('获取到上传连接',get_response.json())
        return None

if __name__ == "__main__":
    init_state = {
        "pdf_path": "E:/AI1015/掌柜智库课件1015/Student/doc", "file_dir": r"E:\AI1015\掌柜智库课件1015\Student\output"}

    node = NodePDFToMD()
    response = node.process(init_state)
    print(response)