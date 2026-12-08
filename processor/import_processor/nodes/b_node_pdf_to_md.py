from config.mineru_config import mineru_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState
from pathlib import Path
import requests
import time
import zipfile
from pathlib import Path

class NodePDFToMD(BaseNode):
    """
    PDF 转 Markdown 节点：PDF结构化解析
    """

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        print("node_pdf_to_md is running...")
        pdf_path_obj, output_dir_obj = self._step_1_validate_paths(state)  # 返回二元组

        # 2 上传和轮询url
        zip_url = self._step_2_upload_and_pull(pdf_path_obj)  #  返回下载url

        #下载解压
        md_path = self._step_3_download_and_extract(zip_url,output_dir_obj,pdf_path_obj.stem)
        print(f"解压完成,解压后文件名:{md_path}")

        #读取md_content
        with open(md_path,'r',encoding="utf-8") as f:
            md_content = f.read()
        state["md_content"] = md_content  # 文档内容
        state["md_path"] = md_path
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
        if get_response.status_code != 200:
            raise FileProcessingError(message='上传连接获取失败')
        get_result = get_response.json()
        if get_result['code'] != 0:
            raise FileProcessingError(message='上传连接获取失败')
        batch_id = get_result['data']['batch_id']
        url = get_result['data']['file_urls'][0]

        #上传文本
        with open(pdf_path_obj,'rb') as f:
            res = requests.put(url,data=f)
            if res.status_code != 200:
                raise FileProcessingError(message='上传失败')
        #获取下载链接
        pull_url = f"{base_url}/extract-results/batch/{batch_id}"
        star_time = time.time()
        timeout_s = 300
        pull_interval = 3
        while True:
            end_time = time.time() - star_time
            if end_time > timeout_s:
                raise FileProcessingError(message='连接超时')
            try:
                res = requests.get(url=pull_url,headers=header,timeout=10)
            except Exception as e:
                print('获取下载链接失败,正在重新获取')
                time.sleep(pull_interval)
                continue
            if res.status_code != 200:
                raise FileProcessingError(message='获取失败')
            install_result = res.json()
            if install_result['code'] != 0:
                raise FileProcessingError(message='转换失败')
            extract_results = install_result["data"]["extract_result"]
            extract_res = extract_results[0]
            state = extract_res['state']
            if state == 'done':
                full_zip_url = extract_res['full_zip_url']
                return full_zip_url
            elif state == 'failed':
                raise FileProcessingError(message='转换失败')
            else:
                print('转换未完成稍等')
                time.sleep(pull_interval)

    def _step_3_download_and_extract(self,zip_url,output_dir_obj,title):
        #下载
        response = requests.get(zip_url)
        if response.status_code != 200:
            raise FileProcessingError(message='下载请求失败')
        zip_save_path = output_dir_obj / f'{title}_result.zip'
        with open(zip_save_path,'wb') as f:
            f.write(response.content)
        print(f"将zip压缩包放在{zip_save_path}目录下")

        #创建解压目录
        extract_target_dir = output_dir_obj / title
        extract_target_dir.mkdir(parents=True, exist_ok=True)
        #解压
        with zipfile.ZipFile(zip_save_path,'r') as zip_ref:
            zip_ref.extractall(extract_target_dir)
        print(f"已将{zip_save_path}压缩包解压到{extract_target_dir}目录下...")
        #改名
        target_md_file = extract_target_dir / 'full.md'
        new_md_file = target_md_file.with_name(f'{title}.md')
        target_md_file.replace(new_md_file)
        return str(new_md_file.absolute())

if __name__ == "__main__":
    init_state = {
        "pdf_path": "E:/AI1015/掌柜智库课件1015/Student/doc/hak180产品安全手册.pdf", "file_dir": r"E:\AI1015\掌柜智库课件1015\Student\output"}

    node = NodePDFToMD()
    response = node.process(init_state)
    # print(response)