from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from pathlib import Path

class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    """

    name = "node_entry"

    def process(self, state: ImportGraphState):
        print("node_entry is running...")
        import_file_path = state.get("import_file_path")

        if not import_file_path:
            raise StateFieldError(field_name = 'import_file_path参数不存在')
        path_obj = Path(import_file_path)
        if not path_obj.exists():
            raise StateFieldError(field_name='文件不存在')

        if path_obj.suffix == ".pdf":
            state['is_pdf_read_enabled'] = True
            state['import_file_path'] = import_file_path
        if path_obj.suffix == ".md":
            state['is_md_read_enabled'] = True
            state['import_file_path'] = import_file_path

        state['file_title'] = path_obj.stem
        state['file_dir'] = r'E:\AI1015\掌柜智库课件1015\Student\output'
        return state
if __name__ == '__main__':
    init_state = {'import_file_path':'E:/AI1015/掌柜智库课件1015/Student/doc'}
    node_entry = NodeEntry()
    response = node_entry(init_state)
    print(response)