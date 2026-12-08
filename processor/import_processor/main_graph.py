from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.import_processor.nodes.a_node_entry import NodeEntry
from processor.import_processor.nodes.b_node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.c_node_md_img import NodeMDImg
from processor.import_processor.nodes.d_node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.e_node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.f_node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.g_node_import_milvus import NodeImportMilvus
from processor.import_processor.state import ImportGraphState


class KBImportWorkflow:
    def __init__(self,config=None):
        self._compiled_graph = None

#创建图
    def build_graph(self):
        graph_build = StateGraph(ImportGraphState)

        graph_build.add_node('a',NodeEntry())
        graph_build.add_node("b", NodePDFToMD())
        graph_build.add_node("c", NodeMDImg())
        graph_build.add_node("d", NodeDocumentSplit())
        graph_build.add_node("e", NodeItemNameRecognition())
        graph_build.add_node("f", NodeBGEEmbedding())
        graph_build.add_node("g", NodeImportMilvus())

        graph_build.set_entry_point('a')
        graph_build.add_conditional_edges('a',self.router_after_entry)
        graph_build.add_edge('b','c')
        graph_build.add_edge('c','d')
        graph_build.add_edge('d','e')
        graph_build.add_edge('e','f')
        graph_build.add_edge('f','g')
        graph_build.add_edge('g',END)
        #编译
        graph = graph_build.compile()

        return graph

    #路由判断
    @staticmethod
    def router_after_entry(state:ImportGraphState):
        print('route_after_entry is running,判断式pdf还是md的路由...')
        if state.get('is_md_read_enabled'):
            return 'c'
        elif state.get('is_pdf_read_enabled'):
            return 'b'
        else:
            print("路由判断用户上传的文档既不是pdf又不是md，直接结束工作流...")
            return END

    #判断图是否创建，否则创建图
    @property
    def graph(self):
        print("graph is creating...")
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph

    def run(self,state:ImportGraphState,stream:bool=False):
        print("KBImportWorkflow is running...")
        if stream:
            return self.graph.stream(state,stream_mode='values')
        else:
            return self.graph.invoke(state)

if __name__ == "__main__":
    workflow = KBImportWorkflow()
    init_state = {'import_file_path': r'E:\AI1015\掌柜智库课件1015\Student\doc\华为显示器 B3-211H 用户指南-(NSN-21BZ,02,zh-cn).pdf'}
    fianl_state = workflow.run(init_state,stream=True)
    for _ in fianl_state:
        pass  # print(chunk)