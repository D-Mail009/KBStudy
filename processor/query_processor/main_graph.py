from langgraph.constants import START, END
from langgraph.graph import StateGraph

from processor.query_processor.nodes.a_node_item_name_confirm import NodeItemNameConfirm
from processor.query_processor.nodes.b_node_search_embedding import NodeSearchEmbedding
from processor.query_processor.nodes.c_node_search_embedding_hyde import NodeSearchEmbeddingHyde
from processor.query_processor.nodes.d_node_web_search_mcp import NodeWebSearchMcp
from processor.query_processor.nodes.e_node_rrf import NodeRrf
from processor.query_processor.nodes.f_node_rerank import NodeRerank
from processor.query_processor.nodes.g_node_answer_output import NodeAnswerOutput
from processor.query_processor.state import QueryGraphState

class KBQueryWorkflow:
    #初始化
    def __init__(self):
        #初始化图(我认为就是创建一个图来存入后续的节点跟边)QueryGraphState是状态
        self.workflow = StateGraph(QueryGraphState)
        #编译图
        self._compiled_graph = None
        #初始化节点
        self._init_nodes()
        #添加节点到图
        self._register_nodes()
        #添加边并且设置路游条件
        self._setup_routes()

    def _init_nodes(self):
        self.a_node_item_name_confirm = NodeItemNameConfirm()
        self.b_node_search_embedding = NodeSearchEmbedding()
        self.c_node_search_embedding_hyde = NodeSearchEmbeddingHyde()
        self.d_node_web_search_mcp = NodeWebSearchMcp()
        self.e_node_rrf = NodeRrf()
        self.f_node_rerank = NodeRerank()
        self.g_node_answer_output = NodeAnswerOutput()

    def _register_nodes(self):
        self.workflow.add_node('a_node_item_name_confirm',self.a_node_item_name_confirm)
        self.workflow.add_node('b_node_search_embedding',self.b_node_search_embedding)
        self.workflow.add_node('c_node_search_embedding_hyde', self.c_node_search_embedding_hyde)
        self.workflow.add_node('d_node_web_search_mcp', self.d_node_web_search_mcp)
        self.workflow.add_node('e_node_rrf', self.e_node_rrf)
        self.workflow.add_node('f_node_rerank', self.f_node_rerank)
        self.workflow.add_node('g_node_answer_output', self.g_node_answer_output)

    def _setup_routes(self):
        self.workflow.set_entry_point('a_node_item_name_confirm')
        self.workflow.add_conditional_edges('a_node_item_name_confirm',self._route_after_item_name_confirm,
                                            {
                                                "b_node_search_embedding": "b_node_search_embedding",
                                                "c_node_search_embedding_hyde": "c_node_search_embedding_hyde",
                                                "d_node_web_search_mcp": "d_node_web_search_mcp",
                                                "g_node_answer_output": "g_node_answer_output"
                                            }
                                            )
        self.workflow.add_edge('b_node_search_embedding','e_node_rrf')
        self.workflow.add_edge('c_node_search_embedding_hyde','e_node_rrf')
        self.workflow.add_edge('d_node_web_search_mcp','e_node_rrf')

        self.workflow.add_edge('e_node_rrf','f_node_rerank')
        self.workflow.add_edge('f_node_rerank','g_node_answer_output')
        self.workflow.add_edge('g_node_answer_output',END)

    #路由判断
    def _route_after_item_name_confirm(self,state):
        if state.get('answer'):
            print("没有识别到明确的意图商品名...")
            return 'g_node_answer_output'
        else:
            print("识别到明确意图商品名...")
            return ["b_node_search_embedding","c_node_search_embedding_hyde","d_node_web_search_mcp"]

    def run(self,init_state:StateGraph,stream:bool=False):
        print("检索工作流，运行图，...")
        if not self._compiled_graph:
            self.compile()
        if stream:
            return self._compiled_graph.stream(init_state)
        else:
            return self._compiled_graph.invoke(init_state)

    def compile(self):
        print("检索流程，编译图...")
        if not self._compiled_graph:
            self._compiled_graph = self.workflow.compile()
        return self._compiled_graph

if __name__ == "__main__":
    workflow = KBQueryWorkflow()
    init_state = {
        "session_id":123,
        "original_query":"老铁，那啥，华为MateBookB5这个东东，咋鼓捣上啊？"
    }
    response = workflow.run(init_state,stream=True)
    for res in response:
        print(res)