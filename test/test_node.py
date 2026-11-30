from typing import TypedDict

from langgraph.constants import START, END
from langgraph.graph import StateGraph


# 全局数据状态
class State(TypedDict):
    name:str

class ANode:
    def __init__(self):
        print("init...")

    def __call__(self, state: State):
        print("call...")
        self.process(state)

    def process(self, state: State):
        print("process...,所有节点默认执行的核心逻辑...")
        return state

if __name__ == "__main__":
    a = ANode()

    # 创建图
    builder = StateGraph(State)

    # 设置图
    builder.add_node("a",a)
    builder.add_edge(START,"a")
    builder.add_edge("a",END)

    # 编译图
    graph = builder.compile()

    # 运行图
    response = graph.invoke({})
    print(response)

