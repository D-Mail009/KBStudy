# data:image/png;base64,
# knowledge_base
# conda create --prefix E:\libs\p311 python=3.11 -y
#### Description
knowledge_base:掌柜智库

"""
    清华镜像
"""
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/

"""
    删除镜像
"""
conda config --remove-key channels

"""
    查看镜像
"""
conda config --set show_channel_urls yes
conda config --show channels


"""
    工程环境
"""
conda create -n py311 python=3.11
conda activate py311
python -m venv kb311
.\Scripts\activate


"""
    mineru
"""
官方：https://opendatalab.github.io/MinerU/zh/
官方：https://mineru.net/apiManage/docs
pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple
pip install uv -i https://mirrors.aliyun.com/pypi/simple
uv pip install -U "mineru[all]" -i https://mirrors.aliyun.com/pypi/simple
测试： mineru --version

"""
    mineru模型
"""
模型缓存：$env:MODELSCOPE_CACHE="D:\ai_models\modelscope_cache"
下模型：mineru-models-download
桌面客户端：https://mineru.net/
测试：mineru -p xxx.pdf -o output --backend pipeline

"""
    milvus
"""
pip uninstall -y pymilvus milvus-model FlagEmbedding
uv add pymilvus[model] transformers FlagEmbedding
pip install "pymilvus[model]" transformers FlagEmbedding

"""
    安装BGE-M3
"""
uv add pymilvus[model] transformers FlagEmbedding
pip install "pymilvus[model]" transformers FlagEmbedding
pip install modelscope
执行脚本：python download_bgem3.py
"""
    from modelscope.hub.snapshot_download import snapshot_download
    # 下载模型到当前目录下的 models/bge-m3 文件夹
    model_dir = snapshot_download('BAAI/bge-m3', cache_dir='D:/ai_models/modelscope_cache/models')
    print(f"模型已下载到: {model_dir}")
"""
测试：python -c "import torch; print('CUDA可用:', torch.cuda.is_available())"
万一测试不可用：pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128 (仅限于5090)

"""
    pytorch
"""
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
删除旧版本：pip uninstall torch torchvision torchaudio -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128 (5090)
cuda开发工具：https://developer.nvidia.com/cuda-12-4-0-download-archive
检查pytorch状态：python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
"""
    环境中安装了 TensorFlow
    transformers 库的 TensorFlow 后端模块不支持 Keras 3
    BGE-M3 是 PyTorch 模型、推理完全不需要 TensorFlow，
    但 transformers 导入时会自动探测环境中的所有深度学习后端，
    可能触发 TensorFlow 模块的加载，从而抛出错误
"""
冲突解决1：pip install tf-keras
冲突解决2：pip uninstall tensorflow keras tf-keras -y

测试：
import torch
print(torch.cuda.is_available())  # 如果输出 True，说明成功认出显卡！
print(torch.version.cuda)         # 这会显示你安装的 PyTorch 自带的 CUDA 版本（比如 12.1）


"""
    fastapi
"""
pip install fastapi
pip install "uvicorn[standard]"



"""
    若安装minio会报错，升级版本
"""
python -m pip install --upgrade pip


knowledge/
├── api/                              # API 路由层
│   ├── query_router.py              # 查询服务路由 (port 8001)
│   │   ├── POST /query              # 发起查询
│   │   ├── GET /stream/{session_id} # SSE 流式获取
│   │   ├── GET /history/{session_id}# 获取历史
│   │   └── DELETE /history/...      # 清除历史
│   └── import_router.py             # 导入服务路由 (port 8000)
│       ├── POST /upload             # 上传文件
│       └── GET /status/{task_id}    # 查询任务状态
│
├── core/                             # 核心配置
│   ├── deps.py                      # 依赖注入（单例管理）
│   └── paths.py                     # 路径常量配置
│
├── processor/                        # 业务处理流程（LangGraph）
│   ├── import_processor/               # 导入流程
│   │   ├── base.py           		 # 导入节点基类
│   │   ├── config.py           	  # 导入流程配置管理
│   │   ├── exceptions.py             # 导入流程自定义异常
│   │   ├── main_graph.py           # 导入流程图定义
│   │   ├── state.py                # 状态类型定义
│   │   └── nodes/                  # 处理节点
│   │       ├── node_entry.py            # 入口节点
│   │       ├── node_pdf_to_md.py        # PDF 转 MD
│   │       ├── node_md_img.py           # 图片处理
│   │       ├── node_document_split.py   # 文档切分
│   │       ├── node_item_name_recognition.py  # 商品识别
│   │       ├── node_bge_embedding.py    # 向量嵌入
│   │       └── node_import_milvus.py    # Milvus 存储
│   │
│   └── query_processor/              	# 查询流程
│       ├── base.py           		    # 查询节点基类
│       ├── config.py           	    # 查询流程配置管理
│       ├── exceptions.py               # 查询流程自定义异常
│       ├── main_graph.py           	# 查询流程图定义
│       ├── state.py                	# 状态类型定义
│       ├── prompt.py               	# 提示词模板
│       └── nodes/                  	# 处理节点
│           ├── node_item_name_confirm.py    # 商品确认
│           ├── node_vector_search.py        # 向量检索
│           ├── node_hyde_search.py          # HyDE 检索
│           ├── node_web_search_mcp.py       # Web 搜索
│           ├── node_rrf.py                  # RRF 融合
│           ├── node_rerank.py               # 重排序
│           └── node_answer_output.py        # 答案生成
│
├── schema/                          # 数据模型定义
│   ├── query_schema.py              # 查询请求/响应模型
│   ├── upload_schema.py             # 上传响应模型
│   └── task_schema.py               # 任务状态模型
│
├── services/                        # 业务服务层
│   ├── file_import_service.py       # 文件导入服务
│   └── task_service.py              # 任务管理服务
│
├── utils/                           # 工具函数库
│   ├── milvus_utils.py              # Milvus 向量库操作
│   ├── embedding_utils.py           # 向量嵌入工具
│   ├── llm_utils.py                 # LLM 客户端封装
│   ├── reranker_utils.py            # Reranker 模型
│   ├── mongo_history_utils.py       # MongoDB 历史记录
│   ├── sse_utils.py                 # SSE 流式推送
│   ├── task_utils.py                # 任务状态管理
│   └── minio_utils.py               # MinIO 对象存储
│
├── front/                           # 前端页面
│   ├── chat.html                    # 聊天界面
│   └── import.html                  # 导入界面
│
├── test/                             # 测试代码
├── docs/                             # 文档目录
├── temp_data/                        # 临时数据目录
├── .env                              # 环境配置文件
├── .env.example                      # 环境配置文件模板
├── pyproject.toml                    # Python 依赖声明
└── uv.locl							# uv版本锁定文件

pip install mcp==1.30.0 --force-reinstall
全量安装脚本：
python -m pip install --upgrade pip==26.2.1 uv==0.12.23 setuptools==81.0.0 wheel==0.47.0 && uv pip install --force-reinstall accelerate==1.15.0 addict==2.4.0 aiofiles==25.1.0 aiohappyeyeballs==2.7.1 aiohttp==3.14.3 aiosignal==1.4.0 aiosqlite==0.22.1 annotated-doc==0.0.5 annotated-types==0.8.0 anyio==4.15.1 apache-tvm-ffi==0.1.14.post1 argon2-cffi==25.1.0 argon2-cffi-bindings==26.1.0 attrs==26.1.0 av==18.1.0 beautifulsoup4==4.15.0 brotli==1.2.0 cachetools==7.2.0 certifi==2026.7.22 cffi==2.1.1 charset-normalizer==3.5.2 click==8.5.0 cloudpickle==3.1.2 cobble==0.1.4 colorama==0.4.6 colorlog==6.12.0 cryptography==50.0.2 dashscope==1.27.7 datasets==5.0.1 dill==0.4.1 distro==1.9.0 dnspython==2.8.0 docvortex==0.5.9 einops==0.8.2 et_xmlfile==2.0.0 fastapi==0.142.2 filelock==4.0.11 fire==0.7.1 fla-core==0.5.2 "FlagEmbedding==1.4.2" flash-linear-attention==0.5.2 flatbuffers==25.12.19 fonttools==4.66.1 frozenlist==1.8.0 fsspec==2026.6.0 ftfy==6.3.1 gradio==6.29.1 gradio_client==2.7.2 grandalf==0.8 griffelib==2.3.0 groovy==0.1.2 grpcio==1.84.0 h11==0.16.0 hf-gradio==0.4.1 hf-xet==1.6.0 httpcore==1.0.9 httpcore2==2.13.1 httpx==0.28.1 httpx-retries==0.6.0 httpx-sse==0.4.3 httpx2==2.13.1 huggingface_hub==1.33.0 idna==3.20 ir_datasets==0.6.3 jieba==0.42.1 Jinja2==3.1.6 jiter==0.17.0 joblib==1.6.0 json_repair==0.63.5 jsonpatch==1.33 jsonpointer==3.1.1 jsonschema==4.26.0 jsonschema-specifications==2025.9.1 langchain==1.4.3 langchain-core==1.6.6 langchain-openai==1.6.7 langchain-protocol==0.0.19 langchain-text-splitters==1.1.3 langgraph==1.2.12 langgraph-checkpoint==4.2.0 langgraph-prebuilt==1.1.0 langgraph-sdk==0.4.5 langsmith==0.14.4 latex2mathml==3.81.1 lmdeploy==0.17.0 loguru==0.7.3 lxml==6.1.3 lz4==4.4.5 magika==1.0.3 mammoth==1.13.0 markdown-it-py==4.2.0 MarkupSafe==3.0.4 mathml2omml==0.0.2 mcp==1.30.0 mcp-types==2.3.0 mdurl==0.1.2 metafile-render==0.3.0 "mineru[all]==4.0.10" mineru-llama-cpp==0.1.2 mineru_vl_utils==2.0.5 minio==7.2.20 mmengine-lite==0.10.7 modelscope==1.40.1 modelscope-hub==0.4.5 mpmath==1.3.0 msgpack==1.2.3 multidict==6.9.1 multiprocess==0.70.19 narwhals==2.26.0 networkx==3.6.1 nh3==0.3.7 numpy==2.4.6 olefile==0.47 onnxruntime==1.30.0 openai==2.54.0 openai-agents==0.23.1 openai-harmony==0.0.8 opencv-python==5.0.0.93 opencv-python-headless==5.0.0.93 openpyxl==3.1.5 opentelemetry-api==1.45.0 orjson==3.12.0 ormsgpack==1.12.2 packaging==26.3 pandas==3.0.6 partial-json-parser==0.2.1.1.post7 peft==0.14.0 pillow==12.3.0 platformdirs==4.12.3 prometheus_client==0.26.0 propcache==0.5.4 protobuf==7.36.2 psutil==7.2.2 pyarrow==25.0.1 pybase64==1.5.1 pyclipper==1.4.0 pycparser==3.0 pycryptodome==3.24.0 pydantic==2.13.5 pydantic_core==2.46.5 pydantic-settings==2.15.0 pydub==0.25.1 Pygments==2.21.0 PyJWT==2.15.1 pylatexenc==2.11 "pymilvus[model]==3.0.2" pymilvus.model==0.3.4 pymongo==4.18.2 pyparsing==3.3.3 pypdf==6.19.0 pypdfium2==5.14.0 pypptx-with-oxml==1.0.3 python-dateutil==2.9.0.post0 python-docx==1.2.0 python-dotenv==1.2.4 python-multipart==0.0.32 pytz==2026.5 pywin32==312 PyYAML==6.0.3 pyzmq==27.2.0 qwen-vl-utils==0.0.14 ray==2.59.0 rdkit==2026.3.6 referencing==0.37.0 regex==2026.9.29 reportlab==5.0.1 requests==2.34.2 requests-toolbelt==1.0.0 resvg_py==0.5.0 rich==15.0.0 rl_accel==0.9.1 rpds-py==2026.9.1 safehttpx==0.1.7 safetensors==0.8.0 scikit-learn==1.9.1 scipy==1.17.1 semantic-version==2.10.0 sentence-transformers==6.1.0 sentencepiece==0.2.2 shapely==2.1.2 shellingham==1.5.4 shortuuid==1.0.13 six==1.17.0 sniffio==1.3.1 soupsieve==2.10 sse-starlette==3.5.0 starlette==1.7.0 sympy==1.14.0 tenacity==9.1.4 termcolor==3.3.0 threadpoolctl==3.7.0 tiktoken==0.14.0 tinycss2==1.5.1 tokenizers==0.23.2 tomlkit==0.14.0 "torch==2.12.0.dev20260408+cu128" "torchvision==0.27.0.dev20260407+cu128" tqdm==4.70.1 transformers==5.18.0 truststore==0.10.4 typer==0.27.2 typing_extensions==4.16.0 typing-inspection==0.4.4 tzdata==2026.5 urllib3==2.8.0 uuid_utils==0.17.1 uvicorn==0.54.0 watchfiles==1.3.0 wcwidth==0.9.2 webencodings==0.6.1 websocket-client==1.9.2 websockets==16.1.1 win32_setctime==1.2.0 xgrammar==0.2.8 xlsxwriter==3.2.9 xxhash==4.0.1 yapf==0.43.0 yarl==1.25.1 ziafont==0.11 ziamath==0.13 zstandard==0.25.0



"""
g_node_answer_output_核心逻辑分析
"""

## 定位

问答流程图的**答案输出（终端）节点**：`NodeAnswerOutput(NodeBase)`，负责把最终答案产出并交付给前端（SSE 流）和历史库（MongoDB）。

- 文件：`processor/query_processor/nodes/g_node_answer_output.py`
- 节点名：`node_answer_output`
- 主入口：`process(state)`，内部按 6 个阶段顺序执行

## 核心流程（6 步）

| 步骤 | 对应方法 | 做什么 |
|---|---|---|
| 1. 检查已有答案 | `_step_1_check_answer` | state 中已有 answer 则**短路**：流式推 DELTA / 非流式 set_task_result，跳过生成 |
| 2. 构建 Prompt | `_step_2_construct_prompt` | 无答案时组装：问题（优先 rewritten_query）+ 商品名 item_names + 重排文档 + 历史对话 → 填充 ANSWER_PROMPT 模板；文档先占 12000 字符预算，剩余额度给历史 |
| 3. LLM 生成 | `_step_3_generate_response` | 流式：`llm.stream` 逐 chunk 推 SSE DELTA；非流式：`llm.invoke`；结果写入 `state["answer"]`，异常有兜底文案 |
| 4. 提取图片 | `_extract_images_from_docs` | 从 reranked_docs 提取图片 URL：① doc["url"] 为图片后缀（联网结果）② content 正文中 Markdown 图片正则（本地文档），set 去重 |
| 5. 写历史 | `_step_4_write_history` | `save_chat_message` 存 MongoDB（assistant 角色，含 image_urls）；失败仅告警，不阻断主链路 |
| 6. 收尾兜底 | process 尾部 | `add_done_task` 标记完成；流式模式推送 `SSEEvent.FINAL`（answer / status / image_urls），保证前端总能收尾 |

> 注意：Step 1 短路只跳过 Step 2、3；Step 4/5/6 无论是否有现成答案都会执行（图片提取、历史落库、结束事件都依赖最终 answer）。

## 设计要点

- **短路复用**：已有答案直接输出，不重复调用 LLM（幂等、省成本）。
- **字符预算控制**：`MAX_CONTEXT_CHARS = 12000`，文档优先、历史兜底，防止 Token 溢出。
- **双模式兼容**：流式（逐块推 DELTA）与非流式（一次性结果）走统一出口，模式由 `state["is_stream"]` 决定。
- **容错设计**：LLM 异常有兜底（流式推 ERROR、非流式写固定文案）；写库失败不影响主链路；FINAL 事件兜底结束信号。
- **图片双通道提取**：联网结果走 url 字段后缀判断，本地文档走 Markdown 正则，去重后随答案下发。

