import os
from flask import Flask, request, Response, stream_with_context
from dotenv import load_dotenv
import openai
import json
from pathlib import Path

load_dotenv()

app = Flask(__name__)

# 配置 OpenAI 客户端
client = openai.OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY")
)

def generate_event(event_type, data):
    """生成 SSE 事件"""
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

@app.route('/query', methods=['POST'])
def query_file():
    """
    API endpoint: 根据文件内容回答问题
    Request body: {"query": "问题", "file_path": "文件路径"}
    """
    data = request.get_json()
    query = data.get('query')
    file_path = data.get('file_path')

    if not query or not file_path:
        return {"error": "query 和 file_path 参数必填"}, 400

    def generate():
        try:
            # 事件1: 开始读取文件
            yield generate_event("file_read_start", {
                "message": "开始读取文件",
                "file_path": file_path
            })

            # 检查文件是否存在
            if not os.path.exists(file_path):
                yield generate_event("error", {
                    "message": f"文件不存在: {file_path}"
                })
                return

            # 读取文件内容
            with open(file_path, 'r', encoding='utf-8') as f:
                file_content = f.read()

            file_size = len(file_content)

            # 事件2: 文件读取完成
            yield generate_event("file_read_complete", {
                "message": "文件读取完成",
                "file_size": file_size,
                "file_path": file_path
            })

            # 事件3: 开始调用 LLM
            yield generate_event("llm_call_start", {
                "message": "开始调用 LLM API"
            })

            # 构建提示词
            prompt = f"""请根据以下文件内容回答用户的问题。

文件内容:
{file_content}

用户问题: {query}

请提供详细的回答:"""

            # 调用 LLM 流式 API
            stream = client.chat.completions.create(
                model=os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo"),
                messages=[
                    {"role": "user", "content": prompt}
                ],
                stream=True
            )

            # 事件4: LLM 开始返回内容
            yield generate_event("llm_response_start", {
                "message": "LLM 开始返回内容"
            })

            # 流式返回 LLM 响应
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    yield generate_event("llm_response_chunk", {
                        "content": content
                    })

            # 事件5: LLM 响应完成
            yield generate_event("llm_response_complete", {
                "message": "LLM 响应完成"
            })

            # 事件6: 整体完成
            yield generate_event("complete", {
                "message": "处理完成"
            })

        except Exception as e:
            yield generate_event("error", {
                "message": str(e)
            })

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no'
        }
    )

if __name__ == '__main__':
    app.run(debug=True, port=2121, threaded=True)
