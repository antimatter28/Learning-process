import os
from openai import OpenAI
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
def ask_qwen(prompt_text):
    messages = [
        {"role": "system", "content": "你是一位帮助理解城市信息的助手"},
        {"role": "user", "content": prompt_text}
    ]
    result = client.chat.completions.create(model="qwen-plus",messages=messages,temperature=0.4,stop=["\n\n"])
    return result.choices[0].message.content

if __name__ == "__main__":
    