import os
import glob
import pdfplumber
import re
from openai import OpenAI

# 创建千问大模型客户端实例
client = OpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


def get_paper_from_local(paper_folder="paper"):
    """
    从本地文件夹加载PDF论文内容。

    Args:
        paper_folder (str): 存放论文的文件夹路径，默认为"paper"

    Returns:
        str: 论文内容，如果文件不存在则返回None
    """

    # 获取文件夹中所有pdf文件
    pdf_files = glob.glob(os.path.join(paper_folder, "*.pdf"))

    # 检查是否有文件
    if not pdf_files:
        print(f"文件夹 {paper_folder} 中没有找到pdf文件")
        return None

    # 读取第一个PDF文件的内容
    try:
        content = ""
        with pdfplumber.open(pdf_files[0]) as pdf:
            for page in pdf.pages:
                text = page.extract_text()

                if text:
                    # 文本清洗：只保留中文字符
                    chinese_text = re.sub(r'[^\u4e00-\u9fff]', '', text)
                    if chinese_text:  # 只有当存在中文时才添加
                        content += chinese_text + "\n"

        return content
    except Exception as e:
        print(f"读取PDF文件出错 {pdf_files[0]}: {e}")
        return None


def call_qwen_model(prompt, model="qwen-plus"):
    """
    调用千问大模型

    Args:
        prompt (str): 输入提示词
        model (str): 模型名称，默认为qwen-plus

    Returns:
        str: 模型回复内容
    """
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0.1,
            top_p=0.8
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"调用千问模型出错: {e}")
        return None


def extract_kg_elements_with_qwen(paper_content):
    """
    调用千问大模型从论文内容中提取实体、关系和属性，构建医药知识图谱三元素。
    """
    # 构造更详细的提示词
    prompt = f"""
    你是医学领域的专家，请仔细阅读以下医学论文内容，从中提取构建医药知识图谱所需的三元素。

    任务说明：
    1. 识别医学实体：疾病、症状、药物、副作用、检查、手术、科室、基因
    2. 识别实体间关系：疾病-症状(表现为)、疾病-药物(治疗)、药物-副作用(引起)、疾病-检查(需做)、疾病-手术(需做)、疾病-科室(属于)、疾病-基因(相关)
    3. 提取实体属性：如疾病的发生率、症状的严重程度等

    实体类型定义：
    - 疾病(Disease)：各种疾病名称
    - 症状(Symptom)：疾病表现的症状
    - 药物(Drug)：治疗药物名称
    - 副作用(SideEffect)：药物副作用
    - 检查(Test)：医学检查项目
    - 手术(Surgery)：手术操作
    - 科室(Department)：医学科室
    - 基因(Gene)：相关基因

    关系类型定义：
    - 表现为：疾病 -> 症状
    - 治疗：疾病 -> 药物
    - 引起：药物 -> 副作用
    - 需做：疾病 -> 检查
    - 需做：疾病 -> 手术
    - 属于：疾病 -> 科室
    - 相关：疾病 -> 基因

    论文内容：
    {paper_content[:4000]}  # 限制内容长度，避免超出模型输入限制

    请严格按照以下JSON格式输出，即使没有找到相关内容也必须返回格式正确的JSON：
    {{
        "entities": [
            {{"id": "e1", "name": "实体名称", "type": "实体类型"}},
            ...
        ],
        "relations": [
            {{"source": "e1", "target": "e2", "type": "关系类型"}},
            ...
        ],
        "attributes": [
            {{"entity_id": "e1", "key": "属性名", "value": "属性值"}},
            ...
        ]
    }}

    注意事项：
    1. 实体ID使用e1, e2, e3...格式
    2. 严格按照定义的实体类型和关系类型
    3. 确保JSON格式正确
    4. 如果没有相关内容，返回空数组
    """

    # 调用千问大模型
    response = call_qwen_model(prompt)

    if response:
        try:
            import json
            # 尝试从响应中提取JSON部分（处理可能的格式问题）
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                return result
            else:
                print("未找到有效的JSON格式响应")
                return {"entities": [], "relations": [], "attributes": []}
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            print(f"响应内容: {response}")
            return {"entities": [], "relations": [], "attributes": []}
        except Exception as e:
            print(f"解析模型返回结果出错: {e}")
            return {"entities": [], "relations": [], "attributes": []}
    else:
        return {"entities": [], "relations": [], "attributes": []}



# 测试代码
def validate_kg_elements(kg_elements):
    """
    验证知识图谱元素的有效性
    """
    valid_entity_types = {"Disease", "Symptom", "Drug", "SideEffect", "Test", "Surgery", "Department", "Gene"}
    valid_relation_types = {"表现为", "治疗", "引起", "需做", "属于", "相关"}

    entities = kg_elements.get("entities", [])
    relations = kg_elements.get("relations", [])
    attributes = kg_elements.get("attributes", [])

    # 验证实体类型
    invalid_entities = [e for e in entities if e.get("type") not in valid_entity_types]
    if invalid_entities:
        print(f"发现无效实体类型: {invalid_entities}")

    # 验证关系类型
    invalid_relations = [r for r in relations if r.get("type") not in valid_relation_types]
    if invalid_relations:
        print(f"发现无效关系类型: {invalid_relations}")

    return len(entities) > 0 or len(relations) > 0


def test_get_paper_from_local():
    """
    测试get_paper_from_local函数
    """
    # 调用函数获取论文内容
    paper_content = get_paper_from_local("paper")

    # 输出结果
    if paper_content:
        print("成功读取论文内容:")
        print("=" * 50)
        print(paper_content[:1000] + "..." if len(paper_content) > 1000 else paper_content)  # 增加显示字符数
        print("=" * 50)
        print(f"内容长度: {len(paper_content)} 字符")

        # 调用千问大模型提取知识图谱元素
        print("\n正在调用千问大模型提取知识图谱元素...")
        kg_elements = extract_kg_elements_with_qwen(paper_content)

        if kg_elements:
            print("成功获取知识图谱数据")
            print(f"实体数量: {len(kg_elements.get('entities', []))}")
            print(f"关系数量: {len(kg_elements.get('relations', []))}")
            print(f"属性数量: {len(kg_elements.get('attributes', []))}")

            # 验证结果
            is_valid = validate_kg_elements(kg_elements)
            if is_valid:
                print("提取的知识图谱元素格式正确")
            else:
                print("提取的知识图谱元素可能存在问题")

            # 打印部分示例
            if kg_elements.get("entities"):
                print(f"示例实体: {kg_elements['entities'][:3]}")
            if kg_elements.get("relations"):
                print(f"示例关系: {kg_elements['relations'][:3]}")
        else:
            print("未能提取到知识图谱元素")
    else:
        print("未能读取到论文内容")


# 执行测试
if __name__ == "__main__":
    test_get_paper_from_local()
