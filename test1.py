import os
import glob
import pdfplumber
import re
import dashscope
from http import HTTPStatus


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

# 测试代码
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
        print(paper_content)
        print("=" * 50)
        print(f"内容长度: {len(paper_content)} 字符")
    else:
        print("未能读取到论文内容")


def extract_kg_elements_with_qwen(paper_content):
    """
    调用千问大模型从论文内容中提取实体、关系和属性，构建医药知识图谱三元素。

    知识图谱知识体系说明：
    - 8种实体类型：疾病(Disease)、症状(Symptom)、药物(Drug)、副作用(SideEffect)、
      检查(Test)、手术(Surgery)、科室(Department)、基因(Gene)
    - 关系类型包括：HAS_SYMPTOM(疾病->症状)、TREATED_WITH(疾病->药物)、
      HAS_SIDE_EFFECT(药物->副作用)、INDICATES(疾病->检查)、
      PERFORMED_FOR(疾病->手术)、BELONGS_TO(疾病->科室)、RELATED_TO(疾病->基因)等
    - 属性包括各实体的基本描述信息

    Args:
        paper_content (str): 论文内容文本

    Returns:
        dict: 包含entities(实体)、relations(关系)、attributes(属性)的字典
    """

    paper_content = get_paper_from_local("paper")
    # 构造提示词
    prompt = f"""
    你是医学领域的专家，请仔细阅读以下医学论文内容，从中提取构建医药知识图谱所需的三元素：
    
    知识图谱体系定义：
    实体类型（8种）：疾病,症状,药物,副作用,检查,手术,科室,基因
    关系类型：疾病-症状(表现为)、疾病-药物(治疗)、药物-副作用(引起)、疾病-检查(需做)、
             疾病-手术(需做)、疾病-科室(属于)、疾病-基因(相关)
    
    论文内容：
    {paper_content}
    
    请严格按照以下JSON格式输出：
    {{
        "entities": [
            {{"id": "唯一标识符", "name": "实体名称", "type": "实体类型"}},
            ...
        ],
        "relations": [
            {{"source": "源实体ID", "target": "目标实体ID", "type": "关系类型"}},
            ...
        ],
        "attributes": [
            {{"entity_id": "实体ID", "key": "属性名", "value": "属性值"}},
            ...
        ]
    }}
    
    要求：
    1. 只提取医学领域相关内容
    2. 实体类型必须是8种之一
    3. 输出严格遵循JSON格式
    4. 如无相关内容请返回空数组
    """

    try:
        # 调用千问大模型
        response = dashscope.Generation.call(
            model='qwen-plus',
            prompt=prompt,
            temperature=0.1,
            top_p=0.8,
            result_format='message'
        )

        if response.status_code == HTTPStatus.OK:
            # 解析返回的JSON内容
            import json
            result = json.loads(response.output.text)
            return result
        else:
            print(f"调用千问大模型失败: {response.code} {response.message}")
            return {"entities": [], "relations": [], "attributes": []}

    except Exception as e:
        print(f"调用千问大模型出错: {e}")
        return {"entities": [], "relations": [], "attributes": []}



# 执行测试
if __name__ == "__main__":
    test_get_paper_from_local()
    extract_kg_elements_with_qwen()