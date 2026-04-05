# -*- coding: utf-8 -*-
"""
基于Neo4j、BERT和PyVis的医疗知识图谱构建与问答系统

本文件包含构建医疗知识图谱和问答系统的完整代码。

"""

import requests
from bs4 import BeautifulSoup
import spacy
from neo4j import GraphDatabase
import pandas as pd
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from pyvis.network import Network
import os


# 添加千问模型相关导入
from openai import OpenAI


# 设置环境变量 (可选，用于配置Neo4j连接)
os.environ['NEO4J_URI'] = "bolt://localhost:7687"
os.environ['NEO4J_USER'] = 'neo4j'
os.environ['NEO4J_PASSWORD'] = '12345678'  # 替换为您的Neo4j密码


# 创建千问模型客户端
def create_qwen_client():
    """
    创建千问模型客户端
    """
    client = OpenAI(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    return client


def call_qwen_model(prompt, model="qwen-plus"):
    """
    调用千问大模型

    Args:
        prompt (str): 输入提示词
        model (str): 模型名称，默认为qwen-plus

    Returns:
        str: 模型回复内容
    """
    client = create_qwen_client()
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
        return "抱歉，无法回答该问题。"


# --- Neo4j连接 ---
def get_neo4j_driver():
    """
    获取Neo4j数据库连接。
    """
    uri = os.environ.get('NEO4J_URI')
    user = os.environ.get('NEO4J_USER')
    password = os.environ.get('NEO4J_PASSWORD')
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        return driver
    except Exception as e:
        print(f"Error connecting to Neo4j: {e}")
        return None


# --- 知识图谱构建 ---
def create_graph(tx, disease, symptoms, drugs, side_effects, tests, surgeries, department, genes):
    """
    在Neo4j中创建知识图谱的节点和关系。
    """
    # 创建疾病节点
    tx.run("MERGE (d:Disease {name: $disease})", disease=disease)

    # 安全地创建症状节点及关系
    if pd.notna(symptoms):
        for symptom in symptoms.split(';') if isinstance(symptoms, str) else [str(symptoms)]:
            if symptom.strip():  # 确保不是空字符串
                tx.run("MERGE (s:Symptom {name: $symptom})", symptom=symptom.strip())
                tx.run("MATCH (d:Disease {name: $disease}), (s:Symptom {name: $symptom}) "
                       "MERGE (d)-[:HAS_SYMPTOM]->(s)", disease=disease, symptom=symptom.strip())

    # 安全地创建药物节点及关系
    if pd.notna(drugs):
        for drug in drugs.split(';') if isinstance(drugs, str) else [str(drugs)]:
            if drug.strip():
                tx.run("MERGE (dr:Drug {name: $drug})", drug=drug.strip())
                tx.run("MATCH (d:Disease {name: $disease}), (dr:Drug {name: $drug}) "
                       "MERGE (d)-[:TREATED_WITH]->(dr)", disease=disease, drug=drug.strip())

                # 安全地创建副作用节点及关系
                if pd.notna(side_effects):
                    for side_effect in side_effects.split(';') if isinstance(side_effects, str) else [
                        str(side_effects)]:
                        if side_effect.strip():
                            tx.run("MERGE (se:SideEffect {name: $side_effect})", side_effect=side_effect.strip())
                            tx.run("MATCH (dr:Drug {name: $drug}), (se:SideEffect {name: $side_effect}) "
                                   "MERGE (dr)-[:HAS_SIDE_EFFECT]->(se)", drug=drug.strip(),
                                   side_effect=side_effect.strip())

    # 安全地创建检查节点及关系
    if pd.notna(tests):
        for test in tests.split(';') if isinstance(tests, str) else [str(tests)]:
            if test.strip():
                tx.run("MERGE (t:Test {name: $test})", test=test.strip())
                tx.run("MATCH (d:Disease {name: $disease}), (t:Test {name: $test}) "
                       "MERGE (d)-[:INDICATES]->(t)", disease=disease, test=test.strip())

    # 安全地创建手术节点及关系
    if pd.notna(surgeries):
        for surgery in surgeries.split(';') if isinstance(surgeries, str) else [str(surgeries)]:
            if surgery.strip():
                tx.run("MERGE (su:Surgery {name: $surgery})", surgery=surgery.strip())
                tx.run("MATCH (d:Disease {name: $disease}), (su:Surgery {name: $surgery}) "
                       "MERGE (d)-[:PERFORMED_FOR]->(su)", disease=disease, surgery=surgery.strip())

    # 创建科室节点及关系
    if pd.notna(department):
        tx.run("MERGE (dep:Department {name: $department})", department=department)
        tx.run("MATCH (d:Disease {name: $disease}), (dep:Department {name: $department}) "
               "MERGE (d)-[:BELONGS_TO]->(dep)", disease=disease, department=department)

    # 安全地创建基因节点及关系
    if pd.notna(genes):
        for gene in genes.split(';') if isinstance(genes, str) else [str(genes)]:
            if gene.strip():
                tx.run("MERGE (g:Gene {name: $gene})", gene=gene.strip())
                tx.run("MATCH (d:Disease {name: $disease}), (g:Gene {name: $gene}) "
                       "MERGE (d)-[:RELATED_TO]->(g)", disease=disease, gene=gene.strip())


def build_knowledge_graph(data_file):
    """
    从CSV文件中读取数据，构建知识图谱。
    """
    driver = get_neo4j_driver()
    if driver is None:
        return

    # 尝试多种编码方式读取CSV文件
    try:
        data = pd.read_csv(data_file, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            data = pd.read_csv(data_file, encoding='gbk')
        except UnicodeDecodeError:
            data = pd.read_csv(data_file, encoding='latin1')

    # 处理NaN值
    data = data.fillna('')  # 将NaN替换为空字符串

    with driver.session() as session:
        for _, row in data.iterrows():
            try:
                session.execute_write(create_graph,
                                      row.get('疾病', ''),
                                      row.get('症状', ''),
                                      row.get('药物', ''),
                                      row.get('副作用', ''),
                                      row.get('检查', ''),
                                      row.get('手术', ''),
                                      row.get('科室', ''),
                                      row.get('基因', ''))
            except Exception as e:
                print(f"Error processing row: {row}\nError: {e}")

    print("医疗知识图谱已构建！")
    driver.close()


# --- 知识图谱查询 ---
def query_knowledge_graph(query, params=None):
    """
    执行Cypher查询。
    """
    driver = get_neo4j_driver()
    if driver is None:
        return []

    with driver.session() as session:
        try:
            results = session.run(query, params)
            return [record for record in results]
        except Exception as e:
            print(f"Error executing query: {query}\nError: {e}")
            return []


# --- 问答系统 ---
def answer_question_with_kg(question):
    """
     结合知识图谱回答问题
    """
    driver = get_neo4j_driver()
    if not driver:
        print("无法连接到Neo4j")
        return "抱歉，知识库连接失败，请稍后再试。"

    # 处理不同类型的查询
    if "症状" in question:
        try:
            disease_name = question.split('的')[0].strip()
            query = """
            MATCH (d:Disease {name: $disease_name})-[:HAS_SYMPTOM]->(s:Symptom)
            RETURN s.name AS symptom
            """
            with driver.session() as session:
                result = session.run(query, disease_name=disease_name)
                symptoms = [record["symptom"] for record in result]
                if symptoms:
                    return f"{disease_name}的症状包括：{', '.join(symptoms)}。"
                else:
                    return f"抱歉，知识库中没有找到{disease_name}的症状信息。"
        except Exception as e:
            print(f"查询出错：{e}")
            return "抱歉，查询出错，请稍后再试。"
    elif "治疗" in question or "怎么治" in question:
        try:
            disease_name = question.split('的')[0].strip()
            query = """
            MATCH (d:Disease {name: $disease_name})-[:TREATED_WITH]->(dr:Drug)
            RETURN dr.name AS drug
            """
            with driver.session() as session:
                result = session.run(query, disease_name=disease_name)
                drugs = [record["drug"] for record in result]
                if drugs:
                    return f"{disease_name}的治疗方法包括使用药物：{', '.join(drugs)}。"
                else:
                    return f"抱歉，知识库中没有找到{disease_name}的治疗信息。"
        except Exception as e:
            print(f"查询出错：{e}")
            return "抱歉，查询出错，请稍后再试。"
    elif "检查" in question:
        try:
            disease_name = question.split('的')[0].strip()
            query = """
            MATCH (d:Disease {name: $disease_name})-[:INDICATES]->(t:Test)
            RETURN t.name AS test
            """
            with driver.session() as session:
                result = session.run(query, disease_name=disease_name)
                tests = [record["test"] for record in result]
                if tests:
                    return f"{disease_name}通常需要做以下检查：{', '.join(tests)}。"
                else:
                    return f"抱歉，知识库中没有找到{disease_name}的检查信息。"
        except Exception as e:
            print(f"查询出错：{e}")
            return "抱歉，查询出错，请稍后再试。"
    else:
        return "抱歉，目前只能回答关于疾病症状、治疗和检查的问题。"


def answer_question(question, model_path="biobert_finetuned_model"):
    """
    结合知识图谱和千问大模型回答问题。
    """
    # 1. 尝试从知识图谱中查找答案
    kg_answer = answer_question_with_kg(question)

    # 如果知识图谱的回答包含"抱歉"，说明知识图谱中没有相关信息
    if "抱歉" in kg_answer or "无法连接" in kg_answer:
        print("知识图谱无法回答此问题，正在使用千问大模型...")
        # 2. 使用千问大模型回答
        qwen_response = call_qwen_model(f"请回答以下医疗相关问题：{question}")
        if qwen_response and qwen_response != "抱歉，无法回答该问题。":
            return f"千问模型回答：{qwen_response}"
        else:
            return "抱歉，知识图谱和AI模型都无法回答该问题。"
    else:
        # 知识图谱成功回答了问题
        return kg_answer


# --- 可视化 ---
def visualize_knowledge_graph(output_file="medical_knowledge_graph.html"):
    """
    可视化知识图谱。
    """
    query = """
    MATCH (n)-[r]->(m)
    RETURN n.name, type(r) as rel_type, m.name
    """
    results = query_knowledge_graph(query)

    net = Network(notebook=True, width="1000px", height="800px")

    for record in results:
        source_name = record['n.name']
        rel_type = record['rel_type']
        target_name = record['m.name']

        # 添加节点
        if source_name not in net.nodes:
            net.add_node(source_name, label=source_name)
        if target_name not in net.nodes:
            net.add_node(target_name, label=target_name)

        # 添加边
        net.add_edge(source_name, target_name, label=rel_type)

    net.show_buttons(filter_=['physics'])
    net.show(output_file)


# --- 主程序 (示例) ---
if __name__ == "__main__":
    # 1. 构建知识图谱
    # data_file = 'medical_data_extended.csv'
    # build_knowledge_graph(data_file)

    # 2. 可视化知识图谱
    # visualize_knowledge_graph()

    # 3. 问答示例
    # question1 = "流感有哪些症状？"
    # answer1 = answer_question(question1)
    # print(f"问题: {question1}\n答案: {answer1}")

    # question2 = "糖尿病应该怎么治疗？"  # 知识图谱中没有直接答案
    # answer2 = answer_question(question2)
    # print(f"问题: {question2}\n答案: {answer2}")

    print("医疗问答系统已启动，输入'结束对话'退出程序")
    while True:
        question = input("\n请输入您的问题: ")
        if question.strip() == "结束对话":
            print("感谢使用，再见！")
            break

        answer = answer_question(question)
        print(f"\n问题: {question}")
        print(f"答案: {answer}")
