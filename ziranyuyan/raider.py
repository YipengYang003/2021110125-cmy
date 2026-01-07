import torch
import numpy as np
import pandas as pd
from transformers import BertTokenizer, BertModel
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
import re

class Raidar:
    def __init__(self, model_name='bert-base-uncased', device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        初始化Raidar对抗样本生成器
        :param model_name: BERT模型名称
        :param device: 运行设备
        """
        self.device = device
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.bert_model = BertModel.from_pretrained(model_name).to(device)
        self.bert_model.eval()
        
        # 加载spaCy模型用于词性标注
        self.nlp = spacy.load("en_core_web_sm")
        
        # 欺诈专业术语同义词库
        self.fraud_synonyms = {
            "验证码": ["验证信息", "验证代码", "验证码信息"],
            "转账": ["资金转移", "资金调拨", "转账操作"],
            "账户异常": ["账户异常情况", "账户异常状态", "账户问题"],
            "紧急": ["紧急情况", "紧急处理", "紧急需要"],
            "马上": ["立即", "马上处理", "马上进行"],
            "急需": ["急需处理", "急需解决", "急需资金"]
        }
        
        # 欺诈对话自然语言表达库
        self.fraud_expressions = [
            "我们发现您的账户有异常情况",
            "需要您立即确认身份信息",
            "为了确保账户安全，需要您提供",
            "您需要马上处理这个问题",
            "我们紧急需要您的帮助",
            "您儿子在学校发生了一些意外情况"
        ]
        
        self.similarity_threshold = 0.85
        self.fluency_threshold = 0.9

    def _get_gradient(self, text):
        """计算输入文本的梯度，识别关键信息"""
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        inputs.requires_grad = True
        outputs = self.bert_model(**inputs)
        last_hidden_states = outputs.last_hidden_state
        # 计算梯度
        last_hidden_states.sum().backward()
        gradients = inputs.grad.data
        # 取绝对值并归一化
        gradients = torch.abs(gradients).mean(dim=-1)
        # 获取梯度较大的词
        token_ids = inputs["input_ids"][0].cpu().numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        return [(token, grad) for token, grad in zip(tokens, gradients[0].cpu().numpy()) if token != '[PAD]' and token != '[CLS]' and token != '[SEP]']

    def _get_candidate_replacements(self, word):
        """获取候选替换词"""
        # 优先使用欺诈专业术语同义词库
        if word in self.fraud_synonyms:
            return self.fraud_synonyms[word]
        
        # 其次使用同义词库
        synonyms = []
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonyms.append(lemma.name())
        # 去重并过滤
        synonyms = list(set([s.replace('_', ' ') for s in synonyms if s != word]))
        return synonyms[:3]  # 取前3个候选

    def _calculate_semantic_similarity(self, original, rewritten):
        """计算语义相似度"""
        # 简单实现：使用BERT嵌入计算余弦相似度
        inputs_orig = self.tokenizer(original, return_tensors="pt", padding=True, truncation=True).to(self.device)
        inputs_rew = self.tokenizer(rewritten, return_tensors="pt", padding=True, truncation=True).to(self.device)
        
        with torch.no_grad():
            outputs_orig = self.bert_model(**inputs_orig)
            outputs_rew = self.bert_model(**inputs_rew)
        
        embedding_orig = outputs_orig.last_hidden_state.mean(dim=1).cpu().numpy()
        embedding_rew = outputs_rew.last_hidden_state.mean(dim=1).cpu().numpy()
        
        similarity = cosine_similarity(embedding_orig, embedding_rew)[0][0]
        return similarity

    def _calculate_fluency(self, text):
        """计算语言流畅度"""
        # 简单实现：使用TF-IDF计算文本与欺诈表达库的相似度
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(self.fraud_expressions + [text])
        # 计算新文本与欺诈表达库的相似度
        similarity_scores = cosine_similarity(X[-1], X[:-1])
        return np.mean(similarity_scores[0])

    def generate_adversarial_sample(self, dialogue, label=1):
        """
        生成对抗样本
        :param dialogue: 原始对话文本
        :param label: 标签(1=欺诈, 0=正常)
        :return: 改写后的对话
        """
        # 1. 识别关键信息
        key_info = self._get_gradient(dialogue)
        
        # 2. 生成候选替换
        rewritten_dialogue = dialogue
        for token, grad in key_info:
            if grad > 0.5:  # 阈值
                # 仅对欺诈类关键词进行替换
                if token in self.fraud_synonyms or token in ["紧急", "马上", "急需"]:
                    candidates = self._get_candidate_replacements(token)
                    # 选择最佳候选
                    best_candidate = token
                    best_similarity = 0
                    for candidate in candidates:
                        # 生成临时改写
                        temp_rewritten = rewritten_dialogue.replace(token, candidate, 1)
                        # 计算语义相似度
                        similarity = self._calculate_semantic_similarity(dialogue, temp_rewritten)
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_candidate = candidate
                    
                    # 应用最佳替换
                    rewritten_dialogue = rewritten_dialogue.replace(token, best_candidate, 1)
        
        # 3. 应用双重约束
        semantic_sim = self._calculate_semantic_similarity(dialogue, rewritten_dialogue)
        fluency = self._calculate_fluency(rewritten_dialogue)
        
        # 如果不满足约束，返回原始对话
        if semantic_sim < self.similarity_threshold or fluency < self.fluency_threshold:
            return dialogue
        
        return rewritten_dialogue

    def generate_adversarial_dataset(self, input_csv, output_csv):
        """
        生成对抗样本数据集
        :param input_csv: 输入CSV文件路径
        :param output_csv: 输出CSV文件路径
        """
        df = pd.read_csv(input_csv)
        rewritten_dialogues = []
        
        for idx, row in df.iterrows():
            if row['label'] == 1:  # 仅对欺诈对话进行改写
                rewritten = self.generate_adversarial_sample(row['dialogue'])
                rewritten_dialogues.append(rewritten)
            else:
                rewritten_dialogues.append(row['dialogue'])
        
        # 保存结果
        df['rewritten_dialogue'] = rewritten_dialogues
        df.to_csv(output_csv, index=False)
        print(f"对抗样本数据集已保存至 {output_csv}")