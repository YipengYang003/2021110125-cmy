import pandas as pd
from sklearn.model_selection import train_test_split
from models.bert_model import BERTModel

def main():
    # 加载数据
    df = pd.read_csv("data/processed/fraud_dialogues_rewritten.csv")
    
    # 划分训练集和测试集
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # 初始化BERT模型
    bert_model = BERTModel()
    
    # 训练模型
    print("开始训练BERT模型...")
    metrics = bert_model.train(train_df, test_df, epochs=5)
    
    # 保存模型
    model_path = "models/bert_model"
    bert_model.model.save_pretrained(model_path)
    bert_model.tokenizer.save_pretrained(model_path)
    
    # 评估模型
    print("\n评估BERT模型...")
    test_metrics = bert_model.evaluate(test_df)
    
    # 保存结果
    results = {
        'train': metrics,
        'test': test_metrics
    }
    
    import json
    with open('results/original/bert_metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"BERT模型训练和评估完成！测试准确率: {test_metrics['accuracy']:.4f}")

if __name__ == "__main__":
    main()