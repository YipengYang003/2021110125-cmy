import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

def main():
    # 加载数据
    df = pd.read_csv("data/processed/fraud_dialogues_rewritten.csv")
    
    # 划分训练集和测试集
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # 文本向量化
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_train = vectorizer.fit_transform(train_df['dialogue'])
    X_test = vectorizer.transform(test_df['dialogue'])
    
    # 训练SVM
    svm_model = SVC(kernel='linear', C=1.0, probability=True)
    svm_model.fit(X_train, train_df['label'])
    
    # 评估
    y_pred = svm_model.predict(X_test)
    
    accuracy = accuracy_score(test_df['label'], y_pred)
    precision = precision_score(test_df['label'], y_pred)
    recall = recall_score(test_df['label'], y_pred)
    f1 = f1_score(test_df['label'], y_pred)
    
    # 保存结果
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    import json
    with open('results/original/svm_metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"SVM模型测试准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}, 召回率: {recall:.4f}, F1分数: {f1:.4f}")

if __name__ == "__main__":
    main()