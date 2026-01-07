import os
from rewriter.raider import Raidar

def main():
    # 配置
    input_path = "data/raw/customer_fraud_dialogues.csv"
    output_path = "data/processed/fraud_dialogues_rewritten.csv"
    
    # 创建目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 初始化Raidar
    raidar = Raidar()
    
    # 生成对抗样本
    raidar.generate_adversarial_dataset(input_path, output_path)
    
    print("对抗样本生成完成！")
    print(f"原始数据集: {input_path}")
    print(f"改写后数据集: {output_path}")

if __name__ == "__main__":
    main()