import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, classification_report

MODULATION_CLASSES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', '4QAM', '16QAM', '64QAM', 'QPSK', 'WBFM']

def generate_confusion_matrix(labels, predictions, output_dir='results'):
    """
    生成混淆矩阵和分类报告
    
    Args:
        labels: 真实标签
        predictions: 预测标签
        output_dir: 输出目录
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成混淆矩阵
    cm = confusion_matrix(labels, predictions)
    
    # 绘制混淆矩阵
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=MODULATION_CLASSES,
                yticklabels=MODULATION_CLASSES)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Confusion Matrix for RML2016a', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # 保存混淆矩阵
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # 生成分类报告
    report = classification_report(labels, predictions, target_names=MODULATION_CLASSES)
    
    # 保存分类报告
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)
    
    print("混淆矩阵和分类报告已生成并保存到:", output_dir)
    print("\n分类报告:")
    print(report)

def generate_snr_analysis(labels, predictions, snrs, output_dir='results'):
    """
    生成不同SNR下的准确率分析
    
    Args:
        labels: 真实标签
        predictions: 预测标签
        snrs: SNR值
        output_dir: 输出目录
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有唯一的SNR值
    unique_snrs = np.unique(snrs)
    snr_accuracies = []
    
    for snr in unique_snrs:
        # 筛选当前SNR的样本
        mask = snrs == snr
        snr_labels = labels[mask]
        snr_predictions = predictions[mask]
        
        # 计算准确率
        accuracy = np.mean(snr_labels == snr_predictions)
        snr_accuracies.append(accuracy)
        
        print(f"SNR={snr}dB: {accuracy:.4f}")
    
    # 绘制SNR准确率曲线
    plt.figure(figsize=(10, 6))
    plt.plot(unique_snrs, snr_accuracies, marker='o', linestyle='-', color='b')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs SNR for RML2016a')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # 保存SNR准确率曲线
    plt.savefig(os.path.join(output_dir, 'snr_accuracy.png'), dpi=300)
    plt.close()
    
    # 保存SNR准确率数据
    snr_data = np.column_stack((unique_snrs, snr_accuracies))
    np.savetxt(os.path.join(output_dir, 'snr_accuracy.txt'), snr_data, fmt='%.2f', header='SNR (dB)\tAccuracy')
    
    print("\nSNR准确率分析已生成并保存到:", output_dir)

if __name__ == '__main__':
    # 示例用法
    # 假设我们有以下数据
    # labels = np.load('data/rml2016a/processed/Y_test.npy')
    # predictions = np.load('results/predictions.npy')
    # snrs = np.load('data/rml2016a/processed/snrs_test.npy')
    # 
    # generate_confusion_matrix(labels, predictions)
    # generate_snr_analysis(labels, predictions, snrs)
    pass