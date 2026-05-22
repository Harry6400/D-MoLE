import os
import sys
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from internvl.train.dataset_rml2016a import build_rml2016a_dataset
from internvl.dmole.classification_head import MultimodalClassificationHead
from scripts.eval.generate_confusion_matrix import generate_confusion_matrix, generate_snr_analysis

class DMoLEForRML2016a(torch.nn.Module):
    def __init__(self, model_name, num_classes, modalities):
        super().__init__()
        # 加载基础模型
        from transformers import AutoModel
        self.base_model = AutoModel.from_pretrained(model_name)
        
        # 获取模型隐藏层维度
        self.hidden_dim = self.base_model.config.hidden_size
        
        # 定义分类头
        if 'iq' in modalities and ('constellation' in modalities or 'spectrogram' in modalities):
            # 多模态分类头
            self.classification_head = MultimodalClassificationHead(
                iq_input_dim=1024,  # IQ信号特征维度
                image_input_dim=self.hidden_dim,  # 图像特征维度
                num_classes=num_classes
            )
        else:
            # 单模态分类头
            self.classification_head = torch.nn.Sequential(
                torch.nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.5),
                torch.nn.Linear(self.hidden_dim // 2, num_classes)
            )
        
        self.modalities = modalities
    
    def forward(self, iq=None, constellation=None, spectrogram=None):
        # 处理IQ信号
        iq_features = None
        if 'iq' in self.modalities and iq is not None:
            # IQ信号特征提取
            iq = iq.view(iq.size(0), -1)  # 展平IQ信号
            iq_features = iq
        
        # 处理图像特征
        image_features = None
        if ('constellation' in self.modalities or 'spectrogram' in self.modalities):
            # 合并星座图和时频图
            if 'constellation' in self.modalities and constellation is not None:
                image_input = constellation
            elif 'spectrogram' in self.modalities and spectrogram is not None:
                image_input = spectrogram
            else:
                image_input = None
            
            if image_input is not None:
                # 使用基础模型提取图像特征
                outputs = self.base_model(pixel_values=image_input)
                image_features = outputs.last_hidden_state
        
        # 计算分类logits
        if 'iq' in self.modalities and ('constellation' in self.modalities or 'spectrogram' in self.modalities):
            logits = self.classification_head(iq_features=iq_features, image_features=image_features)
        else:
            # 单模态情况
            if 'iq' in self.modalities:
                features = iq_features
            else:
                features = image_features
            logits = self.classification_head(features)
        
        return logits

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_dir', type=str, default='data/rml2016a/processed')
    parser.add_argument('--modalities', type=str, default='iq,constellation,spectrogram')
    parser.add_argument('--num_classes', type=int, default=11)
    return parser.parse_args()

def evaluate_model(model, dataloader, device):
    model.eval()
    predictions = []
    labels = []
    snrs = []
    
    with torch.no_grad():
        for batch in dataloader:
            # 准备输入
            batch_inputs = {}
            if 'iq' in model.modalities:
                batch_inputs['iq'] = batch['iq'].to(device)
            if 'constellation' in model.modalities:
                batch_inputs['constellation'] = batch['constellation'].to(device)
            if 'spectrogram' in model.modalities:
                batch_inputs['spectrogram'] = batch['spectrogram'].to(device)
            
            # 前向传播
            logits = model(**batch_inputs)
            pred = torch.argmax(logits, dim=1)
            
            # 收集结果
            predictions.extend(pred.cpu().numpy())
            labels.extend(batch['label'].cpu().numpy())
            snrs.extend(batch['snr'].cpu().numpy())
    
    return np.array(labels), np.array(predictions), np.array(snrs)

def main():
    args = parse_args()
    
    # 解析模态
    modalities = args.modalities.split(',')
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = DMoLEForRML2016a(
        model_name=args.model_path,
        num_classes=args.num_classes,
        modalities=modalities
    )
    
    # 加载模型权重
    model.load_state_dict(torch.load(os.path.join(args.model_path, 'pytorch_model.bin')))
    model.to(device)
    
    # 创建测试数据集
    test_dataset = build_rml2016a_dataset(
        data_dir=args.data_dir,
        split='test',
        modalities=modalities
    )
    
    # 创建数据加载器
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )
    
    # 评估模型
    print("Evaluating model...")
    labels, predictions, snrs = evaluate_model(model, test_dataloader, device)
    
    # 计算准确率
    accuracy = np.mean(labels == predictions)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # 生成混淆矩阵
    generate_confusion_matrix(labels, predictions)
    
    # 生成SNR分析
    generate_snr_analysis(labels, predictions, snrs)
    
    # 保存预测结果
    os.makedirs('results', exist_ok=True)
    np.save('results/predictions.npy', predictions)
    np.save('results/labels.npy', labels)
    np.save('results/snrs.npy', snrs)
    
    print("Evaluation completed successfully!")

if __name__ == '__main__':
    main()