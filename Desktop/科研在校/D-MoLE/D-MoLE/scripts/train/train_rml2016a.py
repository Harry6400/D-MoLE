import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoConfig, AdamW, get_scheduler
from internvl.train.dataset_rml2016a import build_rml2016a_dataset
from internvl.train.trainer_rml2016a import RML2016aTrainer
from internvl.dmole.classification_head import MultimodalClassificationHead

class DMoLEForRML2016a(nn.Module):
    def __init__(self, model_name, num_classes, modalities):
        super().__init__()
        # 加载基础模型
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
            self.classification_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(self.hidden_dim // 2, num_classes)
            )
        
        self.modalities = modalities
    
    def forward(self, iq=None, constellation=None, spectrogram=None, label=None):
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
        
        # 计算损失
        loss = None
        if label is not None:
            loss = nn.functional.cross_entropy(logits, label)
        
        return {'logits': logits, 'loss': loss}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', type=str, default='internvl2_5_2b')
    parser.add_argument('--output_dir', type=str, default='output/rml2016a')
    parser.add_argument('--data_dir', type=str, default='data/rml2016a/processed')
    parser.add_argument('--modalities', type=str, default='iq,constellation,spectrogram')
    parser.add_argument('--num_classes', type=int, default=11)
    parser.add_argument('--num_train_epochs', type=int, default=100)
    parser.add_argument('--per_device_train_batch_size', type=int, default=32)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--deepspeed_config', type=str, default='zero_stage3_config_4gpu.json')
    parser.add_argument('--save_strategy', type=str, default='epoch')
    parser.add_argument('--evaluation_strategy', type=str, default='epoch')
    parser.add_argument('--load_best_model_at_end', type=bool, default=True)
    parser.add_argument('--metric_for_best_model', type=str, default='accuracy')
    parser.add_argument('--greater_is_better', type=bool, default=True)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--run_name', type=str, default='rml2016a_training')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 解析模态
    modalities = args.modalities.split(',')
    
    # 创建模型
    model = DMoLEForRML2016a(
        model_name=args.model_name_or_path,
        num_classes=args.num_classes,
        modalities=modalities
    )
    
    # 创建数据集
    train_dataset = build_rml2016a_dataset(
        data_dir=args.data_dir,
        split='train',
        modalities=modalities
    )
    
    eval_dataset = build_rml2016a_dataset(
        data_dir=args.data_dir,
        split='test',
        modalities=modalities
    )
    
    # 创建训练器
    trainer = RML2016aTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    
    # 开始训练
    trainer.train()
    
    # 保存最佳模型
    trainer.save_model(args.output_dir)
    
    print("Training completed successfully!")

if __name__ == '__main__':
    main()