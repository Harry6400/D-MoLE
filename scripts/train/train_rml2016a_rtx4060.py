import os
import sys

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoConfig, get_cosine_schedule_with_warmup
from torch.optim import AdamW
from internvl.train.dataset_rml2016a import build_rml2016a_dataset
from internvl.dmole.classification_head import MultimodalClassificationHead
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

class DMoLEForRML2016a(nn.Module):
    def __init__(self, model_name, num_classes, modalities):
        super().__init__()
        # 加载基础模型
        self.base_model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        
        # 获取模型隐藏层维度
        if hasattr(self.base_model.config, 'hidden_size'):
            self.hidden_dim = self.base_model.config.hidden_size
        elif hasattr(self.base_model.config, 'text_config') and hasattr(self.base_model.config.text_config, 'hidden_size'):
            self.hidden_dim = self.base_model.config.text_config.hidden_size
        elif hasattr(self.base_model.config, 'vision_config') and hasattr(self.base_model.config.vision_config, 'hidden_size'):
            self.hidden_dim = self.base_model.config.vision_config.hidden_size
        else:
            # 设置一个默认值，根据InternVL2-2B模型的实际情况
            self.hidden_dim = 2048  # InternVL2-2B的隐藏层维度
        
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
                # 为InternVL2-2B模型准备参数
                image_flags = torch.ones(image_input.shape[0], dtype=torch.long, device=image_input.device)
                
                # 为模型提供默认的文本输入
                # 创建一个空的输入序列，包含[CLS] token
                batch_size = image_input.shape[0]
                input_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=image_input.device)
                
                # 使用基础模型提取图像特征
                outputs = self.base_model(
                    pixel_values=image_input, 
                    image_flags=image_flags,
                    input_ids=input_ids
                )
                
                # 尝试从不同属性获取特征
                if hasattr(outputs, 'last_hidden_state'):
                    image_features = outputs.last_hidden_state
                elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                    image_features = outputs.hidden_states[-1]
                elif hasattr(outputs, 'logits'):
                    # 如果只有logits，使用logits作为特征
                    image_features = outputs.logits
                else:
                    # 打印输出结构以便调试
                    print(f"模型输出类型: {type(outputs)}")
                    print(f"模型输出属性: {dir(outputs)}")
                    raise ValueError("无法从模型输出中获取特征")
        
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

def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch in pbar:
        # 将数据移到设备
        iq = batch['iq'].to(device) if 'iq' in batch else None
        constellation = batch['constellation'].to(device) if 'constellation' in batch else None
        spectrogram = batch['spectrogram'].to(device) if 'spectrogram' in batch else None
        labels = batch['label'].to(device)
        
        # 前向传播
        outputs = model(iq=iq, constellation=constellation, spectrogram=spectrogram, label=labels)
        loss = outputs['loss']
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        # 记录损失
        total_loss += loss.item()
        
        # 记录预测
        preds = torch.argmax(outputs['logits'], dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # 更新进度条
        pbar.set_postfix({'loss': loss.item(), 'lr': scheduler.get_last_lr()[0]})
    
    # 计算准确率
    accuracy = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / len(dataloader)
    
    return avg_loss, accuracy

def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            # 将数据移到设备
            iq = batch['iq'].to(device) if 'iq' in batch else None
            constellation = batch['constellation'].to(device) if 'constellation' in batch else None
            spectrogram = batch['spectrogram'].to(device) if 'spectrogram' in batch else None
            labels = batch['label'].to(device)
            
            # 前向传播
            outputs = model(iq=iq, constellation=constellation, spectrogram=spectrogram, label=labels)
            loss = outputs['loss']
            
            # 记录损失
            total_loss += loss.item()
            
            # 记录预测
            preds = torch.argmax(outputs['logits'], dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算准确率
    accuracy = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / len(dataloader)
    
    return avg_loss, accuracy, all_preds, all_labels

def plot_training_curves(train_losses, val_losses, val_accuracies, output_dir):
    """绘制训练曲线"""
    plt.figure(figsize=(12, 4))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Val Accuracy', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()

def main():
    # 参数设置（针对RTX 4060优化）
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', type=str, default='pretrained/InternVL2-2B')
    parser.add_argument('--output_dir', type=str, default='output/rml2016a_rtx4060')
    parser.add_argument('--data_dir', type=str, default='data/rml2016a/processed')
    parser.add_argument('--modalities', type=str, default='iq,constellation,spectrogram')
    parser.add_argument('--num_classes', type=int, default=11)
    parser.add_argument('--num_train_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)  # RTX 4060显存较小，使用较小的batch size
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--early_stopping_patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 解析模态
    modalities = args.modalities.split(',')
    print(f"Using modalities: {modalities}")
    
    # 设置设备（RTX 4060）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # 加载数据集
    print("Loading datasets...")
    train_dataset = build_rml2016a_dataset(args.data_dir, split='train', modalities=modalities)
    val_dataset = build_rml2016a_dataset(args.data_dir, split='test', modalities=modalities)
    
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # 创建模型
    print("Creating model...")
    model = DMoLEForRML2016a(args.model_name_or_path, args.num_classes, modalities)
    model = model.to(device)
    
    # 计算总训练步数
    total_steps = len(train_dataloader) * args.num_train_epochs
    warmup_steps = len(train_dataloader) * args.warmup_epochs
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # 学习率调度器（余弦退火）
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # 早停机制
    best_val_accuracy = 0.0
    early_stopping_counter = 0
    
    # 记录训练历史
    train_losses = []
    val_losses = []
    val_accuracies = []
    
    # 训练循环
    print("Starting training...")
    for epoch in range(args.num_train_epochs):
        # 训练
        train_loss, train_acc = train_epoch(model, train_dataloader, optimizer, scheduler, device, epoch)
        
        # 验证
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_dataloader, device)
        
        # 记录
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
              f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            early_stopping_counter = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pt'))
            print(f"New best model saved with accuracy: {best_val_accuracy:.4f}")
        else:
            early_stopping_counter += 1
            print(f"Early stopping counter: {early_stopping_counter}/{args.early_stopping_patience}")
        
        # 早停检查
        if early_stopping_counter >= args.early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break
    
    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, val_accuracies, args.output_dir)
    
    # 加载最佳模型并生成混淆矩阵
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model.pt')))
    _, _, best_preds, best_labels = evaluate(model, val_dataloader, device)
    
    class_names = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
    plot_confusion_matrix(best_labels, best_preds, class_names, args.output_dir)
    
    print(f"Training completed! Best validation accuracy: {best_val_accuracy:.4f}")
    print(f"Results saved to: {args.output_dir}")

if __name__ == '__main__':
    print('Starting script...')
    try:
        main()
    except Exception as e:
        print('Error occurred:', e)
        import traceback
        traceback.print_exc()
