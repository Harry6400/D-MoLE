import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import Trainer
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

from internvl.dist_utils import rank0_print

class RML2016aTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_val_accuracy = 0.0
        self.early_stopping_patience = 10
        self.early_stopping_counter = 0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """计算分类损失"""
        labels = inputs.pop("label")
        
        # 前向传播
        outputs = model(**inputs)
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
        
        # 计算交叉熵损失
        loss = torch.nn.functional.cross_entropy(logits, labels)
        
        return (loss, outputs) if return_outputs else loss
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """评估模型"""
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        
        predictions = []
        labels = []
        total_loss = 0.0
        
        for batch in self.get_eval_dataloader(eval_dataset):
            batch = self._prepare_inputs(batch)
            label = batch.pop("label")
            
            with torch.no_grad():
                outputs = self.model(**batch)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                loss = torch.nn.functional.cross_entropy(logits, label)
                
                total_loss += loss.item()
                pred = torch.argmax(logits, dim=1)
                
                predictions.extend(pred.cpu().numpy())
                labels.extend(label.cpu().numpy())
        
        # 计算指标
        accuracy = accuracy_score(labels, predictions)
        avg_loss = total_loss / len(self.get_eval_dataloader(eval_dataset))
        
        # 保存评估结果
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        
        # 早停机制
        if accuracy > self.best_val_accuracy:
            self.best_val_accuracy = accuracy
            self.early_stopping_counter = 0
        else:
            self.early_stopping_counter += 1
        
        # 生成混淆矩阵
        if accuracy >= 0.8:  # 当准确率超过80%时生成混淆矩阵
            self.generate_confusion_matrix(labels, predictions)
        
        metrics = {
            f"{metric_key_prefix}_loss": avg_loss,
            f"{metric_key_prefix}_accuracy": accuracy
        }
        
        return metrics
    
    def training_step(self, model, inputs):
        """训练步骤"""
        loss = super().training_step(model, inputs)
        
        # 保存训练损失
        self.train_losses.append(loss.item())
        
        return loss
    
    def generate_confusion_matrix(self, labels, predictions):
        """生成混淆矩阵"""
        MODULATION_CLASSES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', '4QAM', '16QAM', '64QAM', 'QPSK', 'WBFM']
        
        cm = confusion_matrix(labels, predictions)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=MODULATION_CLASSES,
                    yticklabels=MODULATION_CLASSES)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix for RML2016a')
        plt.tight_layout()
        
        # 保存混淆矩阵
        os.makedirs('results', exist_ok=True)
        plt.savefig('results/confusion_matrix.png')
        plt.close()
    
    def create_training_plots(self):
        """创建训练和验证曲线"""
        plt.figure(figsize=(12, 5))
        
        # 损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        
        # 准确率曲线
        plt.subplot(1, 2, 2)
        plt.plot(self.val_accuracies, label='Validation Accuracy')
        plt.axhline(y=0.8, color='r', linestyle='--', label='80% Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Validation Accuracy')
        plt.legend()
        
        plt.tight_layout()
        
        # 保存曲线
        os.makedirs('results', exist_ok=True)
        plt.savefig('results/training_curves.png')
        plt.close()
    
    def save_model(self, output_dir=None, _internal_call=False):
        """保存模型"""
        super().save_model(output_dir, _internal_call)
        
        # 创建训练曲线
        self.create_training_plots()
        
        # 保存训练历史
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'best_val_accuracy': self.best_val_accuracy
        }
        
        os.makedirs('results', exist_ok=True)
        np.save('results/training_history.npy', history)
    
    def should_stop_early(self):
        """检查是否应该早停"""
        return self.early_stopping_counter >= self.early_stopping_patience