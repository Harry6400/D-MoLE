import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

MODULATION_CLASSES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', '4QAM', '16QAM', '64QAM', 'QPSK', 'WBFM']

# 固定的文本语义锚点
TEXT_ANCHOR = "Classifythemodulationtype"

class RML2016aDataset(Dataset):
    def __init__(self, data_dir, split='train', modalities=['iq', 'constellation', 'spectrogram'], use_text_anchor=True):
        """
        RML2016a数据集加载器
        
        Args:
            data_dir: 数据目录
            split: 数据集分割 ('train' 或 'test')
            modalities: 使用的模态列表，可选值: 'iq', 'constellation', 'spectrogram'
            use_text_anchor: 是否使用固定的文本语义锚点
        """
        self.data_dir = data_dir
        self.split = split
        self.modalities = modalities
        self.use_text_anchor = use_text_anchor
        
        # 加载数据
        self.load_data()
        
        # 定义图像变换
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def load_data(self):
        """加载数据"""
        # 加载IQ信号
        if 'iq' in self.modalities:
            self.iq_data = np.load(os.path.join(self.data_dir, f'X_iq_{self.split}.npy'))
        
        # 加载星座图
        if 'constellation' in self.modalities:
            self.constellation_data = np.load(os.path.join(self.data_dir, f'X_const_{self.split}.npy'))
        
        # 加载时频图
        if 'spectrogram' in self.modalities:
            self.spectrogram_data = np.load(os.path.join(self.data_dir, f'X_spec_{self.split}.npy'))
        
        # 加载标签
        self.labels = np.load(os.path.join(self.data_dir, f'Y_{self.split}.npy'))
        
        # 加载SNR值
        self.snrs = np.load(os.path.join(self.data_dir, f'snrs_{self.split}.npy'))
        
        print(f"Loaded RML2016a {self.split} set: {len(self.labels)} samples")
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        """获取数据项"""
        item = {}
        
        # 添加IQ信号
        if 'iq' in self.modalities:
            iq = self.iq_data[idx]
            # 转换为浮点数并归一化
            iq = iq.astype(np.float32)
            iq = (iq - np.mean(iq)) / np.std(iq)
            item['iq'] = torch.tensor(iq)
        
        # 添加星座图
        if 'constellation' in self.modalities:
            constellation = self.constellation_data[idx]
            constellation = constellation.astype(np.float32)
            item['constellation'] = torch.tensor(constellation)
        
        # 添加时频图
        if 'spectrogram' in self.modalities:
            spectrogram = self.spectrogram_data[idx]
            spectrogram = spectrogram.astype(np.float32)
            item['spectrogram'] = torch.tensor(spectrogram)
        
        # 添加固定的文本语义锚点
        if self.use_text_anchor:
            item['text'] = TEXT_ANCHOR
        
        # 添加标签
        item['label'] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        # 添加SNR值
        item['snr'] = torch.tensor(self.snrs[idx], dtype=torch.float32)
        
        return item

def build_rml2016a_dataset(data_dir, split='train', modalities=['iq', 'constellation', 'spectrogram']):
    """
    构建RML2016a数据集
    
    Args:
        data_dir: 数据目录
        split: 数据集分割 ('train' 或 'test')
        modalities: 使用的模态列表
    
    Returns:
        RML2016aDataset实例
    """
    return RML2016aDataset(data_dir, split, modalities)