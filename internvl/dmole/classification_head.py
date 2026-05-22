import torch
import torch.nn as nn

class ClassificationHead(nn.Module):
    """分类头模块，用于IQ信号调制识别"""
    def __init__(self, input_dim, num_classes):
        """
        初始化分类头
        
        Args:
            input_dim: 输入特征维度
            num_classes: 分类类别数
        """
        super().__init__()
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(input_dim // 4, num_classes)
        )
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入特征
        
        Returns:
            分类logits
        """
        # 取CLS token的特征或平均池化
        if x.dim() == 3:
            # 如果是序列特征，取第一个token (CLS token)或平均池化
            x = x.mean(dim=1)  # 平均池化
        
        # 分类
        logits = self.classifier(x)
        return logits

class MultimodalClassificationHead(nn.Module):
    """多模态分类头，融合IQ信号和特征图"""
    def __init__(self, iq_input_dim, image_input_dim, num_classes):
        """
        初始化多模态分类头
        
        Args:
            iq_input_dim: IQ信号输入维度
            image_input_dim: 图像输入维度
            num_classes: 分类类别数
        """
        super().__init__()
        
        # IQ信号处理
        self.iq_proj = nn.Linear(iq_input_dim, 256)
        
        # 图像特征处理
        self.image_proj = nn.Linear(image_input_dim, 256)
        
        # 融合分类
        self.fusion_classifier = nn.Sequential(
            nn.Linear(256 + 256, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, iq_features=None, image_features=None):
        """
        前向传播
        
        Args:
            iq_features: IQ信号特征
            image_features: 图像特征
        
        Returns:
            分类logits
        """
        features = []
        
        # 处理IQ信号特征
        if iq_features is not None:
            if iq_features.dim() == 3:
                iq_features = iq_features.mean(dim=1)
            iq_proj = self.iq_proj(iq_features)
            features.append(iq_proj)
        
        # 处理图像特征
        if image_features is not None:
            if image_features.dim() == 3:
                image_features = image_features.mean(dim=1)
            image_proj = self.image_proj(image_features)
            features.append(image_proj)
        
        # 融合特征
        fused_features = torch.cat(features, dim=1)
        logits = self.fusion_classifier(fused_features)
        
        return logits