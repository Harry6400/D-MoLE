# Windows环境使用说明

## 文件说明

### 批处理文件（.bat）
这些文件替代了原来的Linux .sh文件，用于Windows环境：

1. **run_all.bat** - 主运行脚本（推荐使用）
   - 提供菜单界面，可以选择执行不同操作
   - 支持一键执行完整流程

2. **scripts/preprocess/preprocess_rml2016a.bat**
   - 数据预处理脚本
   - 生成h5py文件和预处理数据

3. **scripts/preprocess/visualize_spectrograms.bat**
   - 可视化时频谱图脚本
   - 生成11种调制方式的时频谱图

4. **scripts/train/train_rml2016a.bat**
   - 模型训练脚本
   - 使用DeepSpeed进行分布式训练

5. **scripts/eval/evaluate_rml2016a.bat**
   - 模型评估脚本
   - 生成混淆矩阵和评估报告

## 使用方法

### 方法1：使用主脚本（推荐）

1. 双击 `run_all.bat`
2. 选择要执行的操作：
   - 1: 数据预处理
   - 2: 可视化时频谱图
   - 3: 训练模型
   - 4: 评估模型
   - 5: 完整流程（预处理 + 训练 + 评估）
   - 6: 退出

### 方法2：单独运行各个脚本

#### 数据预处理
```cmd
双击 scripts\preprocess\preprocess_rml2016a.bat
```

#### 可视化时频谱图
```cmd
双击 scripts\preprocess\visualize_spectrograms.bat
```

#### 训练模型
```cmd
双击 scripts\train\train_rml2016a.bat
```

#### 评估模型
```cmd
双击 scripts\eval\evaluate_rml2016a.bat
```

### 方法3：在命令行中运行

打开命令提示符（CMD）或PowerShell，进入项目目录：

```cmd
cd C:\Users\Harry64\Desktop\科研在校\D-MoLE\D-MoLE
```

然后运行对应的脚本：

```cmd
# 数据预处理
scripts\preprocess\preprocess_rml2016a.bat

# 可视化
scripts\preprocess\visualize_spectrograms.bat

# 训练
scripts\train\train_rml2016a.bat

# 评估
scripts\eval\evaluate_rml2016a.bat
```

## 配置说明

### 训练参数修改

编辑 `scripts/train/train_rml2016a.bat` 文件，修改以下参数：

```batch
set MODEL_NAME=internvl2_5_2b        # 模型名称
set BATCH_SIZE=32                     # 批量大小
set LEARNING_RATE=1e-4                # 学习率
set EPOCHS=100                        # 训练轮数
```

### GPU配置

修改 `scripts/train/train_rml2016a.bat` 中的GPU数量：

```batch
deepspeed --num_gpus 4 --master_port 29500 scripts\train\train_rml2016a.py
```

将 `4` 改为您实际的GPU数量（例如：4表示使用4张GPU）

## 输出文件说明

### 数据预处理输出
- `data/rml2016a/rml2016a_snr_gt_0.h5` - h5py中间文件
- `data/rml2016a/processed/` - 预处理数据目录

### 可视化输出
- `visualize_data/` - 时频谱图图像目录

### 训练输出
- `output/rml2016a_internvl2_5_2b/` - 训练输出目录
  - 模型检查点
  - 训练日志
  - 损失曲线和准确率曲线

### 评估输出
- `output/rml2016a_internvl2_5_2b/evaluation/` - 评估结果目录
  - 混淆矩阵图
  - 分类报告
  - SNR准确率分析

## 常见问题

### 1. Python环境问题
确保已安装Python和必要的依赖：
```cmd
pip install -r requirements.txt
```

### 2. DeepSpeed安装
在Windows上安装DeepSpeed：
```cmd
pip install deepspeed
```

### 3. GPU驱动问题
确保已安装NVIDIA显卡驱动和CUDA工具包

### 4. 权限问题
如果遇到权限问题，请以管理员身份运行命令提示符

## 服务器部署

当迁移到Windows服务器时：

1. 将整个项目文件夹复制到服务器
2. 确保服务器上安装了相同的Python环境
3. 根据服务器的GPU配置修改训练脚本中的GPU数量
4. 使用相同的方式运行脚本

## 注意事项

1. 首次运行前，确保已安装所有依赖
2. 训练过程需要较长时间，请耐心等待
3. 定期检查输出目录，确保训练正常进行
4. 如遇错误，请查看错误信息并相应调整参数

## 技术支持

如遇到问题，请检查：
1. Python版本是否正确
2. 依赖包是否完整安装
3. 数据文件是否存在
4. GPU驱动是否正常
5. 磁盘空间是否充足