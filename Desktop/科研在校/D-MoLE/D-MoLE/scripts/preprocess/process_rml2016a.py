import numpy as np
import os
import pickle
import h5py
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.model_selection import train_test_split

# 调制方式映射 - 从数据集中自动提取
MODULATION_CLASSES = []

class RML2016aProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.data = None
        self.labels = None
        self.snrs = None
        
    def load_data(self):
        """加载RML2016a数据集"""
        with open(self.data_path, 'rb') as f:
            data_dict = pickle.load(f, encoding='latin1')
        
        # 从数据集中提取所有唯一的调制方式
        global MODULATION_CLASSES
        MODULATION_CLASSES = list(set([mod for mod, _ in data_dict.keys()]))
        MODULATION_CLASSES.sort()  # 排序以保持一致性
        
        X = []
        Y = []
        snrs = []
        
        for mod, snr in data_dict.keys():
            X.append(data_dict[(mod, snr)])
            Y.append([MODULATION_CLASSES.index(mod)] * len(data_dict[(mod, snr)]))
            snrs.append([snr] * len(data_dict[(mod, snr)]))
        
        self.data = np.vstack(X)
        self.labels = np.hstack(Y)
        self.snrs = np.hstack(snrs)
        
        print(f"Loaded RML2016a dataset: {self.data.shape[0]} samples")
        print(f"Modulation classes: {len(MODULATION_CLASSES)}")
        print(f"Classes: {MODULATION_CLASSES}")
        return self.data, self.labels, self.snrs
    
    def generate_constellation(self, iq_signal, size=32):
        """生成星座图"""
        # 取前256个样本点
        iq_signal = iq_signal[:256]
        
        # 归一化
        iq_signal = iq_signal / np.max(np.abs(iq_signal))
        
        # 创建星座图
        constellation = np.zeros((size, size))
        x = np.int32((iq_signal[:, 0] + 1) * size / 2)
        y = np.int32((iq_signal[:, 1] + 1) * size / 2)
        
        # 确保坐标在有效范围内
        x = np.clip(x, 0, size-1)
        y = np.clip(y, 0, size-1)
        
        for i, j in zip(x, y):
            constellation[j, i] += 1
        
        # 归一化到0-1
        constellation = constellation / np.max(constellation)
        
        # 扩展为3通道（灰度图转RGB）
        constellation = np.stack([constellation, constellation, constellation], axis=0)
        
        return constellation
    
    def generate_spectrogram(self, iq_signal, size=32):
        """生成时频图"""
        # 计算信号长度
        signal_length = iq_signal.shape[0]
        
        # 计算信号强度
        signal_power = np.abs(iq_signal[:, 0] + 1j * iq_signal[:, 1])
        
        # 计算频谱图，根据信号长度调整参数
        nperseg = min(32, signal_length // 2)
        noverlap = nperseg // 2
        
        if nperseg > 1:
            f, t, Sxx = signal.spectrogram(signal_power, fs=1000, nperseg=nperseg, noverlap=noverlap)
            
            # 调整大小
            Sxx = np.log1p(Sxx)  # 取对数增强对比度
            Sxx = (Sxx - np.min(Sxx)) / (np.max(Sxx) - np.min(Sxx))  # 归一化
            
            # 调整到指定大小
            spectrogram = np.resize(Sxx, (size, size))
        else:
            # 如果信号太短，生成一个默认的时频图
            spectrogram = np.zeros((size, size))
        
        # 扩展为3通道
        spectrogram = np.stack([spectrogram, spectrogram, spectrogram], axis=0)
        
        return spectrogram
    
    def preprocess_data(self, output_dir, max_samples=1000):
        """预处理数据并保存"""
        if self.data is None:
            self.load_data()
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")
        
        # 限制处理的数据量
        num_samples = min(max_samples, len(self.data))
        print(f"Processing {num_samples} samples out of {len(self.data)}")
        
        # 生成特征并保存
        X_iq = []
        X_constellation = []
        X_spectrogram = []
        Y = []
        snrs = []
        
        for i in range(num_samples):
            iq_signal = self.data[i]
            label = self.labels[i]
            snr = self.snrs[i]
            
            # 保存IQ信号
            X_iq.append(iq_signal)
            
            # 生成并保存星座图
            constellation = self.generate_constellation(iq_signal)
            X_constellation.append(constellation)
            
            # 生成并保存时频图
            spectrogram = self.generate_spectrogram(iq_signal)
            X_spectrogram.append(spectrogram)
            
            Y.append(label)
            snrs.append(snr)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{num_samples} samples")
        
        # 转换为numpy数组
        print("Converting to numpy arrays...")
        X_iq = np.array(X_iq)
        X_constellation = np.array(X_constellation)
        X_spectrogram = np.array(X_spectrogram)
        Y = np.array(Y)
        snrs = np.array(snrs)
        
        print(f"Data shapes:")
        print(f"X_iq: {X_iq.shape}")
        print(f"X_constellation: {X_constellation.shape}")
        print(f"X_spectrogram: {X_spectrogram.shape}")
        print(f"Y: {Y.shape}")
        print(f"snrs: {snrs.shape}")
        
        # 划分训练集和测试集
        print("Splitting into train and test sets...")
        X_iq_train, X_iq_test, X_const_train, X_const_test, X_spec_train, X_spec_test, Y_train, Y_test, snrs_train, snrs_test = train_test_split(
            X_iq, X_constellation, X_spectrogram, Y, snrs, test_size=0.2, random_state=42
        )
        
        print(f"Train samples: {len(Y_train)}, Test samples: {len(Y_test)}")
        
        # 保存数据
        print("Saving data...")
        np.save(os.path.join(output_dir, 'X_iq_train.npy'), X_iq_train)
        np.save(os.path.join(output_dir, 'X_iq_test.npy'), X_iq_test)
        np.save(os.path.join(output_dir, 'X_const_train.npy'), X_const_train)
        np.save(os.path.join(output_dir, 'X_const_test.npy'), X_const_test)
        np.save(os.path.join(output_dir, 'X_spec_train.npy'), X_spec_train)
        np.save(os.path.join(output_dir, 'X_spec_test.npy'), X_spec_test)
        np.save(os.path.join(output_dir, 'Y_train.npy'), Y_train)
        np.save(os.path.join(output_dir, 'Y_test.npy'), Y_test)
        np.save(os.path.join(output_dir, 'snrs_train.npy'), snrs_train)
        np.save(os.path.join(output_dir, 'snrs_test.npy'), snrs_test)
        
        print(f"Preprocessing completed. Data saved to {output_dir}")
        print(f"Train samples: {len(Y_train)}, Test samples: {len(Y_test)}")
    
    def generate_h5py_file(self, h5py_path):
        """生成h5py中间文件，只处理SNR>0的数据，每组取100个样本"""
        print(f"Generating h5py file: {h5py_path}")
        
        # 加载原始数据
        with open(self.data_path, 'rb') as f:
            data_dict = pickle.load(f, encoding='latin1')
        
        # 从数据集中提取所有唯一的调制方式
        global MODULATION_CLASSES
        MODULATION_CLASSES = list(set([mod for mod, _ in data_dict.keys()]))
        MODULATION_CLASSES.sort()
        
        # 创建h5py文件
        with h5py.File(h5py_path, 'w') as hf:
            # 存储调制方式列表
            hf.create_dataset('modulation_classes', data=[mod.encode('utf-8') for mod in MODULATION_CLASSES])
            
            # 存储数据
            group = hf.create_group('data')
            
            total_samples = 0
            for mod in MODULATION_CLASSES:
                mod_group = group.create_group(mod)
                
                # 收集该调制方式的所有SNR>0的数据
                snr_data = {}
                for (m, snr), samples in data_dict.items():
                    if m == mod and snr > 0:
                        # 只取前100个样本
                        snr_data[snr] = samples[:100]
                
                # 存储每个SNR的数据
                for snr, samples in snr_data.items():
                    snr_group = mod_group.create_group(f'snr_{snr}')
                    snr_group.create_dataset('iq', data=samples)
                    total_samples += len(samples)
                    print(f"Added {len(samples)} samples for {mod} at SNR={snr}")
        
        print(f"h5py file generated successfully: {h5py_path}")
        print(f"Total samples: {total_samples}")
        return h5py_path

if __name__ == '__main__':
    import traceback
    # 数据路径
    data_path = 'data/rml2016a/RML2016.10a_dict.pkl'
    output_dir = 'data/rml2016a/processed'
    h5py_path = 'data/rml2016a/rml2016a_snr_gt_0.h5'
    
    print(f"Starting preprocessing...")
    print(f"Data path: {data_path}")
    print(f"Output directory: {output_dir}")
    print(f"h5py file path: {h5py_path}")
    
    try:
        # 处理数据
        processor = RML2016aProcessor(data_path)
        
        # 生成h5py中间文件
        print("\nGenerating h5py file...")
        processor.generate_h5py_file(h5py_path)
        
        # 生成预处理数据
        print("\nGenerating processed data...")
        processor.preprocess_data(output_dir)
        
        print("Preprocessing completed successfully!")
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        traceback.print_exc()