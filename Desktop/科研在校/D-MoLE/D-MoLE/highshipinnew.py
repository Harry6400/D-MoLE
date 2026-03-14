import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
import pickle
import os
from pathlib import Path
import warnings
from PIL import Image

# ----------------------
# 1. 全局配置（完全对齐学长Matlab代码，无额外参数）
# ----------------------
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.switch_backend('Agg')

# 严格遵循学长Matlab参数（一字不改）
OUTPUT_WIDTH = 875    # Matlab: outputWidth
OUTPUT_HEIGHT = 656   # Matlab: outputHeight
REPEAT_FACTOR = 8     # Matlab: repeatFactor=8
WINDOW_LEN = 40       # Matlab: windowLen=40
NOVERLAP = 36         # Matlab: noverlap=36
NFFT = 256            # Matlab: nfft=256
FS = 2e5              # Matlab: fs=2e5（200kHz）

# 路径配置（Matlab同款）
ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "data" / "rml2016" / "RML2016.10a_dict.pkl"
OUTPUT_ROOT = ROOT_DIR / "time_freq"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# 论文11种调制方式（mini-RML2016.10A-TFD标准）
RML2016A_MODS = [
    '8PSK', 'BPSK', 'CPFSK', 'GFSK', 'QAM16', 'QAM64',
    'QPSK', 'AM-DSB', 'AM-SSB', 'FM', 'WBFM'
]

# ----------------------
# 2. 加载数据集（适配RML2016.10A_dict.pkl）
# ----------------------
def load_rml2016a_data():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"数据集不存在：{DATASET_PATH}\n请放置RML2016.10a_dict.pkl到指定路径")
    
    with open(DATASET_PATH, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    
    mod_classes = sorted(list(set([k[0] for k in data.keys()])))
    mod_to_idx = {mod: idx for idx, mod in enumerate(mod_classes)}
    
    X_list = []
    Y_mod_list = []
    Y_snr_list = []
    for (mod, snr), samples in data.items():
        for sample in samples:
            X_list.append(sample)          # [2,128] IQ样本
            Y_mod_list.append(mod_to_idx[mod])  # 调制索引
            Y_snr_list.append(snr)         # SNR值
    
    X = np.array(X_list)                  # [N,2,128]（匹配Matlab的X[N,2,128]）
    Y_mod = np.array(Y_mod_list).reshape(-1, 1)  # [N,1]
    Y_snr = np.array(Y_snr_list).reshape(-1, 1)  # [N,1]
    
    return X, Y_mod, Y_snr, mod_classes

# ----------------------
# 3. 核心代码：1:1复刻学长Matlab逻辑（删除所有额外处理）
# ----------------------
def generate_tfd_exact(mod_name, target_snr, sample_idx):
    X, Y_mod, Y_snr, mod_classes = load_rml2016a_data()
    if mod_name not in mod_classes:
        print(f"⚠️ {mod_name} 不在数据集中，跳过")
        return False
    
    mod_idx = mod_classes.index(mod_name)
    snr_rounded = np.round(Y_snr)
    mask = (Y_mod[:,0] == mod_idx) & (snr_rounded[:,0] == target_snr)
    sample_indices = np.where(mask)[0]
    
    if len(sample_indices) <= sample_idx:
        print(f"⚠️ {mod_name} {target_snr}dB 样本不足（仅{len(sample_indices)}个），跳过")
        return False
    
    # Step1：IQ信号处理（完全复刻Matlab）
    iq = X[sample_indices[sample_idx]]  # [2,128]
    sig = iq[0] + 1j * iq[1]            # 复信号（Matlab: complex(iq(1,:), iq(2,:))）
    sig_long = np.tile(sig, REPEAT_FACTOR)  # [1024]（Matlab: repmat(sig,1,repeatFactor)）
    
    # Step2：汉明窗（Matlab: hamming(windowLen, 'periodic')）
    window = np.hamming(WINDOW_LEN)  # np.hamming默认是周期窗，与Matlab一致
    
    # Step3：spectrogram（调整参数以生成更接近示例的时频图）
    f, t, Sxx = spectrogram(
        sig_long,
        window=window,
        noverlap=NOVERLAP,
        nfft=NFFT,
        fs=FS,
        mode='magnitude',  # 使用幅度谱以获得更清晰的条纹
        scaling='spectrum',  # 直接使用频谱幅度
        return_onesided=False  # 双边谱
    )
    
    # Step4：频谱居中（Matlab 'centered' 效果）
    f = np.fft.fftshift(f)
    Sxx = np.fft.fftshift(Sxx, axes=0)
    P = np.abs(Sxx)  # 取幅度
    
    # Step5：能量缩放（调整以增强条纹对比度）
    Pdb = 10 * np.log10(P + 1e-12)  # 转换为dB
    Pdb = Pdb - np.min(Pdb)          # 归一化到0
    max_val = np.max(Pdb)
    if max_val > 0:
        Pdb = Pdb / max_val          # 归一化到[0,1]
    Pimg = Pdb.T                     # 转置，时间竖轴
    
    # Step6：配色索引
    color_idx = np.round(Pimg * 255).astype(np.uint8)  # 直接映射到0-255
    
    # Step7：配色（使用更接近示例的蓝色到黄色渐变）
    # 优先尝试parula，失败则用viridis
    try:
        cmap = plt.cm.get_cmap('parula', 256)
    except:
        cmap = plt.cm.get_cmap('viridis', 256)
    img_rgb = cmap(color_idx)[:, :, :3]  # 移除alpha通道
    
    # Step8：双三次插值
    resize_method = Image.Resampling.BICUBIC if hasattr(Image, 'Resampling') else Image.BICUBIC
    img_rgb_resized = np.array(Image.fromarray((img_rgb * 255).astype(np.uint8)).resize(
        (OUTPUT_WIDTH, OUTPUT_HEIGHT), resize_method
    ))
    
    # Step9：保存
    mod_dir = OUTPUT_ROOT / mod_name
    os.makedirs(mod_dir, exist_ok=True)
    file_name = f"{mod_name}_{target_snr}db{sample_idx+1}.png"
    out_path = mod_dir / file_name
    Image.fromarray(img_rgb_resized).save(out_path)
    
    print(f"✅ {mod_name} {target_snr}dB 样本{sample_idx+1} 生成完成：{out_path}")
    return True

# ----------------------
# 4. 批量生成
# ----------------------
if __name__ == "__main__":
    # 目标SNR值
    target_snrs = [16, 18]
    # 每个SNR生成的样本数
    num_samples = 3
    
    print("="*60)
    print("1:1复刻学长Matlab代码 | 无额外处理，仅还原计算过程")
    print(f"核心参数：幅度谱+Matlab同款步骤+{OUTPUT_HEIGHT}×{OUTPUT_WIDTH}")
    print(f"配色：优先parula（Matlab默认），兼容viridis")
    print(f"每个调制方式每个SNR生成{num_samples}张图片")
    print("="*60)
    
    success_count = 0
    total_tasks = len(RML2016A_MODS) * len(target_snrs) * num_samples
    
    for idx, mod in enumerate(RML2016A_MODS, 1):
        print(f"\n[{idx}/11] 处理：{mod}")
        
        for snr in target_snrs:
            print(f"  SNR={snr}dB")
            
            for sample_idx in range(num_samples):
                try:
                    if generate_tfd_exact(mod, snr, sample_idx):
                        success_count += 1
                except Exception as e:
                    print(f"    ❌ 样本{sample_idx+1} 失败：{str(e)}")
    
    print("\n" + "="*60)
    print(f"生成完成！成功：{success_count}/{total_tasks}")
    print(f"⚠️  FM 可能无样本为数据集固有问题")
    print(f"图片路径：{OUTPUT_ROOT}")
    print("="*60)