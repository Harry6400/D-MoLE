import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
import h5py
import os
from pathlib import Path
from PIL import Image
import warnings

# 全局配置（与highshipinnew.py一致）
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

# 路径配置
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
H5PY_PATH = ROOT_DIR / "data" / "rml2016a" / "rml2016a_snr_gt_0.h5"
OUTPUT_DIR = ROOT_DIR / "visualize_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_tfd_from_iq(iq_signal, mod_name, snr):
    """根据IQ信号生成时频谱图"""
    # Step1：IQ信号处理（完全复刻Matlab）
    sig = iq_signal[0] + 1j * iq_signal[1]            # 复信号（Matlab: complex(iq(1,:), iq(2,:))）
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
    
    # 保存
    file_name = f"{mod_name}_snr{snr}.png"
    out_path = OUTPUT_DIR / file_name
    Image.fromarray(img_rgb_resized).save(out_path)
    
    print(f"Generated: {out_path}")
    return out_path

def visualize_spectrograms():
    """可视化时频谱图"""
    if not os.path.exists(H5PY_PATH):
        raise FileNotFoundError(f"h5py文件不存在：{H5PY_PATH}\n请先运行数据预处理脚本生成h5py文件")
    
    print(f"Loading h5py file: {H5PY_PATH}")
    
    with h5py.File(H5PY_PATH, 'r') as hf:
        # 读取调制方式列表
        mod_classes = [mod.decode('utf-8') for mod in hf['modulation_classes']]
        print(f"Modulation classes: {mod_classes}")
        
        # 对每种调制方式，生成SNR为18的一个样本的时频谱图
        for mod in mod_classes:
            print(f"\nProcessing: {mod}")
            
            # 检查是否有SNR为18的数据
            mod_group = hf['data'][mod]
            snr_keys = [key for key in mod_group.keys() if 'snr_18' in key]
            
            if snr_keys:
                snr_group = mod_group[snr_keys[0]]
                iq_data = snr_group['iq'][:]
                
                if len(iq_data) > 0:
                    # 取第一个样本
                    iq_sample = iq_data[0]
                    generate_tfd_from_iq(iq_sample, mod, 18)
                else:
                    print(f"No samples for {mod} at SNR=18")
            else:
                print(f"No SNR=18 data for {mod}")
    
    print(f"\nVisualization completed! Images saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    print("="*60)
    print("Visualizing spectrograms from h5py file")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*60)
    
    try:
        visualize_spectrograms()
    except Exception as e:
        print(f"Error during visualization: {e}")
        import traceback
        traceback.print_exc()