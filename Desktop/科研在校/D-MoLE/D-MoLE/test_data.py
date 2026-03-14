import pickle
import os

# 测试数据集文件
data_path = 'data/rml2016a/RML2016.10a_dict.pkl'

print(f"Checking if file exists: {os.path.exists(data_path)}")
print(f"File size: {os.path.getsize(data_path) / 1024 / 1024:.2f} MB")

try:
    with open(data_path, 'rb') as f:
        data_dict = pickle.load(f, encoding='latin1')
    
    print(f"Data loaded successfully")
    print(f"Number of keys: {len(data_dict.keys())}")
    
    # 查看前几个键
    keys = list(data_dict.keys())[:5]
    print(f"Sample keys: {keys}")
    
    # 查看第一个数据的形状
    if keys:
        first_key = keys[0]
        first_data = data_dict[first_key]
        print(f"Shape of first data: {first_data.shape}")
        print(f"Data type: {first_data.dtype}")
        
    print("Dataset check completed successfully!")
    
except Exception as e:
    print(f"Error loading data: {e}")
    import traceback
    traceback.print_exc()