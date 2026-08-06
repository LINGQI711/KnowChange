import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import OpenEarthMapControlDataset,Flair_dataset,Vaihingen_dataset,postdam_dataset,gid_dataset
from PIL import Image
import numpy as np
import torch
from tqdm import tqdm
import glob



if __name__ == "__main__":
    data_config = {
        'data_root': "/home/user/datasets/OpenEarthMap",
        'prompts_csv': " ",
        'image_size': 512,
        'pairing_mode': "order",
        'style': "natural",
        'color_rechange': False,
        'clip_embeddings_cache_dir': '/home/user/datasets/',
    }
    
    output_dir = "/home/user/datasets/clip_embeddings_cache"
    dataset = OpenEarthMapControlDataset(data_config)
    embeddings = dataset._encode_class_descriptions_with_clip()
    save_path = os.path.join(data_config['clip_embeddings_cache_dir'], "class_clip_embeddings.npy")
    if os.path.exists(save_path):
        loaded_embeddings = np.load(save_path)
        print(f"Verification - Loaded embeddings shape: {loaded_embeddings.shape}")
        print(f"First 5 values of first embedding: {loaded_embeddings[0][:5]}")
    else:
        print("Error: Embeddings file was not created!")