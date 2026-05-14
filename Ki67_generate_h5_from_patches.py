import os

import timm
import torch
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked
from PIL import Image

import h5py
import numpy as np

# need to specify MLP layer and activation function for proper init
model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
model = model.eval()
model.to('cuda:0')

transforms = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

####################################################
###########   Negative Image Samples ###############
background = [
    '/media/yartan/Expansion/Ki67_Patch_write_BackGround/',
    '/media/yartan/Expansion/Ki67_Patch_write_BackGround_2/'
    ]

import glob

backgroundimage_list = glob.glob(background[0] + '**/*.png', recursive=True) + glob.glob(background[1] + '**/*.png', recursive=True)

for imname in backgroundimage_list:

    if not os.path.exists( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/neg/', f'{imname.split('/')[-1][:-4]}_embedding.h5') ):

        image = Image.open( imname )
        image = transforms(image).unsqueeze(0)  # size: 1 x 3 x 224 x 224

        output = model(image.to('cuda:0'))  # size: 1 x 261 x 1280

        class_token = output[:, 0]    # size: 1 x 1280
        patch_tokens = output[:, 5:]  # size: 1 x 256 x 1280, tokens 1-4 are register tokens so we ignore those

        # concatenate class token and average pool of patch tokens
        embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)  # size: 1 x 2560

        # If your tensor is a PyTorch tensor
        if isinstance(embedding, torch.Tensor):
            embedding = embedding.detach().cpu().numpy()

        with h5py.File( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/neg/', f'{imname.split('/')[-1][:-4]}_embedding.h5'), 'w') as f:
            f.create_dataset('embedding', data=embedding)
            # You can also add metadata if needed
            f.attrs['shape'] = embedding.shape
            f.attrs['description'] = embedding

####################################################
###########   Positive Image Samples ###############

foreground = [
    '/media/yartan/Expansion/Ki67_Patch_write2/',

    ]

import glob

foregroundimage_list = glob.glob(foreground[0] + '**/*.png', recursive=True)

for imname in foregroundimage_list:
    tmpp = imname.split('/')
    if not os.path.exists( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/pos/', f'{tmpp[-2] + '_' + tmpp[-1][:-4]}_embedding.h5')):

        image = Image.open( imname )
        image = transforms(image).unsqueeze(0)  # size: 1 x 3 x 224 x 224

        output = model(image.to('cuda:0'))  # size: 1 x 261 x 1280

        class_token = output[:, 0]    # size: 1 x 1280
        patch_tokens = output[:, 5:]  # size: 1 x 256 x 1280, tokens 1-4 are register tokens so we ignore those

        # concatenate class token and average pool of patch tokens
        embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)  # size: 1 x 2560

        # If your tensor is a PyTorch tensor
        if isinstance(embedding, torch.Tensor):
            embedding = embedding.detach().cpu().numpy()

        with h5py.File( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/pos/', f'{tmpp[-2] + '_' + tmpp[-1][:-4]}_embedding.h5'), 'w') as f:
            f.create_dataset('embedding', data=embedding)
            # You can also add metadata if needed
            f.attrs['shape'] = embedding.shape
            f.attrs['description'] = embedding

#############################################

foreground = [
    '/media/yartan/Expansion/MIDOGpp/BEETLE/BCData/images_refined/train/',
    '/media/yartan/Expansion/MIDOGpp/BEETLE/BCData/images_refined/validation/'
]

import glob

foregroundimage_list = glob.glob(foreground[0] + '**/*.png', recursive=True) + glob.glob(foreground[1] + '**/*.png', recursive=True)

for imname in foregroundimage_list:
    tmpp = imname.split('/')
    if not os.path.exists( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/pos/', f'{tmpp[-2] + '_' + tmpp[-1][:-4]}_embedding.h5')):

        image = Image.open( imname )
        image = transforms(image).unsqueeze(0)  # size: 1 x 3 x 224 x 224

        output = model(image.to('cuda:0'))  # size: 1 x 261 x 1280

        class_token = output[:, 0]    # size: 1 x 1280
        patch_tokens = output[:, 5:]  # size: 1 x 256 x 1280, tokens 1-4 are register tokens so we ignore those

        # concatenate class token and average pool of patch tokens
        embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)  # size: 1 x 2560

        # If your tensor is a PyTorch tensor
        if isinstance(embedding, torch.Tensor):
            embedding = embedding.detach().cpu().numpy()

        with h5py.File( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/pos/', f'{tmpp[-2] + '_' + tmpp[-1][:-4]}_embedding.h5'), 'w') as f:
            f.create_dataset('embedding', data=embedding)
            # You can also add metadata if needed
            f.attrs['shape'] = embedding.shape
            f.attrs['description'] = embedding

#############################################

foreground = [
    '/media/yartan/Expansion/MIDOGpp/BEETLE/BCData/images_refined/test/',
]

import glob

foregroundimage_list = glob.glob(foreground[0] + '**/*.png', recursive=True)

for imname in foregroundimage_list:
    tmpp = imname.split('/')
    if not os.path.exists( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/test_set/pos/', f'{tmpp[-2] + '_' + tmpp[-1][:-4]}_embedding.h5')):

        image = Image.open( imname )
        image = transforms(image).unsqueeze(0)  # size: 1 x 3 x 224 x 224

        output = model(image.to('cuda:0'))  # size: 1 x 261 x 1280

        class_token = output[:, 0]    # size: 1 x 1280
        patch_tokens = output[:, 5:]  # size: 1 x 256 x 1280, tokens 1-4 are register tokens so we ignore those

        # concatenate class token and average pool of patch tokens
        embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)  # size: 1 x 2560

        # If your tensor is a PyTorch tensor
        if isinstance(embedding, torch.Tensor):
            embedding = embedding.detach().cpu().numpy()

        with h5py.File( os.path.join( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/test_set/pos/', f'{tmpp[-2] + '_' + tmpp[-1][:-4]}_embedding.h5'), 'w') as f:
            f.create_dataset('embedding', data=embedding)
            # You can also add metadata if needed
            f.attrs['shape'] = embedding.shape
            f.attrs['description'] = embedding


