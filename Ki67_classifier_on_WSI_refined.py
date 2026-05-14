import os
import gc

import numpy as np
import matplotlib.pyplot as plt

from skimage.util import img_as_ubyte
from skimage import data, io
from skimage.color import rgb2hed, hed2rgb
from skimage.exposure import rescale_intensity

from utils.WSIFactory import load_wsi
from utils.segmentation_load import segmentation_model_factory

from concurrent.futures import ProcessPoolExecutor
import openslide
from PIL import Image

# from stardist.models import StarDist2D
from stardist.plot import render_label
from csbdeep.utils import normalize

import json
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import shape, Polygon
from rasterio.features import rasterize
import rasterio

from skimage.draw import polygon2mask
import shapely as shp
from shapely.geometry import shape
import cv2

import h5py
import cv2
import geopandas as gpd
import json
from shapely.geometry import shape, mapping
from shapely.affinity import scale

# Define a pretrained model to segment nuclei in fluorescence images (download from pretrained)
# model = StarDist2D.from_pretrained('2D_versatile_fluo')

import joblib
#####   Read h5py files later ##############
import h5py
import glob

import timm
import torch
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked
from PIL import Image

import numpy as np
from trident import OpenSlideWSI, visualize_heatmap

import time

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import psutil
process = psutil.Process()

print(f"Memory usage Starting : {process.memory_info().rss / 1024 / 1024:.2f} MB")

# need to specify MLP layer and activation function for proper init
model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
model = model.eval()
model.to('cuda:0')

transforms = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

# INFERENCE CODE
def predict_with_svm(new_samples):
    """
    Predict class labels for new samples using the trained SVM classifier

    Args:
        new_samples: numpy array of shape (n_samples, 2560)

    Returns:
        predictions: predicted class labels (0 or 1)
        probabilities: probability estimates for each class
    """
    # Load the saved model and scaler
    svm_classifier = joblib.load('svm_classifier_wBCI.pkl')
    scaler = joblib.load('scaler_wBCI.pkl')

    # Standardize the new samples
    new_samples_scaled = scaler.transform(new_samples)

    # Make predictions
    predictions = svm_classifier.predict(new_samples_scaled)
    probabilities = svm_classifier.predict_proba(new_samples_scaled)

    return predictions, probabilities


# Global variable for slide (per process)
_slide = None
_slide_mag = None

def init_worker(slide_path):
    """Initialize worker with slide object"""
    global _slide, _slide_mag
    _slide =  load_wsi(slide_path=slide_path, lazy_init=False, custom_mpp_keys=None)
    _slide_mag = _slide.mag

def extract_single_region_xx(args):
    """Extract region using global slide"""
    x, y, region_size = args
    level = 0
    if _slide_mag==40:
        level = 1
    region = _slide.read_region((x, y), level, region_size).convert("RGB")
    return region

def extract_regions_parallel_xx(slide_path, coords_list, region_size=(512, 512), num_workers=12):
    """Extract regions in parallel with shared slide per worker"""
    args_list = [(x, y, region_size) for x, y in coords_list]
    with ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker, initargs=(slide_path,)) as executor:
        regions = list(executor.map(extract_single_region_xx, args_list))

    return regions


def find_closest_dimensions_with_index(target_size, size_tuples):
    """
    Find the tuple with dimensions closest to the target size and return its index.

    Args:
        target_size (tuple): Target dimensions (width, height)
        size_tuples (list): List of tuples containing image dimensions

    Returns:
        tuple: (closest_tuple, index) - The closest tuple and its index in the list
    """
    if not size_tuples:
        return None, -1

    target_width, target_height = target_size

    closest_tuple = None
    closest_index = -1
    min_distance = float('inf')

    for i, size_tuple in enumerate(size_tuples):
        width, height = size_tuple
        # Calculate Euclidean distance
        distance = ((width - target_width) ** 2 + (height - target_height) ** 2) ** 0.5

        if distance < min_distance:
            min_distance = distance
            closest_tuple = size_tuple
            closest_index = i

    return closest_tuple, closest_index



# Koordinatları float'tan integer'a çevirmek için aşağıdaki inline fonksiyon kullanılacaktır.
int_coords = lambda x: np.array(x).round().astype(np.int32)

segmentation_model = segmentation_model_factory(
    model_name='hest',
    confidence_thresh=0.4,
)

image_path = "/media/yartan/Expansion/SSD_Store/Breast/AIDPath/svs/"
if True:
    image_path = "/media/yartan/Expansion/IHC_Analiz/data/Ki67/"
    # image_path = "/media/yartan/Expansion/IHC_Analiz/data/Ki67_negative/"
    image_names = os.listdir( image_path )
    image_names = [ image_name for image_name in image_names if image_name.endswith(('.ndpi', '.svs'))]
else:
    import pandas as pd

    int_coords = lambda x: np.array(x).round().astype(np.int32)

    ###########################################################

    # Replace with your actual file path
    file_path = "/media/yartan/Expansion/SSD_Store/Breast/AIDPath/Breast Data Base UNIUD.xls"

    # Read the XLS file
    df = pd.read_excel(file_path)

    # Define the expected columns
    expected_columns = [
        'case',
        'Biopsy number',
        'Type histological',
        'Grade',
        'H/E',
        'R estr',
        'ID image',
        'R prog',
        'ID image',
        'ki67',
        'ID image',
        'cerbB2',
        'ID image',
        'Date Image Adquisition',
        'FISH',
        'he20',
        'he40',
        'ER20',
        'ER40',
        'pgr20',
        'PGR40',
        'KI20',
        'KI40',
        'HER20',
        'HER40'
    ]

    # Check if all expected columns are present
    missing_columns = [col for col in expected_columns if col not in df.columns]
    if missing_columns:
        print(f"Warning: The following columns are missing: {missing_columns}")

    # Display basic information about the data
    print(f"Successfully loaded {len(df)} rows")
    print(f"Columns found: {list(df.columns)}")

    # df.iloc[itr]['case'] df.iloc[itr]['H/E']

    import numpy as np

    imageD = dict()
    for itr in np.arange(len(df)):
        # Initialize the dictionary for this row
        imageD[itr] = {}
        imageD[itr]['he20'] = df.iloc[itr]['he20']
        imageD[itr]['ER20'] = df.iloc[itr]['ER20']
        imageD[itr]['pgr20'] = df.iloc[itr]['pgr20']
        imageD[itr]['KI20'] = df.iloc[itr]['KI20']
        imageD[itr]['cerb20'] = df.iloc[itr]['HER20']
        # imageD[itr]['ki67'] = df.iloc[itr]['ki67']

    ###########################################################

# geojson_output = '/home/yartan/PycharmProjects/mil-lab/IHC_analiz/output/'

geojson_output = '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/geojson/'

for image_name in image_names[30:]:

# for itrxx in np.arange(1, imageD.__len__()):
#
#     # Get all keys except 'he20'
#     for key in imageD[itrxx].keys():
#         if key != 'he20':
#             image_name = imageD[itrxx][key]
#             print(f"Key: {key}, Value: {image_name}")
#         else:
#             continue

        # !!!!!!!!!!!!! ÖNEMLİ !!!!!!!!!!!!!!!!!!!!!!!!!!
        # image_name = '1674.svs'

        if image_name.endswith('ndpi'):
            geojson_name = image_name[:-5]
        else:
            geojson_name = image_name[:-4]


        slide_path = os.path.join( image_path, image_name)

        # 1 --> Slide'ı oku..
        # 2 --> H&E bölgesini/IHC bölgesini segment et..
        # 3 --> 1280x1280 piksel pencerelere ayırma işlemi yapılır.
        # DAB ve H boyalarını belirlemek için işlemler yapılır.


        print(f"Processing slide: {slide_path}")
        slide = load_wsi(slide_path=slide_path, lazy_init=False )

        closest_tuple, closest_index = find_closest_dimensions_with_index((2000, 2000), slide.level_dimensions)

        visulization_level = int(closest_index)

        # WSI segmentation burada gerçekleşiyor. eger geojson varsa tekrar etme..
        if not os.path.exists( geojson_output + f'{geojson_name}.geojson' ):

            gdf_contours = slide.segment_tissue(
                segmentation_model=segmentation_model,
                target_mag=10, #segmentation_model.target_mag,
                batch_size=96,
                job_dir=None,
                device="cuda:0",
                holes_are_tissue=True
            )

            os.makedirs( geojson_output, exist_ok=True)
            gdf_contours.set_crs("EPSG:3857", inplace=True)  # used to silent warning // Web Mercator
            gdf_contours.to_file( geojson_output + f'{geojson_name}.geojson', driver="GeoJSON" )
        else:
            # 1. GeoJSON dosyasını oku
            slide.gdf_contours = gpd.read_file(geojson_output + f'{geojson_name}.geojson')

        TARGET_MAG = 20
        PATCH_SIZE = 512
        _, coords = slide.extract_tissue_coords(
            target_mag=TARGET_MAG,
            patch_size=PATCH_SIZE,
            min_tissue_proportion=0.8,
            save_coords=os.path.join(geojson_output, "coords")
        )

        if not os.path.exists( os.path.join('/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/output',
                                           f'{geojson_name}_heatmap_False.png')):

            all_outputs = []
            coords_batch_size = 5000
            batch_size = 200

            start_time = time.time()

            for ix in range(0, len(coords), coords_batch_size):

                regions = extract_regions_parallel_xx( slide_path, coords[ix:ix + coords_batch_size] )
                transformed = [transforms(img).unsqueeze(0) for img in regions]

                print(f"Memory usage before Regions : {process.memory_info().rss / 1024 / 1024:.2f} MB")

                del regions
                gc.collect()

                print(f"Memory usage after Regions : {process.memory_info().rss / 1024 / 1024:.2f} MB")

                # Process in batches of batch_size
                for i in range(0, len(transformed), batch_size):

                    batch = torch.cat(transformed[i:i + batch_size]).to('cuda:0')  # Shape: [N, C, H, W]

                    with torch.no_grad():
                        outputs = model(batch)  # Shape: [N, ...] — depends on model

                    for imm in range(len(batch)):  # Loop over 200 samples
                        output = outputs[imm]
                        # Extract class tokens: [10000, 1280]
                        class_tokens = output[0].unsqueeze(dim=0)  # [10000, 1280]
                        # Extract patch tokens: [10000, 256, 1280]
                        patch_tokens = output[5:].unsqueeze(dim=0)  # [10000, 256, 1280]
                        # Mean over patch dimension: [10000, 1280]
                        patch_means = patch_tokens.mean(dim=1)  # [10000, 1280]
                        embeddings = torch.cat([class_tokens, patch_means], dim=-1)  # [10000, 2560]
                        all_outputs.append( embeddings.detach().cpu() )  # Move to CPU to save GPU memory

                    del batch
                    gc.collect()
                    torch.cuda.empty_cache()

                    if i%20==0:
                        print(f"{i}^th iteration took {time.time() - start_time:.4f} seconds")

                del transformed
                gc.collect()

            print(f" Len:{len(coords)} feature extraction process took { time.time() - start_time } seconds")

            # Concatenate all outputs into one tensor
            test_samples_tmp = torch.cat(all_outputs, dim=0).numpy()  # Shape: [Total, ...]

            if slide.mag == 20:
                patch_size_level0 = 512
            #     region = slide.read_region((coords_list[0], coords_list[1]), 0, (512,512) ).convert("RGB")
            elif slide.mag == 40:
                patch_size_level0 = 512 * 2
            else:
                patch_size_level0 = 512

            predictions, probabilities = predict_with_svm( test_samples_tmp )

            heatmap = visualize_heatmap(
                        wsi=slide,
                        scores=probabilities[:,1],
                        coords=np.array(coords),
                        vis_level=visulization_level,
                        patch_size_level0=patch_size_level0,
                        normalize=False,
                        num_top_patches_to_save=20,
                        filename=f'{geojson_name}_heatmap_False.png'
                    )

            out = 0