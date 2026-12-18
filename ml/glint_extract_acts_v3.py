'''
Feature Extraction Script for Glint Project

- This script extracts feature activations from specified layers of pre-trained models for a set of stimuli organized in folders. 

- It supports multiple model architectures and saves the extracted features as .npy files for further analysis.
    - For this project we are using ConvNeXt and ViT architectures, but the script can be adapted for other architectures as needed.

- The model is passed images and captures the activations from a specified layer, in this case the penultimate layer.

- The model_loader.py script is used to load the desired model architecture, specify layer call, and if applicable the weights. 

- The extracted features from the penultimate layer are saved as .npy files under the selected output directory.

- This script was adapted from previous feature extraction scripts used in the KORNET Project, https://github.com/vayzenb/kornet.

- This script was written for the Glint Project in the vlad lab, 2025-2026.

'''
import argparse
from pathlib import Path
import torch
import load_stim 
import numpy as np

from model_loader import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Extract model activations from GLINT stimuli.")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("novel", "familiar"),
        default=["novel"],
        help="Experiment datasets to process.",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        choices=("convnext", "vit"),
        default=["convnext", "vit"],
        help="Model architectures to use.",
    )
    parser.add_argument(
        "--stimuli-dir",
        type=Path,
        default=PROJECT_ROOT / "stimuli",
        help="Directory containing <experiment>_glint_modeling_imgs folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "ml" / "extracted_features",
        help="Directory in which acts_<experiment>/<architecture> outputs are saved.",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Optional directory containing custom model checkpoints.",
    )
    return parser.parse_args()


args = parse_args()
print('libraries loaded...')

print('gpu #', torch.cuda.current_device())
device = torch.device('cuda') 
print('Using device:', device)


# Step 3: Create Function to extract activations from a model given a stimulus folder
def extract_acts(model, model_arch, image_dir, transform, layer_call):
    print('extracting features...')
    
    #set up hook to specified layer
    #This helps us access intermediate model features
    def _store_feats(layer, inp, output):
        """An ugly but effective way of accessing intermediate model features
        """
        print(layer)

        output = output.cpu().numpy()
        
        _model_feats.append(np.reshape(output, (len(output), -1)))

    model_layer = eval(layer_call) #It evaluates the string in layer_call to get the actual layer object from the model.

    hook_handle = model_layer.register_forward_hook(_store_feats)

# Set up data loaders for current folder
    batch_idx=0 # initialize batch index for tracking progress through data loader

    test_dataset = load_stim.load_stim(image_dir, transform=transform)
    testloader = torch.utils.data.DataLoader(test_dataset, batch_size=24, shuffle=False, num_workers = 4, pin_memory=True) #Change batch size as needed, num_workers, and shuffle the data
    
    with torch.no_grad():
        
        # loop through data loader and pass images through model
        for data, _ in testloader: # _ is for labels, which we don't need for feature extraction
            data = data.to(device)

            _model_feats = []
            if model_arch.startswith("clip"):
                model.encode_image(data) #clip typically requires you to pass a text input with the image, but we only care about image features here
            else:
                model(data)
            
            out = np.vstack(_model_feats)

            if batch_idx == 0:
                acts = out
            else:
                acts= np.append(acts, out,axis = 0)
            batch_idx = batch_idx + 1

    hook_handle.remove()

    return acts



for model_arch in args.architectures:
    #Step 4: Load model for feature extraction
    model, transform, layer_call = load_model(model_arch, weights_dir=args.weights_dir)

    model = model.to(device)
    print(model)

    print(next(model.parameters()).is_cuda) # check if model is on gpu or cpu

    for experiment in args.experiments:
        # set paths for stimuli and output
        base_dir = args.stimuli_dir / f'{experiment}_glint_modeling_imgs'
        if not base_dir.is_dir():
            raise FileNotFoundError(f"Stimulus directory not found: {base_dir}")

        splits = ['train', 'test/natural', 'test/feature', 'test/shape'] # dataset splits

        stim_folder = [
            (split, directory)
            for split in splits
            for directory in sorted((base_dir / split).glob("*"))
            if directory.is_dir()
        ]
        if not stim_folder:
            raise FileNotFoundError(f"No stimulus folders found under: {base_dir}")


        out_dir = args.output_dir / f'acts_{experiment}' / model_arch

        out_dir.mkdir(parents=True, exist_ok=True)

        suf = '' 

        # Loop through stimulus folders to extract acts
        for split, cat_dir in stim_folder:
            print(cat_dir)
            if 'vit' in model_arch:
                model, transform, layer_call = load_model(model_arch, weights_dir=args.weights_dir)
                model = model.to(device)

            cat_name = cat_dir.name
            print(model_arch, split, cat_name)
            
            acts = extract_acts(model, model_arch, cat_dir, transform, layer_call)

            safe_split = split.replace('/', '_')
            save_path = out_dir / f'{model_arch}{suf}_{safe_split}_{cat_name}.npy'
            np.save(save_path, acts)

            del acts
            torch.cuda.empty_cache()
            if model_arch == 'vit':
                del model