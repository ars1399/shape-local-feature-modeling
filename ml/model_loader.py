import os
from pathlib import Path

#import cornet
from torchvision.models import convnext_large, ConvNeXt_Large_Weights, ViT_B_16_Weights
from torchvision.models import resnet50, ResNet50_Weights, resnext50_32x4d, ResNeXt50_32X4D_Weights
import torch


import timm
#from multimodal.multimodal_lit import MultiModalLitModel


import torchvision

#torch.cuda.set_device(1)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_model(model_arch, weights=None, weights_dir=None):
    """
    load model
    """
    if weights_dir is None:
        weights_dir = Path(
            os.environ.get("GLINT_WEIGHTS_DIR", str(PROJECT_ROOT / "weights"))
        )
    else:
        weights_dir = Path(weights_dir)

    if model_arch.startswith("vonenet_"):
        import vonenet

    #if vonenet_r is in model_arch, load vonenet_r model
    
    if 'vonenet_r' in model_arch:
        model = vonenet.get_model(model_arch='cornets', pretrained=False).module
        layer_call = "getattr(getattr(getattr(model,'model'),'decoder'),'avgpool')"
        transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize((224,224)),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                                 std=[0.5, 0.5, 0.5])])
        

    elif 'vonenet_ff' in model_arch:
        model = vonenet.get_model(model_arch='cornets_ff', pretrained=False).module
        layer_call = "getattr(getattr(getattr(model,'model'),'decoder'),'avgpool')"
        transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize((224,224)),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                                 std=[0.5, 0.5, 0.5])])
      

    elif 'vonenet_imagenet1k' in model_arch:
        model = vonenet.get_model(model_arch='cornets', pretrained=True).module
        layer_call = "getattr(getattr(getattr(model,'model'),'decoder'),'avgpool')"
        transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize((224,224)),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                                 std=[0.5, 0.5, 0.5])])
        
    elif 'vonenet_imagenet1k_imagenet_sketch' in model_arch:
        model = vonenet.get_model(model_arch='cornets', pretrained=False).module
        layer_call = "getattr(getattr(getattr(model,'model'),'decoder'),'avgpool')"
        transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize((224,224)),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                                 std=[0.5, 0.5, 0.5])])
    

    elif model_arch == 'convnext':
        model = convnext_large(weights=ConvNeXt_Large_Weights.DEFAULT)
        transform = ConvNeXt_Large_Weights.IMAGENET1K_V1.transforms()
        layer_call = "getattr(model,'avgpool')"  # Tricky (takes penultimate layer)

    elif model_arch == 'vit':
        model = timm.create_model('vit_base_patch16_224_miil', pretrained=True)
        transform = ViT_B_16_Weights.DEFAULT.transforms()
        layer_call = "getattr(model,'fc_norm')"
        #layer_call = "getattr(getattr(getattr(getattr(getattr(getattr(model,'module'),'encoder'),'layers'),'encoder_layer_11'),'mlp'),'3')"

    elif model_arch == 'resnet50':
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        transform = ResNet50_Weights.DEFAULT.transforms()
        layer_call = "getattr(model,'avgpool')"
    
    elif model_arch == 'resnext50':
        model = resnext50_32x4d(weights=ResNeXt50_32X4D_Weights.DEFAULT)
        transform = ResNeXt50_32X4D_Weights.DEFAULT.transforms()
        layer_call = "getattr(model,'avgpool')"
    
    elif model_arch == 'ShapeNet':
        model = resnet50(weights=None)
        checkpoint = torch.load(weights_dir / 'ShapeNet_ResNet50_Weights.pth.tar')
        model.load_state_dict(checkpoint)
        transform = ResNet50_Weights.DEFAULT.transforms()
        layer_call = "getattr(getattr(model,'module'),'avgpool')"

    elif model_arch == 'SayCam':
        model = resnext50_32x4d(weights=None)
        transform = ResNeXt50_32X4D_Weights.DEFAULT.transforms()
        
        checkpoint = torch.load(weights_dir / 'SayCam_ResNext_Weights.pth.tar')
        model.load_state_dict(checkpoint)
        layer_call = "getattr(getattr(model,'module'),'avgpool')"
   
    elif model_arch == 'clip_vit': #most up to date one, use this version
        import clip
        model, transform = clip.load("ViT-B/16", download_root=str(weights_dir / "clip"))
        layer_call = "getattr(getattr(model,'visual'),'ln_post')" # final layer norm layer after transformer blocks (need to double check)

    elif model_arch == 'clip_resnet': #not used
        import clip
        model, transform = clip.load("RN50", download_root=str(weights_dir / "clip"))
        layer_call = ""

    elif model_arch == 'cvcl':
        from multimodal.multimodal_lit import MultiModalLitModel

        model, transform = MultiModalLitModel.load_model(model_name="cvcl")
        layer_call = ""

    elif model_arch == 'resnet50_21k':
        model = timm.create_model('resnet50', pretrained=False, num_classes=11221)
        checkpoint = torch.load(weights_dir / 'resnet50_miil_21k.pth')
        model.load_state_dict(checkpoint['state_dict'])
        transform = ResNet50_Weights.DEFAULT.transforms()
        layer_call = "getattr(model,'global_pool')"


    elif model_arch == 'clip_resnet_15m':
        import open_clip
        # pretrained also accepts local paths
        model, _, transform = open_clip.create_model_and_transforms('RN50', pretrained='yfcc15m') 
        layer_call = "getattr(getattr(getattr(model,'visual'), 'attnpool'),'c_proj')"


    elif model_arch == 'vit_dinov2':
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
        transform = ViT_B_16_Weights.DEFAULT.transforms()
        layer_call = "getattr(model,'head')"

    elif model_arch == 'resnet50_dino':
        model = torch.hub.load('facebookresearch/dino:main', 'dino_resnet50')
        transform = ResNet50_Weights.DEFAULT.transforms()
        layer_call = "getattr(model,'avgpool')"



    elif model_arch == 'resnet50_imagenet-sketch':
        model = resnet50(weights=None)
        
        model = torch.nn.DataParallel(model).cuda()
        
        checkpoint = torch.load(weights_dir / 'resnet50_imagenet_sketch_best_1.pth.tar')
        model.load_state_dict(checkpoint['state_dict'])
        model = model.module
        transform = ResNet50_Weights.DEFAULT.transforms()
        layer_call = "getattr(model,'avgpool')"

    else:
        raise ValueError(f"Unknown model architecture: {model_arch}")

    if 'vonenet_r' in model_arch or 'vonenet_ff' in model_arch or 'imagenet_sketch' in model_arch:
    
        checkpoint = torch.load(weights_dir / f'{model_arch}_best_1.pth.tar')
        model = torch.nn.DataParallel(model).cuda()
        model.load_state_dict(checkpoint['state_dict'])
        model = model.module

        print('Loaded', weights_dir / f'{model_arch}_best_1.pth.tar')
    
    

    if weights is not None:
        checkpoint = torch.load(weights_dir / f'{model_arch}_{weights}_best_1.pth.tar')
        model.load_state_dict(checkpoint['state_dict'])

        print('Loaded', weights_dir / f'{model_arch}_{weights}_best_1.pth.tar')

    return model, transform, layer_call