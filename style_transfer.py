import torch
import torch.optim as optim
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models import VGG19_Weights
from torchvision.utils import save_image
import argparse
import sys

def get_features(image, model, layers=None):
    """
    Run an image forward through a model and get the features for 
    a set of layers.
    """
    if layers is None:
        layers = {'0': 'conv1_1',
                  '5': 'conv2_1', 
                  '10': 'conv3_1', 
                  '19': 'conv4_1',
                  '21': 'conv4_2',  # content representation
                  '28': 'conv5_1'}
        
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in layers:
            features[layers[name]] = x
            
    return features

def gram_matrix(tensor):
    """
    Calculate the Gram Matrix of a given tensor.
    The Gram Matrix is used to calculate the style loss.
    """
    # get the batch_size, depth, height, and width of the Tensor
    b, d, h, w = tensor.size()
    
    # reshape the tensor so we're multiplying the features for each channel
    tensor = tensor.view(b * d, h * w)
    
    # calculate the gram matrix
    gram = torch.mm(tensor, tensor.t())
    
    return gram

def load_image(img_path, max_size=400, shape=None):
    image = Image.open(img_path).convert('RGB')
    
    if max(image.size) > max_size:
        size = max_size
    else:
        size = max(image.size)
    
    if shape is not None:
        size = shape
        
    in_transform = transforms.Compose([
                        transforms.Resize(size),
                        transforms.ToTensor(),
                        transforms.Normalize((0.485, 0.456, 0.406), 
                                             (0.229, 0.224, 0.225))])
    
    image = in_transform(image)[:3,:,:].unsqueeze(0)
    return image

def main():
    parser = argparse.ArgumentParser(description='Neural Style Transfer using PyTorch')
    parser.add_argument('--content', type=str, required=True, help='Path to the content image')
    parser.add_argument('--style', type=str, required=True, help='Path to the style image')
    parser.add_argument('--output', type=str, default='output.png', help='Path to save the generated image')
    parser.add_argument('--steps', type=int, default=300, help='Number of optimization steps')
    parser.add_argument('--content_weight', type=float, default=1, help='Weight of content loss')
    parser.add_argument('--style_weight', type=float, default=1e6, help='Weight of style loss')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate for Adam optimizer')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load VGG19 model, only the features portion
    print("Loading VGG19 model...")
    vgg = models.vgg19(weights=VGG19_Weights.DEFAULT).features
    
    # Freeze parameters because we are only updating the target image
    for param in vgg.parameters():
        param.requires_grad_(False)
        
    vgg.to(device)
    
    try:
        content = load_image(args.content).to(device)
        # Resize style to match content, makes code easier
        style = load_image(args.style, shape=[content.shape[2], content.shape[3]]).to(device)
    except Exception as e:
        print(f"Error loading images: {e}")
        sys.exit(1)

    # get content and style features only once before training
    content_features = get_features(content, vgg)
    style_features = get_features(style, vgg)
    
    # calculate the gram matrices for each layer of our style representation
    style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features}
    
    # create a third "target" image and prep it for change
    # it is a good idea to start with the content image as the target
    target = content.clone().requires_grad_(True).to(device)
    
    style_weights = {'conv1_1': 1.,
                     'conv2_1': 0.75,
                     'conv3_1': 0.2,
                     'conv4_1': 0.2,
                     'conv5_1': 0.2}

    optimizer = optim.Adam([target], lr=args.learning_rate)
    
    print(f"Starting style transfer for {args.steps} steps...")
    for ii in range(1, args.steps+1):
        # get the features from your target image
        target_features = get_features(target, vgg)
        
        # the content loss
        content_loss = torch.mean((target_features['conv4_2'] - content_features['conv4_2'])**2)
        
        # the style loss
        style_loss = 0
        for layer in style_weights:
            # get the "target" style representation for the layer
            target_feature = target_features[layer]
            target_gram = gram_matrix(target_feature)
            _, d, h, w = target_feature.shape
            # get the "style" style representation
            style_gram = style_grams[layer]
            # the style loss for one layer, weighted appropriately
            layer_style_loss = style_weights[layer] * torch.mean((target_gram - style_gram)**2)
            # add to the total style loss
            style_loss += layer_style_loss / (d * h * w)
            
        # calculate total loss
        total_loss = args.content_weight * content_loss + args.style_weight * style_loss
        
        # update target image
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        if ii % 50 == 0:
            print(f'Step {ii}/{args.steps} - Total loss: {total_loss.item():.4f}')
            
    # Save the final image
    # Un-normalize image back to 0-1 range before saving
    inv_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    final_image = inv_normalize(target)
    # Clamp pixel values to valid range
    final_image = torch.clamp(final_image, 0, 1)
    
    save_image(final_image, args.output)
    print(f"Stylized image saved to {args.output}")

if __name__ == '__main__':
    main()
