'''
Implement UNet architecture with 3D convolutional layers, residual blocks, and skip connections.

Initialization: kaiming_uniform_

configuration: user could specify the initial number of channels, the number of initial layers and global layers
'''

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock3D(nn.Module):
    """3D Residual Block with optional downsampling"""
    
    def __init__(self, in_channels, out_channels, stride=1, temporal_stride=1):
        super(ResidualBlock3D, self).__init__()
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3,
                              stride=(temporal_stride, stride, stride),
                              padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or temporal_stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1,
                         stride=(temporal_stride, stride, stride), bias=False),
                nn.BatchNorm3d(out_channels)
            )
    
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.shortcut(residual)
        out = self.relu(out)
        
        return out


class EncoderBlock(nn.Module):
    """Encoder block with residual blocks and downsampling"""
    
    def __init__(self, in_channels, out_channels, 
                 downsample_spatial=True, downsample_temporal=False):
        super(EncoderBlock, self).__init__()
        
        stride = 2 if downsample_spatial else 1
        temporal_stride = 2 if downsample_temporal else 1
        
        # First block with downsampling
        layers = [ResidualBlock3D(in_channels, out_channels, stride, temporal_stride)]
        
        # One additional residual block
        layers.append(ResidualBlock3D(out_channels, out_channels))
        
        self.blocks = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.blocks(x)


class DecoderBlock(nn.Module):
    """Decoder block with upsampling and skip connections"""
    
    def __init__(self, in_channels, out_channels, skip_channels,
                 upsample_spatial=True, upsample_temporal=False):
        super(DecoderBlock, self).__init__()
        
        self.upsample_spatial = upsample_spatial
        self.upsample_temporal = upsample_temporal
        
        # Upsampling layer
        scale_factor = []
        if upsample_temporal:
            scale_factor.append(2)
        else:
            scale_factor.append(1)
        
        if upsample_spatial:
            scale_factor.extend([2, 2])
        else:
            scale_factor.extend([1, 1])
        
        self.scale_factor = tuple(scale_factor)
        
        # Convolution to match channels after concatenation
        self.conv_concat = nn.Conv3d(in_channels + skip_channels, out_channels,
                                     kernel_size=1, bias=False)
        self.bn_concat = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Two residual blocks
        self.blocks = nn.Sequential(
            ResidualBlock3D(out_channels, out_channels),
            ResidualBlock3D(out_channels, out_channels)
        )
    
    def forward(self, x, skip):
        # Upsample
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='trilinear', 
                         align_corners=False)
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Match channels
        x = self.conv_concat(x)
        x = self.bn_concat(x)
        x = self.relu(x)
        
        # Process through residual blocks
        x = self.blocks(x)
        
        return x


class UNet3D(nn.Module):
    """
    3D UNet with residual blocks and skip connections
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        init_channels: Initial number of channels in the first layer
        depth: Depth of the UNet (number of downsampling/upsampling stages)
        downsample_temporal: Whether to downsample temporal dimension
    """
    
    def __init__(self, in_channels=3, out_channels=3, init_channels=64,
                 depth=4, downsample_temporal=True):
        super(UNet3D, self).__init__()
        
        self.depth = depth
        self.downsample_temporal = downsample_temporal
        
        # Initial convolution
        self.init_conv = nn.Sequential(
            nn.Conv3d(in_channels, init_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(init_channels),
            nn.ReLU(inplace=True)
        )
        
        # Encoder path
        self.encoders = nn.ModuleList()
        encoder_channels = [init_channels]
        
        current_channels = init_channels
        for i in range(depth):
            next_channels = current_channels * 2
            
            # Determine if we should downsample temporal dimension
            # Only downsample temporal in later layers
            downsample_temp = downsample_temporal and (i >= depth // 2)
            
            encoder = EncoderBlock(
                in_channels=current_channels,
                out_channels=next_channels,
                downsample_spatial=True,
                downsample_temporal=downsample_temp
            )
            self.encoders.append(encoder)
            encoder_channels.append(next_channels)
            current_channels = next_channels
        
        # Bottleneck (global layer with depth number of residual blocks)
        self.bottleneck = nn.Sequential(*[
            ResidualBlock3D(current_channels, current_channels)
            for _ in range(depth)
        ])
        
        # Decoder path
        self.decoders = nn.ModuleList()
        
        for i in range(depth):
            next_channels = current_channels // 2
            skip_channels = encoder_channels[-(i+2)]  # Corresponding encoder layer
            
            # Determine if we should upsample temporal dimension
            downsample_temp = downsample_temporal and (depth - 1 - i >= depth // 2)
            
            decoder = DecoderBlock(
                in_channels=current_channels,
                out_channels=next_channels,
                skip_channels=skip_channels,
                upsample_spatial=True,
                upsample_temporal=downsample_temp
            )
            self.decoders.append(decoder)
            current_channels = next_channels
        
        # Final convolution
        self.final_conv = nn.Conv3d(current_channels, out_channels, kernel_size=1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using kaiming_uniform_"""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape [B, C, T, H, W]
            
        Returns:
            Output tensor of shape [B, out_channels, T, H, W]
        """
        # Initial convolution
        x = self.init_conv(x)
        
        # Encoder path with skip connections
        skip_connections = [x]
        for encoder in self.encoders:
            x = encoder(x)
            skip_connections.append(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder path with skip connections
        for i, decoder in enumerate(self.decoders):
            skip = skip_connections[-(i+2)]  # Get corresponding skip connection
            x = decoder(x, skip)
        
        # Final convolution
        x = self.final_conv(x)
        
        return x


if __name__ == "__main__":
    # Test the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Testing UNet3D")
    print("=" * 60)
    
    # Create model with specified configuration
    model = UNet3D(
        in_channels=3,
        out_channels=3,
        init_channels=16,
        depth=4,
        downsample_temporal=True
    ).to(device)
    
    # Create test input [4, 3, 32, 256, 256]
    batch_size = 2
    x = torch.randn(batch_size, 3, 32, 256, 256).to(device)
    
    print(f"\nInput shape: {x.shape}")
    print(f"  - Batch size: {x.shape[0]}")
    print(f"  - Channels: {x.shape[1]}")
    print(f"  - Temporal: {x.shape[2]}")
    print(f"  - Height: {x.shape[3]}")
    print(f"  - Width: {x.shape[4]}")
    
    # Add forward hook to capture bottleneck features
    bottleneck_features = {}
    
    def hook_fn(module, input, output):
        bottleneck_features['shape'] = output.shape
        bottleneck_features['data'] = output
    
    # Register hook on bottleneck
    hook = model.bottleneck.register_forward_hook(hook_fn)
    
    # Forward pass
    output = model(x)
    
    # Print bottleneck information
    print(f"\nBottleneck feature shape: {bottleneck_features['shape']}")
    print(f"  - Batch size: {bottleneck_features['shape'][0]}")
    print(f"  - Channels: {bottleneck_features['shape'][1]}")
    print(f"  - Temporal: {bottleneck_features['shape'][2]}")
    print(f"  - Height: {bottleneck_features['shape'][3]}")
    print(f"  - Width: {bottleneck_features['shape'][4]}")
    print(f"  - Feature dimension: {bottleneck_features['shape'][1]} × {bottleneck_features['shape'][2]} × {bottleneck_features['shape'][3]} × {bottleneck_features['shape'][4]} = {bottleneck_features['shape'][1] * bottleneck_features['shape'][2] * bottleneck_features['shape'][3] * bottleneck_features['shape'][4]:,}")
    
    # Print output information
    print(f"\nOutput shape: {output.shape}")
    print(f"  - Batch size: {output.shape[0]}")
    print(f"  - Channels: {output.shape[1]}")
    print(f"  - Temporal: {output.shape[2]}")
    print(f"  - Height: {output.shape[3]}")
    print(f"  - Width: {output.shape[4]}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"  - Total parameters: {total_params:,}")
    print(f"  - Trainable parameters: {trainable_params:,}")
    
    # Remove hook
    hook.remove()
    
    print("\n" + "=" * 60)
    print("Test passed successfully!")
