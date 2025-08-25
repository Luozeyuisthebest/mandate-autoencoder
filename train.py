import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import argparse
import os
from einops import rearrange
import torch
import torch.optim as optim
import numpy as np
import torch.nn.functional as F

def train_model(model, loader, loss_fn, optimizer, epochs, device):
    model.to(device)
    model.train()
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0
        for images, _ in loader:
            images = rearrange(images, 'b c h w -> b (c h w)').to(device)

            output = model(images)
            loss = loss_fn(output, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(loader):.6f}")

    torch.save(model.state_dict(), f"{model.__class__.__name__}.pth")
    print(f"Model saved as {model.__class__.__name__}.pth")

    return losses

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

def vqemaautoencoder_train(model, training_loader, data_variance, num_training_updates=15000, 
                           learning_rate=1e-3, device="cuda"):

    model = model.to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, amsgrad=False)

    train_res_recon_error = []
    train_res_perplexity = []

    for i in range(num_training_updates):
        data, _ = next(iter(training_loader))
        data = data.to(device)

        optimizer.zero_grad()
        vq_loss, data_recon, perplexity = model(data)

        recon_error = F.mse_loss(data_recon, data) / data_variance
        loss = recon_error + vq_loss
        loss.backward()
        optimizer.step()

        train_res_recon_error.append(recon_error.item())
        train_res_perplexity.append(perplexity.item())

        if (i + 1) % 100 == 0:
            print(f"{i+1} iterations")
            print(f"recon_error: {np.mean(train_res_recon_error[-100:]):.3f}")
            print(f"perplexity: {np.mean(train_res_perplexity[-100:]):.3f}\n")

    torch.save(model.state_dict(), "vqema_autoencoder.pth")
    return train_res_recon_error, train_res_perplexity


def setup_ddp(rank, world_size):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup_ddp():
    """Cleanup distributed training"""
    dist.destroy_process_group()

def train_model_ddp(rank, world_size, model, loader, loss_fn, optimizer, epochs, device):
    """Distributed version of train_model"""
    setup_ddp(rank, world_size)
    
    # Move model to current device and wrap with DDP
    model = model.to(rank)
    model = DDP(model, device_ids=[rank])
    
    # Use distributed sampler
    sampler = DistributedSampler(loader.dataset, num_replicas=world_size, rank=rank)
    ddp_loader = torch.utils.data.DataLoader(
        loader.dataset, 
        batch_size=loader.batch_size, 
        sampler=sampler,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory
    )
    
    # Call original training function
    losses = train_model(model, ddp_loader, loss_fn, optimizer, epochs, rank)
    
    cleanup_ddp()
    return losses

def vqemaautoencoder_train_ddp(rank, world_size, model, training_loader, data_variance, 
                              num_training_updates=15000, learning_rate=1e-3, device="cuda"):
    """Distributed version of vqemaautoencoder_train"""
    setup_ddp(rank, world_size)
    
    # Move model to current device and wrap with DDP
    model = model.to(rank)
    model = DDP(model, device_ids=[rank])
    
    # Use distributed sampler
    sampler = DistributedSampler(training_loader.dataset, num_replicas=world_size, rank=rank)
    ddp_loader = torch.utils.data.DataLoader(
        training_loader.dataset, 
        batch_size=training_loader.batch_size, 
        sampler=sampler,
        num_workers=training_loader.num_workers,
        pin_memory=training_loader.pin_memory
    )
    
    # Call original training function
    results = vqemaautoencoder_train(model, ddp_loader, data_variance, num_training_updates, learning_rate, rank)
    
    cleanup_ddp()
    return results

def multi_gpu_train(model, dataloader, loss_fn, optimizer, epochs, device="cuda", 
                   training_type="standard", data_variance=None, **kwargs):
    """
    Multi-GPU training wrapper that automatically detects available GPUs
    
    Args:
        training_type: "standard" for train_model, "vqema" for vqemaautoencoder_train
        **kwargs: Additional arguments for the specific training function
    """
    world_size = torch.cuda.device_count()
    
    if world_size <= 1:
        print("Single GPU training")
        if training_type == "standard":
            return train_model(model, dataloader, loss_fn, optimizer, epochs, device)
        elif training_type == "vqema":
            return vqemaautoencoder_train(model, dataloader, data_variance, **kwargs)
    else:
        print(f"Multi-GPU training detected: {world_size} GPUs")
        
        if training_type == "standard":
            mp.spawn(
                train_model_ddp,
                args=(world_size, model, dataloader, loss_fn, optimizer, epochs, device),
                nprocs=world_size,
                join=True
            )
        elif training_type == "vqema":
            mp.spawn(
                vqemaautoencoder_train_ddp,
                args=(world_size, model, dataloader, data_variance),
                nprocs=world_size,
                join=True
            )

