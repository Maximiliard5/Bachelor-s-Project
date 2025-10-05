import os
import time
import numpy as np
import glob
import onnx
import matplotlib.pyplot as plt
import cv2 as cv
import json,re
import random
import shutil
from typing import List, Optional
from skimage.restoration import inpaint_biharmonic
import torch
import torch.fft as fft
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from torch.utils.data import Dataset, DataLoader
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from torchvision.transforms.functional import to_tensor
from torchvision.transforms import functional as TF
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights

device='cuda' if torch.cuda.is_available() else 'cpu'
print(device)
torch.backends.cudnn.benchmark = True

weights_raft=Raft_Large_Weights.DEFAULT
raft=raft_large(weights=weights_raft).to(device).eval()
raft_preprocess = weights_raft.transforms()

weights_seg=DeepLabV3_ResNet101_Weights.DEFAULT
seg_model=deeplabv3_resnet101(weights=weights_seg).to(device).eval()

class ChanLayerNorm(nn.Module):
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)  # [N, 1, H, W]
        var = x.var(dim=1, keepdim=True, unbiased=False)  # [N, 1, H, W]
        # Normalize
        x_hat = (x - mu) / torch.sqrt(var + self.eps)
        # Scale & shift
        return x_hat * self.gamma + self.beta

# Video Stabilization Network

class StabilizationNet(nn.Module):
    def __init__(self, num_input_flows=20, num_output_warps=19):
        super().__init__()

        in_channels = num_input_flows*2
        out_channels = num_output_warps*2

        # Encoder

        self.conv1_1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(64),
            nn.ReLU(inplace=True)
        )

        self.conv1_2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            ChanLayerNorm(128),
            nn.ReLU(inplace=True)
        )

        self.conv2_1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(128),
            nn.ReLU(inplace=True)
        )

        self.conv2_2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            ChanLayerNorm(256),
            nn.ReLU(inplace=True)
        )

        self.conv3_1 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(256),
            nn.ReLU(inplace=True)
        )

        self.conv3_2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(256),
            nn.ReLU(inplace=True)
        )

        self.conv3_3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            ChanLayerNorm(512),
            nn.ReLU(inplace=True)
        )

        # Dilated convs
        self.conv4_1 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=2, dilation=2),
            ChanLayerNorm(512),
            nn.ReLU(inplace=True)
        )

        self.conv4_2 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=2, dilation=2),
            ChanLayerNorm(512),
            nn.ReLU(inplace=True)
        )

        self.conv4_3 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=2, dilation=2),
            ChanLayerNorm(512),
            nn.ReLU(inplace=True)
        )

        # Decoder

        #up1: conv4_3 + conv3_3
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(512+512, 256, kernel_size=4, stride=2, padding=1),
            ChanLayerNorm(256),
            nn.ReLU(inplace=True)
        )

        self.conv5_2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(256),
            nn.ReLU(inplace=True)
        )

        self.conv5_3 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(256),
            nn.ReLU(inplace=True)
        )

        #up2: conv5_3 + conv2_2

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256+256, 128, kernel_size=4, stride=2, padding=1),
            ChanLayerNorm(128),
            nn.ReLU(inplace=True)
        )

        self.conv6_2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(128),
            nn.ReLU(inplace=True)
        )

        #up3: conv6_2 + conv1_2

        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128+128, 64, kernel_size=4, stride=2, padding=1),
            ChanLayerNorm(64),
            nn.ReLU(inplace=True)
        )

        self.conv7_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            ChanLayerNorm(64),#aici
            nn.ReLU(inplace=True)#aici
        )

        self.conv7_3 = nn.Conv2d(64, out_channels, kernel_size=1, stride=1)

    def forward(self, x):
        #Encoder
        c1 = self.conv1_1(x)
        c1_2 = self.conv1_2(c1)
        c2 = self.conv2_1(c1_2)
        c2_2 = self.conv2_2(c2)
        c3 = self.conv3_1(c2_2)
        c3_2 = self.conv3_2(c3)
        c3_3 = self.conv3_3(c3_2)
        c4_1 = self.conv4_1(c3_3)
        c4_2 = self.conv4_2(c4_1)
        c4_3 = self.conv4_3(c4_2)
        #Decoder
        up1_in = torch.cat([c4_3, c3_3], dim=1)
        d5 = self.up1(up1_in)
        d5 = self.conv5_2(d5)
        d5 = self.conv5_3(d5)
        up2_in = torch.cat([d5, c2_2], dim=1)
        d6 = self.up2(up2_in)
        d6 = self.conv6_2(d6)
        up3_in = torch.cat([d6, c1_2], dim=1)
        d7 = self.up3(up3_in)
        d7 = self.conv7_2(d7)
        out = self.conv7_3(d7)
        out = torch.tanh(out)#aici
        return out

class VideoStabDataset(Dataset):
    def __init__(self,index_json,img_size=(360,640),augment=True):
        with open(index_json,'r') as f:
            self.index=json.load(f)

        self.segments=[]

        for folder, segs in self.index.items():
            for seg in segs:
                self.segments.append(seg)
        self.img_size=img_size
        self.augment=augment

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        # 1) Load 21 frames
        seg=self.segments[idx]
        frames = [cv.imread(fn) for fn in seg]

        # 2) resize all
        H,W = self.img_size
        frames = [cv.resize(f,(W,H), interpolation=cv.INTER_AREA) for f in frames]

        # 4) perturb middle frames 1->19
        if self.augment:
            frames = perturb_frames(frames)

        # lets train the model without 'removing' large motions
        # 3) remove large motion
        stabilized_frames = stabilize_segment(frames, method='ORB',debug=False)

        # 5) for each consecutive pair of frames compute RAFT flow
        flows = []
        for i in range(len(stabilized_frames)-1):
            rgb1 = stabilized_frames[i][...,::-1].copy()
            rgb2 = stabilized_frames[i+1][...,::-1].copy()
            flow = generate_optical_flow(rgb1, rgb2)

            # 6) generate mask & inpaint
            mask = generate_mask(stabilized_frames[i], flow)
            flow_filled = inpaint_flow(flow, mask)
            flows.append(flow_filled)

        # Stack into (T=20, 2, H, W)
        flows = np.stack(flows, axis=0).transpose(0,3,1,2).astype(np.float32)

        inpainted_flows = torch.from_numpy(flows)
        # network input is concat over channel: [2T,H,W]
        inp = inpainted_flows.reshape(-1, H, W)
        return inp, inpainted_flows

"""Loss function"""
# Motion consistency loss Lm (Eq. 6)
def motion_consistency_loss(warp_fields: torch.Tensor,
                            inpainted_flows: torch.Tensor) -> torch.Tensor:
    """
    warp_fields: [B, T, 2, H, W] predicted per-pixel warp vectors Wn
    inpainted_flows: [B, T, 2, H, W] input optical flows Fn_hat
    returns: scalar Lm = sum||(p+Wn) - (q+Wn+1)||^2 over all pixels & frames
    with true bilinear sampling of Wn+1 at the fractional coords q.
    """
    B, T, _, H, W = warp_fields.shape
    device = warp_fields.device

    # build pixel grid p [H,W,2]
    ys = torch.arange(H, device=device)
    xs = torch.arange(W, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    p = torch.stack((gx, gy), dim=-1).float()  # [H, W, 2]

    # convert p to shape [1, 2, H, W] correctly (channel-first)
    p_tensor = p.permute(2, 0, 1).unsqueeze(0)  # [1, 2, H, W]

    loss = torch.tensor(0.0, device=device)
    for t in range(T-1):
        Wn   = warp_fields[:, t]   # [B,2,H,W]
        Wn1  = warp_fields[:, t+1] # [B,2,H,W]
        Fn   = inpainted_flows[:, t]# [B,2,H,W]

        # p_hat = p + Wn -> [B,H,W,2]
        p_hat = (p_tensor + Wn).permute(0, 2, 3, 1)

        # q = p + Fn_hat -> [B,H,W,2]
        q = (p_tensor + Fn).permute(0, 2, 3, 1)

        # Normalize q to [-1,1] for grid_sample
        #   grid_x maps to width axis, grid_y to height axis
        grid_x = (q[..., 0] / (W - 1)) * 2 - 1  # [B,H,W]
        grid_y = (q[..., 1] / (H - 1)) * 2 - 1  # [B,H,W]

        grid = torch.stack((grid_x, grid_y), dim=-1)  # [B, H, W, 2]

        # Bilinear sample Wn1 at coords q
        sampled = F.grid_sample(
            Wn1,                # [B,2,H,W]
            grid,               # [B,H,W,2]
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )  # -> [B,2,H,W]

        # bring sampled to [B,H,W,2]
        sampled = sampled.permute(0, 2, 3, 1)

        # q_hat = q + sampled
        q_hat = q + sampled  # [B,H,W,2]

        diff = p_hat - q_hat
        loss = loss + diff.pow(2).sum()

    # average over all terms
    return loss / (B * (T-1) * H * W)

# Ls
def spatial_smoothness_loss(warp_fields: torch.Tensor) -> torch.Tensor:
    """
    warp_fields: a tensor of shape [B, T, 2, H, W] representing
                 predicted warp vectors (Wx, Wy) for each batch b and frame n.

    Returns: a scalar = the mean of squared neighbor‐differences over all
             batch, time, and pixels.  Encourages each pixel's 2‐vector
             to be close to its immediate neighbors.
    """
    B, T, C, H, W = warp_fields.shape

    # 1) Vertical neighbor‐differences: W[..., :, y+1, x] - W[..., :, y, x]
    vert_diff = warp_fields[:, :, :, 1:H, :] - warp_fields[:, :, :, 0:H-1, :]
    #    shape: [B, T, 2, H-1, W]

    # 2) Horizontal neighbor‐differences: W[..., :, y, x+1] - W[..., :, y, x]
    horiz_diff = warp_fields[:, :, :, :, 1:W] - warp_fields[:, :, :, :, 0:W-1]
    #    shape: [B, T, 2, H, W-1]

    # Now compute squared‐norm of each 2‐vector difference, and sum over “2” dimension
    # (channel dimension) before summing everything.
    vert_loss = (vert_diff.pow(2).sum(dim=2)).sum()   # sum over B, T, (H-1), W
    horiz_loss = (horiz_diff.pow(2).sum(dim=2)).sum() # sum over B, T, H, (W-1)

    total = vert_loss + horiz_loss
    # Normalize by total number of (b,n,y,x) pixels, so scale is comparable to Lm:
    normalizer = B * T * H * W
    return total / normalizer

def visualize_fft_debug(warp_fields, Ghat):
    # Take the first warp field [2, H, W]
    sample_warp = warp_fields[0, 1]  # [2, H, W]
    fft_result = torch.fft.fft2(sample_warp, norm='ortho')
    magnitude = torch.abs(fft_result)

    # Compute individual and combined magnitudes
    mag_x = torch.fft.fftshift(torch.log(magnitude[0] + 1e-4)).cpu().detach().numpy()
    mag_y = torch.fft.fftshift(torch.log(magnitude[1] + 1e-4)).cpu().detach().numpy()
    mag_combined = torch.fft.fftshift(torch.log(magnitude.norm(dim=0) + 1e-4)).cpu().detach().numpy()

    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    axs[0].imshow(Ghat[0, 0].cpu(), cmap='jet')
    axs[0].set_title("Inverted Gaussian Mask (Ĝ)")

    axs[1].imshow(mag_x, cmap='magma')
    axs[1].set_title("FFT Magnitude (x displacement)")

    axs[2].imshow(mag_y, cmap='magma')
    axs[2].set_title("FFT Magnitude (y displacement)")

    axs[3].imshow(mag_combined, cmap='magma')
    axs[3].set_title("Combined FFT Magnitude")

    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


# Frequency-domain regularization loss Lf
def frequency_domain_loss(warp_fields: torch.Tensor,
                          sigma: float = 3.0) -> torch.Tensor:
    """
    warp_fields: [B, T, 2, H, W] predicted per-pixel warp vectors
    sigma: Gaussian blur sigma in freq. domain
    returns: scalar L𝒻 = sum||GG_hat · FFT(Wn)||^2
    """
    B, T, C, H, W = warp_fields.shape
    device = warp_fields.device

    # build inverted Gaussian G_hat [1,1,H,W]
    fy = fft.fftfreq(H, d=1.0)
    fx = fft.fftfreq(W, d=1.0)
    grid_y, grid_x = torch.meshgrid(fy, fx, indexing='ij')  # [H, W]

    G = torch.exp(-(grid_x ** 2 + grid_y ** 2) / (2 * sigma ** 2))
    G = fft.fftshift(G)
    Ghat = 1.0 - G
    Ghat = (Ghat - Ghat.min()) / (Ghat.max() - Ghat.min())  # Now in [0, 1]
    Ghat = Ghat.view(1, 1, H, W).to(device)

    # take frames 1..T-1, merge batch & time dims, keep the 2 channels
    Wn = warp_fields[:,1:-1].reshape(-1, C, H, W)  # [B*T,2,H,W] (now 21 cause we added W1 and W21)
    F = fft.fft2(Wn, norm='ortho')  # same shape, complex
    mag = torch.abs(F)
    mag = fft.fftshift(mag)
    mag = mag / (mag.amax(dim=(-2, -1), keepdim=True) + 1e-8)

    weighted = mag * Ghat  # broadcast over batch & channel
    loss = (weighted ** 2).sum()

    if False:
        visualize_fft_debug(warp_fields, Ghat)

    return loss

def train():
    # 1) Set up
    model = StabilizationNet(num_input_flows=20, num_output_warps=19).to(device)

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.99))

    # data
    dataset = VideoStabDataset('Results/segments_index.json', img_size=(360,640), augment=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)

    # train schedule
    total_phase1 = 10_000
    total_phase2 = 5_000
    total_iters = total_phase1 + total_phase2
    global_iter = 0

    t_start = time.time()

    loss_history=[]
    lm_history=[]
    ls_history=[]
    grad_norm_history = []

    # 2) loop
    while global_iter < total_iters:
        for inp, inpainted_flows_init in loader:
            global_iter += 1
            print(f"Starting iter {global_iter:05d}…", flush=True)

            inp = inp.to(device) # [B, 2T, H, W]
            inpainted_flows = inpainted_flows_init.to(device) # [B, T, 2, H, W]


            warp_init = model(inp) # [B, 2(T-1), H, W]

            B,C,H,W = warp_init.shape
            T_in = inpainted_flows.shape[1]
            T_out = T_in-1
            warp_19 = warp_init.reshape(B, T_out, 2, H, W) # [B, 19, 2, H, W]

            W0 = torch.zeros((B, 1, 2, H, W), device=warp_19.device)
            W_end = torch.zeros((B, 1, 2, H, W), device=warp_19.device)

            warp=torch.cat([W0, warp_19, W_end], dim=1)

            if global_iter == 2500:
                for g in optimizer.param_groups:
                    g['lr'] = 1e-5

            if global_iter < total_phase1:
                Lm = motion_consistency_loss(warp, inpainted_flows)
                #Lf = frequency_domain_loss(warp)
                #Lf = torch.tensor(0.0, device=device)
                Ls=spatial_smoothness_loss(warp_19)
                loss = Lm + 10.0 * Ls

            else:
                Lm = motion_consistency_loss(warp, inpainted_flows)
                Ls = torch.tensor(0.0, device=device)
                loss = Lm

            optimizer.zero_grad()

            loss.backward()

            total_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm_sq += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm_sq ** 0.5
            grad_norm_history.append(total_norm)

            optimizer.step()

            loss_history.append(loss.item())
            lm_history.append(Lm.item())
            ls_history.append(Ls.item())

            # logging
            #print the first 10 for testing
            if global_iter <10 or global_iter % 10 == 0:
                t_now = time.time()
                elapsed = t_now - t_start
                avg_per_it = elapsed / (global_iter + 1)
                remaining = total_iters - (global_iter + 1)
                eta_sec = remaining * avg_per_it

                hrs = int(eta_sec // 3600)
                mins = int((eta_sec % 3600) // 60)
                secs = int(eta_sec % 60)

                phase = 1 if global_iter < total_phase1 else 2
                print(f"Iter {global_iter:05d} Phase {phase} "
                      f"L_m: {Lm.item():.5f}  L_f: {10*Ls.item():.5f}  "
                      f"Loss: {loss.item():.5f}  " 
                      f"Avg mag 1 Warp: {warp[0,1].norm(dim=0).mean().item()}  "
                      f"Avg mag all Warp: {warp[:, 1:-1].norm(dim=2).mean().item()}  "
                      f"Grad_norm: {total_norm}"
                      f"ETA {hrs}h{mins:02d}m{secs:02d}s")

            # checkpoint every 1000 iterations
            if global_iter and global_iter % 1000 == 0:
                ckpt = {
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'iteration': global_iter,
                }
                torch.save(ckpt, f'Results/stab_inter{global_iter}.pth')
                print(f'Saved checkpoint: Results/stab_inter{global_iter}.pth')

            if global_iter <=10:
                plot_input_output(inpainted_flows_init, warp_init, num_frames=1, title=global_iter)

            if global_iter % 100 == 0 and global_iter > 0:

                plot_input_output(inpainted_flows_init, warp_init, num_frames=1, title=global_iter)

                plt.figure(figsize=(8, 3))
                plt.plot(loss_history, label="Total Loss")
                plt.plot(lm_history, label="L_m (Motion Loss)")
                plt.plot([10 * l for l in ls_history], label="10 × L_s (Spatial Loss)")
                plt.yscale('log')
                plt.title(f"Loss at Iter {global_iter}")
                plt.xlabel("Iterations")
                plt.ylabel("Loss (log scale)")
                plt.grid(True)
                plt.legend()
                plt.tight_layout()
                plt.savefig(f"Results/LOSS/loss_iter_{global_iter}.png")
                plt.close()

                plt.figure(figsize=(8, 3))
                plt.plot(grad_norm_history, label="Grad Norm")  # <— add this
                plt.yscale('log')
                plt.title(f"Grad Norm @ Iter {global_iter}")
                plt.xlabel("Iterations")
                plt.ylabel("Value (log scale)")
                plt.grid(True)
                plt.legend()
                plt.tight_layout()
                plt.savefig(f"Results/LOSS/gradnorm_iter_{global_iter}.png")
                plt.close()

            if global_iter >= total_phase1 + total_phase2:
                break
        if global_iter >= total_phase1 + total_phase2:
            break

    torch.save(model.state_dict(), f'Results/stab_final.pth')
    print('Training complete!!!')
    return loss_history

"""Generate Noisy Data"""
def perturb_frames(frames,scale_range=(0.99,1.01),translation_range=(-0.008,0.008),rotation_range=(-0.5,0.5),shear_range=(-0.5,0.5)):
    h,w=frames[0].shape[:2]
    out=[frames[0]]

    for frame in frames[1:-1]:
        s=random.uniform(*scale_range)
        tx = random.uniform(*translation_range) * w
        ty = random.uniform(*translation_range) * h
        ang = random.uniform(*rotation_range)
        sh = random.uniform(*shear_range)

        # rotation + scale around center
        M = cv.getRotationMatrix2D((w / 2, h / 2), ang, s)
        # apply translation
        M[0, 2] += tx
        M[1, 2] += ty

        # apply shear in x direction
        shx = np.tan(np.deg2rad(sh))
        Shear = np.array([[1, shx, 0],
                          [0, 1, 0]], dtype=np.float32)
        # combine: first M, then Shear
        M_combined = Shear @ np.vstack([M, [0, 0, 1]])
        M_affine = M_combined[:2, :]

        perturbed = cv.warpAffine(
            frame, M_affine, (w, h),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT
        )
        out.append(perturbed)

    out.append(frames[-1])  # keep last frame unchanged
    return out

def extract_frames(video_path: str, output_dir: str, prefix: str = "frame", ext: str = "jpg"):
    """
    Reads a video file and saves each frame as an image in the specified output directory.

    Args:
        video_path (str): Path to the input video file.
        output_dir (str): Directory where extracted frames will be saved.
        prefix (str): Prefix for the saved frame filenames (default: "frame").
        ext (str): Image file extension/format (e.g. "jpg", "png") (default: "jpg").

    Example:
        extract_frames("input_video.mp4", "output_frames/")
        → Will write:
            output_frames/frame00001.jpg
            output_frames/frame00002.jpg
            ...
    """
    # Make sure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path!r}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Construct filename with zero-padded index
        filename = f"{prefix}{frame_idx:05d}.{ext}"
        filepath = os.path.join(output_dir, filename)

        # Save the frame as an image
        cv.imwrite(filepath, frame)
        frame_idx += 1

    cap.release()
    print(f"Saved {frame_idx} frames to {output_dir}")


"""Data Loading Functions"""
class Config:
    base_video_path='real-state-10k-main/transcode'
    output_video_path='Results'
    
def plot_img(frame,title="Image"):
    rgb=cv.cvtColor(frame,cv.COLOR_BGR2RGB)
    plt.figure(figsize=(6,4))
    plt.imshow(rgb)
    plt.axis('off')
    plt.title(title)
    plt.show()

def plot_mask(mask,title="Mask"):
    plt.figure(figsize=(6, 4))
    # if boolean, convert to int
    m = mask.astype(np.uint8) * 255
    plt.imshow(m, cmap='gray', vmin=0, vmax=255)
    plt.axis('off')
    plt.title(title)
    plt.show()
    
def flow_to_hsv(flow):
    mag,ang=cv.cartToPolar(flow[...,0],flow[...,1],angleInDegrees=True)
    hsv=np.zeros((*flow.shape[:2],3),np.uint8)
    hsv[...,0]=ang/2
    hsv[...,1]=255
    hsv[...,2]=np.clip(mag*8,0,255).astype(np.uint8)
    return cv.cvtColor(hsv,cv.COLOR_HSV2BGR)


def plot_flow_vectors(flow, step=20, background=None, scale=None, title="Flow vectors"):
    """
    Plot optical flow vectors on a subsampled grid.

    Parameters:
    - flow: np.ndarray of shape (H, W, 2)
    - step: int, subsampling step size
    - background: np.ndarray or None, optional grayscale/RGB background image
    - scale: float, scale of the arrows (used for display only)
    - title: str, plot title
    """
    H, W, _ = flow.shape
    Y, X = np.mgrid[0:H:step, 0:W:step]

    u = flow[::step, ::step, 0]
    v = flow[::step, ::step, 1]

    magnitude = np.sqrt(u ** 2 + v ** 2)
    mask = magnitude > 1e-5  # filter out (0, 0) or near-zero vectors

    X = X[mask]
    Y = Y[mask]
    u = u[mask]
    v = v[mask]

    plt.figure(figsize=(10, 8))
    if background is not None:
        if background.ndim == 3:
            plt.imshow(background)
        else:
            plt.imshow(background, cmap='gray')
    else:
        plt.gca().invert_yaxis()

    plt.quiver(X, Y, u, v, color='red', angles='xy', scale_units='xy', scale=scale, width=0.003)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

def plot_input_output(inpainted_flows, warp, num_frames=1, step=10, scale=0.05, save_dir="Results/VIS", title='', debug=False):
    """
    Plot and optionally save side-by-side vector field comparisons.

    Args:
        inpainted_flows (torch.Tensor): [1, 20, 2, H, W]
        warp (torch.Tensor): [1, 38, H, W] (2 × 19 warps)
        num_frames (int): How many flow/warp pairs to plot
        step (int): Quiver grid step size
        scale (float): Quiver arrow scaling
        save_dir (str): Directory to save output plots
    """
    os.makedirs(save_dir, exist_ok=True)

    warp_mag = torch.norm(warp[0], dim=1)  # shape: [19, H, W]

    # Unpack batch dimension
    inpainted_flows = inpainted_flows[0]  # [20, 2, H, W]
    warp = warp[0].reshape(19, 2, *warp.shape[2:])  # [19, 2, H, W]

    def normalize_quiver(u, v, target_max=1.0):
        mag = np.sqrt(u ** 2 + v ** 2)
        max_mag = np.max(mag)
        if max_mag > 0:
            u = u / max_mag * target_max
            v = v / max_mag * target_max
        return u, v

    T = min(num_frames, warp.shape[0])
    for i in range(T):
        flow = inpainted_flows[i]
        pred = warp[i]

        u1, v1 = flow[0].detach().cpu().numpy(), flow[1].detach().cpu().numpy()
        u2, v2 = pred[0].detach().cpu().numpy(), pred[1].detach().cpu().numpy()
        H, W = u1.shape

        Y, X = np.mgrid[0:H:step, 0:W:step]
        uu1 = u1[::step, ::step]
        vv1 = v1[::step, ::step]
        uu2 = u2[::step, ::step]
        vv2 = v2[::step, ::step]

        # Normalize for consistent appearance
        uu1, vv1 = normalize_quiver(uu1, vv1)
        uu2, vv2 = normalize_quiver(uu2, vv2)

        mag1 = np.sqrt(uu1**2 + vv1**2)
        mag2 = np.sqrt(uu2**2 + vv2**2)

        mask1 = mag1 > 1e-5
        mask2 = mag2 > 1e-5

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].quiver(X[mask1], Y[mask1], uu1[mask1], vv1[mask1],
                       color='red', angles='xy', scale_units='xy', scale=scale, width=0.003)
        axes[0].invert_yaxis()
        axes[0].set_title(f'Input Flow {title}')
        axes[0].axis('off')

        axes[1].quiver(X[mask2], Y[mask2], uu2[mask2], vv2[mask2],
                       color='orange', angles='xy', scale_units='xy', scale=scale, width=0.003)
        axes[1].invert_yaxis()
        axes[1].set_title(f'Predicted Warp {title}')
        axes[1].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"flow_vs_warp_{title}.png"))
        if debug:
            plt.show()
        plt.close()

def plot_frame_comparison(stable_frames, noisy_frames, save_dir="Results/VIS", title='', debug=False):
    """
    Plot and save a grid of frames comparing stable vs noisy video sequences.

    Args:
        stable_frames (List[np.ndarray]): List of stable frames, each shape (H, W, 3)
        noisy_frames (List[np.ndarray]): List of noisy frames, each shape (H, W, 3)
        save_dir (str): Directory to save output plot
        title (str): Used for the filename
        debug (bool): If True, displays the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    num_frames = min(len(stable_frames), len(noisy_frames))
    fig, axes = plt.subplots(2, num_frames, figsize=(num_frames * 2, 4))

    for i in range(num_frames):
        axes[0, i].imshow(cv.cvtColor(stable_frames[i], cv.COLOR_BGR2RGB))
        axes[0, i].axis('off')
        axes[0, i].set_title(f"Stable {i}")

        axes[1, i].imshow(cv.cvtColor(noisy_frames[i], cv.COLOR_BGR2RGB))
        axes[1, i].axis('off')
        axes[1, i].set_title(f"Noisy {i}")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"frame_comparison_{title}.png"))
    if debug:
        plt.show()
    plt.close()

    
def load_video(video_path):
    assert os.path.exists(video_path), f"File not found: {video_path}"
    print("Opening:", video_path)
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cv.VideoCapture failed to open {video_path!r}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames.append(frame)
    cap.release()
    return frames


def load_video_frames(folder_path):
    frames=[]
    def extract_number(filename):
        return int(os.path.splitext(filename)[0])
    
    filenames=[f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')]
    filenames.sort(key=extract_number)
    
    for filename in filenames:
        filepath=os.path.join(folder_path,filename)
        frame=cv.imread(filepath)
        if frame is not None:
            frames.append(frame)
    return frames

def write_video(frames,output_path,fps=30):
    h,w,_=frames[0].shape
    fourcc=cv.VideoWriter_fourcc(*'mp4v')
    writer=cv.VideoWriter(output_path,fourcc,fps,(w,h))
    for frame in frames:
        writer.write(frame)
    writer.release()
    
def create_and_visualize_video(frames, output_path=Config.output_video_path, fps=30, save=False):
    if not frames:
        print("No frames provided to create a video")
        return

    h, w, _ = frames[0].shape

    if save:
        if output_path is None:
            print("Error: output_path must be provided if save is True.")
            return

        # Make sure the directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        fourcc = cv.VideoWriter_fourcc(*'mp4v')
        video_writer = cv.VideoWriter(output_path, fourcc, fps, (w, h))
        for frame in frames:
            video_writer.write(frame)
        video_writer.release()
        print(f"Video successfully saved to {output_path}")

    print("Displaying video. Press 'q' to exit.\n\n")

    # Loop playback until 'q' is pressed:
    while True:
        for frame in frames:
            cv.imshow('Video Playback', frame)
            key = cv.waitKey(int(1000 / fps)) & 0xFF
            if key == ord('q'):
                cv.destroyAllWindows()
                return

def plot_loss(loss_history):
    """Call this after training to visualize your curve."""
    plt.figure(figsize=(8,4))
    plt.plot(loss_history, linewidth=1)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def extract_21_frames(video_path,max_per_segment=21,pixel_jump_thresh=30.0,show=False):
    all_frames=load_video_frames(video_path)
    segments=[]
    current_segment=[]
    i=0
    while i<len(all_frames)-1:
        current_segment=[all_frames[i]]
        jump_found=False
        
        for j in range(1,max_per_segment):
            if i+j>=len(all_frames):
                break
            
            prev_frame=all_frames[i+j-1]
            curr_frame=all_frames[i+j]
            
            diff=cv.absdiff(curr_frame, prev_frame)
            mean_diff=np.mean(diff)
            
            if mean_diff>pixel_jump_thresh and show:
                print(f'Jump detected at frame {i+1} (diff={mean_diff}')
                plot_img(prev_frame,f'Prev_frame{i}')
                plot_img(curr_frame,f'curr_frame{i+1}')
                plot_img(diff,'diff')
                jump_found=True
                break
            
            current_segment.append(curr_frame)
            
        if not jump_found and len(current_segment)==max_per_segment:
            segments.append(current_segment)
            
        i=i+j+1 if jump_found else i+max_per_segment
        
    print(f'Extracted {len(segments)} valid 21 - frame segments from {video_path}')
    return segments


def visualize_segments(
    json_path: str,
    folders_to_view: Optional[List[str]] = None,
    segments_per_folder: Optional[int] = None
):
    """
    Load the index at `json_path` and plot segments for:
      - each folder in `folders_to_view` (if given), otherwise all folders in the file
      - up to `segments_per_folder` segments per folder (None = show all)
    """
    with open(json_path, 'r') as f:
        segments_index = json.load(f)

    # Decide which folders to iterate
    if folders_to_view:
        missing = [f for f in folders_to_view if f not in segments_index]
        if missing:
            raise ValueError(f"Folders not found in JSON: {missing}")
        folder_list = folders_to_view
    else:
        folder_list = list(segments_index.keys())

    for folder in folder_list:
        segs = segments_index[folder]
        total = len(segs)
        to_show = total if segments_per_folder is None else min(total, segments_per_folder)

        print(f"\n=== Folder '{folder}': {total} segments (displaying first {to_show}) ===")

        for seg_i in range(to_show):
            segment = segs[seg_i]
            # 4 rows × 5 cols = 20
            fig, axes = plt.subplots(4, 5, figsize=(12, 9))
            fig.suptitle(f"{folder} — segment #{seg_i+1}", fontsize=16)

            for frame_idx, frame_path in enumerate(segment):
                fp = os.path.normpath(frame_path)
                img = cv.imread(fp)
                if img is None:
                    axes[frame_idx//5, frame_idx%5].text(
                        0.5, 0.5, "Missing", ha='center', va='center'
                    )
                else:
                    rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
                    axes[frame_idx//5, frame_idx%5].imshow(rgb)
                axes[frame_idx//5, frame_idx%5].axis('off')

            plt.tight_layout(rect=[0,0,1,0.96])
            plt.show()

                
"""Feature Matching and Removing Large Motions"""
def detect_and_match(prev_gray,curr_gray,method='ORB'):
    if method=='ORB':
        detector=cv.ORB_create(1000)
    else:
        detector=cv.AKAZE_create()
        
    kp1,des1=detector.detectAndCompute(prev_gray,None)
    kp2,des2=detector.detectAndCompute(curr_gray,None)
    
    if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
        # force empty matches → upstream will see pts1.shape[0] < 3 and do identity
        return np.zeros((0,2), np.float32), np.zeros((0,2), np.float32)
    
    matcher=cv.BFMatcher(cv.NORM_HAMMING if method=='ORB' else cv.NORM_L2, crossCheck=True)
    
    matches=matcher.match(des1,des2)
    
    matches=sorted(matches,key=lambda m: m.distance)[:500]
    
    pts1=np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2=np.float32([kp2[m.trainIdx].pt for m in matches])
    
    return pts1,pts2

def decompose_affine(M):
    a,b,tx=M[0]
    c,d,ty=M[1]
    
    da=np.arctan2(c,a)
    
    return tx,ty,da

def smooth(trajectory,window_size=20):
    N,D=trajectory.shape
    smoothed=np.zeros_like(trajectory)
    
    half=window_size//2
    kernel = np.ones(window_size, dtype=np.float32) / window_size
    
    for d in range(D):
        curve=trajectory[:,d]
        
        padded=np.pad(curve,(half,window_size-half-1),mode='edge')
       
        smoothed[:,d]=np.convolve(padded,kernel,mode='valid')
        
    return smoothed

def affine_from_params(dx,dy,da):
    a=np.cos(da)
    b=np.sin(da)
    return np.array([[a,-b,dx],
                     [b,a,dy]],dtype=np.float32)

def stabilize_segment(frames,method='ORB',debug=False):
    
    #1) Estimate per pair transforms
    transforms=[]
    shown=False
    for i in range(1,len(frames)):
        prev=frames[i-1]
        curr=frames[i]
        prev_gray=cv.cvtColor(prev, cv.COLOR_BGR2GRAY)
        curr_gray=cv.cvtColor(curr,cv.COLOR_BGR2GRAY)
        
        #detet and match
        pts1, pts2 = detect_and_match(prev_gray, curr_gray, method)
        if len(pts1) < 3:
            # not enough points → identity transform
            transforms.append((0.0, 0.0, 0.0))
            continue
        else:
            M, inliers = cv.estimateAffinePartial2D(
                pts1, pts2,
                method=cv.RANSAC,
                ransacReprojThreshold=3
            )
        if M is None:
            M=np.eye(2,3,dtype=np.float32)
            
        transforms.append(decompose_affine(M))
        
        if debug and not shown:
            detector=cv.ORB_create(200) if method=='ORB' else cv.AKAZE_create()
            kp1,des1=detector.detectAndCompute(prev_gray,None)
            kp2,des2=detector.detectAndCompute(curr_gray,None)
            matcher=cv.BFMatcher(
                cv.NORM_HAMMING if method=='ORB' else cv.NORM_L2,
                crossCheck=True
                )
            matches=matcher.match(des1,des2)
            matches=sorted(matches,key=lambda m: m.distance)[:50]

            # Show matches before RANSAC
            vis=cv.drawMatches(
                prev,kp1,curr,kp2,matches,None,flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            
            plt.figure(figsize=(16,12))
            plt.imshow(cv.cvtColor(vis,cv.COLOR_BGR2RGB))
            plt.title(f'Top 50 feature matches (method={method})')
            plt.axis('off')
            plt.show()
            shown = True


            
    transforms=np.array(transforms,dtype=np.float32)
    trajectory=transforms.cumsum(axis=0)
    smoothed=smooth(trajectory,window_size=15)
    corrections=smoothed-trajectory

    #2) Warp each frame by its correction
    h,w=frames[0].shape[:2]
    output=[frames[0]]
    for i,frame in enumerate(frames[1:],start=1):
        dx,dy,da=corrections[i-1]
        M=affine_from_params(dx, dy, da)
        out = cv.warpAffine(frame, M, (w,h),
                             flags=cv.INTER_LINEAR,
                             borderMode=cv.BORDER_REFLECT)
        output.append(out)
    return output

""" Optical flow field generation"""

def generate_optical_flow(img1,img2):
    img1=to_tensor(img1).unsqueeze(0).to(device)
    img2=to_tensor(img2).unsqueeze(0).to(device)

    img1,img2=raft_preprocess(img1,img2)

    img1 = img1.to(device)
    img2 = img2.to(device)

    with torch.no_grad():
        flows = raft(img1, img2)

    flow = flows[-1][0].permute(1, 2, 0).detach().cpu().numpy()

    return flow

                
""" Mask generation     """

# PASCAL-VOC → paper’s dynamic objects
# 1: aeroplane     2: bicycle      3: bird         4: boat
# 6: bus           7: car          8: cat         10: cow
# 12: dog         13: horse       14: motorbike   15: person
# 17: sheep       19: train

_DYNAMIC_CLASSES = {1, 2, 3, 4, 6, 7, 8, 10, 12, 13, 14, 15, 17, 19}

def generate_mask(frame_bgr,flow):
    """
    Generate a mask for optical flow
    1) Dynamic objects
    2) High local standard deviation in flow magnitude
    3) Low texture
    4) Parallax
    Returns a boolean mask shaped(H,W)
    """

    H,W=flow.shape[:2]

    # 1) Semantic segmentation mask

    rgb=cv.cvtColor(frame_bgr,cv.COLOR_BGR2RGB)
    tensor=TF.normalize(TF.to_tensor(rgb),mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225]).unsqueeze(0).to(device)

    with torch.no_grad():
        seg_out=seg_model(tensor)['out'][0].argmax(0).cpu().numpy()
    is_dinamic=np.isin(seg_out,list(_DYNAMIC_CLASSES))

    person_mask = (seg_out == 15)

    #plt.figure(figsize=(6, 4))
    #plt.imshow(~person_mask, cmap='gray')
    #plt.title("DeepLab says 'person' here (0=black)")
    #plt.axis('off')
    #plt.show()

    # Mean flow
    mean_flow=flow.reshape(-1,2).mean(axis=0)
    diff_from_mean=np.linalg.norm(flow-mean_flow.reshape(1,1,2),axis=-1)

    mask1=(~is_dinamic) | (diff_from_mean<5.0)


    # 2) Local std-dev of flow magnitude

    mag=np.linalg.norm(flow,axis=-1)
    kernel=np.ones((5,5),dtype=np.float32)/25.0
    mu=cv.filter2D(mag,-1,kernel)
    mu2=cv.filter2D(mag*mag,-1,kernel)
    std_map=np.sqrt(np.clip(mu2-mu*mu,0,None))
    mask2=std_map<=3*std_map.mean()

    # 3) Low texture
    gray=cv.cvtColor(frame_bgr,cv.COLOR_BGR2GRAY).astype(np.float32)
    gx=cv.Sobel(gray,cv.CV_32F,1,0,ksize=3)
    gy=cv.Sobel(gray,cv.CV_32F,0,1,ksize=3)
    grad=np.hypot(gx,gy)
    mask3=grad>=8.0

    # 4) Large residue/parallax
    mask4=diff_from_mean<=50.0

    final_mask=mask1 & mask2 & mask3 & mask4

    # Only for visualizing the masks white=good black=bad
    if False:
        # Display mask 1
        plt.figure(figsize=(6, 4))
        plt.imshow(mask1, cmap='gray')
        plt.title("Mask1")
        plt.axis('off')
        plt.show()
        plt.close()

        # Display mask 2
        plt.figure(figsize=(6, 4))
        plt.imshow(mask2, cmap='gray')
        plt.title("Mask2")
        plt.axis('off')
        plt.show()
        plt.close()

        # Display mask 3
        plt.figure(figsize=(6, 4))
        plt.imshow(mask3, cmap='gray')
        plt.title("Mask3")
        plt.axis('off')
        plt.show()
        plt.close()

        # Display mask 4
        plt.figure(figsize=(6, 4))
        plt.imshow(mask4, cmap='gray')
        plt.title("Mask4")
        plt.axis('off')
        plt.show()
        plt.close()

    return final_mask.astype(bool)

# Image inpainting
def inpaint_flow(flow, mask, eta=0.1, debug=False):
    # mask is True for GOOD pixels, False for BAD pixels
    #flow is of shape (360,640,2)

    H,W,_ = flow.shape
    hw = H*W
    k = 5

    U = np.load('./principal_components/PC_U.npy') # (5, 256, 512)
    V = np.load('./principal_components/PC_V.npy') # (5, 256, 512)

    Qx = np.zeros((hw, k), dtype=np.float32)
    Qy = np.zeros((hw, k), dtype=np.float32)

    #for plotting
    resized_U_all=[]
    resized_V_all=[]

    for i in range(k):
        resized_U = cv.resize(U[i], (W,H), interpolation=cv.INTER_LINEAR) # (360, 640)
        resized_V = cv.resize(V[i], (W, H), interpolation=cv.INTER_LINEAR)

        resized_U_all.append(resized_U)
        resized_V_all.append(resized_V)

        Qx[:, i] = resized_U.flatten() #(230400, 5)
        Qy[:, i] = resized_V.flatten()

    # Flatten input flow and mask
    flow_flat = flow.reshape(-1,2) #(230400, 2)
    mask_flat = mask.flatten() # (230400,)
    flow_filled = flow.copy()

    # Select valid flow values
    fx_valid = flow_flat[mask_flat, 0]
    fy_valid = flow_flat[mask_flat, 1]
    Qx_valid = Qx[mask_flat, :]
    Qy_valid = Qy[mask_flat, :]

    # Solve regularized least squares
    I = np.eye(k, dtype=np.float32)
    cx = np.linalg.solve(Qx_valid.T @ Qx_valid + eta * I, Qx_valid.T @ fx_valid)
    cy = np.linalg.solve(Qy_valid.T @ Qy_valid + eta * I, Qy_valid.T @ fy_valid)

    fx_recon = Qx @ cx
    fy_recon = Qy @ cy
    flow_recon = np.stack((fx_recon, fy_recon), axis=1).reshape(H, W, 2)

    bad_mask = mask==0
    flow_filled[bad_mask] = flow_recon[bad_mask]
    if debug:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.title("Flow X: Inpainted")
        plt.imshow(flow_filled[..., 0], cmap='jet')
        plt.colorbar()
        plt.subplot(1, 2, 2)
        plt.title("Flow Y: Inpainted")
        plt.imshow(flow_filled[..., 1], cmap='jet')
        plt.colorbar()
        plt.tight_layout()
        plt.show()

        # Show principal components
        print('Showing principal components')
        fig, axs = plt.subplots(2, k, figsize=(3 * k, 6))
        for i in range(k):
            axs[0, i].imshow(resized_U_all[i], cmap='seismic')
            axs[0, i].set_title(f'U[{i+1}]')
            axs[0, i].axis('off')
            axs[1, i].imshow(resized_V_all[i], cmap='seismic')
            axs[1, i].set_title(f'V[{i+1}]')
            axs[1, i].axis('off')
        plt.suptitle("First 5 PCA Flow Components (U: horizontal, V: vertical)")
        plt.tight_layout()
        plt.show()

    return flow_filled

def stabilize_video_sliding(
    input_video_path,
    model_ckpt: Optional[str] = None,
    img_size=(360, 640),
    fps=30
):
    """
    1) Load and resize all frames
    2) Stage 1: remove large motion from entire video
    3) For each 21-frame sliding window:
         a) warp frame k by previous warp W_{1,k-1}
         b) compute RAFT flows (20) between warped-k → k+1,...,k+20
         c) subtract prev_W1 from the first flow
         d) mask & inpaint each flow
         e) run net → 19 warp fields
         f) take the first warp field to warp frame k+1
    4) Write out stabilized frames (first frame copied, then each warped)
    """
    # — pick the latest checkpoint if none is provided —
    if model_ckpt is None:
        ckpts = glob.glob("Results/stab_inter*.pth")
        iters = []
        for f in ckpts:
            m = re.search(r"stab_inter(\d+)\.pth$", f)
            if m:
                iters.append(int(m.group(1)))
        final_path = "Results/stab_final.pth"
        if os.path.isfile(final_path):
            model_ckpt = final_path
        elif iters:
            max_iter = max(iters)
            model_ckpt = f"Results/stab_inter{max_iter}.pth"
        else:
            raise FileNotFoundError("No checkpoint found in Results/")
        print(f"→ Loading checkpoint: {model_ckpt}")

    # 0) prep output dir
    os.makedirs(Config.output_video_path, exist_ok=True)

    # load net
    print("Loading the network...")
    net = StabilizationNet(num_input_flows=20, num_output_warps=19).to(device)
    ckpt_dict = torch.load(model_ckpt, map_location=device)
    net.load_state_dict(ckpt_dict["model_state_dict"])
    net.eval()

    # 1) load + resize raw frames
    print("Loading the test video...")
    raw = load_video(input_video_path)
    H, W = img_size
    vid = [cv.resize(f, (W, H), interpolation=cv.INTER_AREA) for f in raw]
    N = len(vid)
    if N < 21:
        raise ValueError("Video must be at least 21 frames")
    print(N)
    # 2) Stage 1: remove large motions once on whole vid
    print("Removing large motions...")
    smooth_vid = stabilize_segment(vid, method="ORB", debug=False)
    create_and_visualize_video(smooth_vid,Config.output_video_path, fps=fps)

    # pre-build a coordinate grid for warping
    grid_x, grid_y = np.meshgrid(np.arange(W), np.arange(H))

    # 3) sliding window stabilization
    print("Starting sliding-window stabilization...")
    out = [smooth_vid[0]]                # first frame unchanged

    for k in range(N - 20):
        print(f'{k}/{N-20}')
        segment = smooth_vid[k : k + 21]  # 21-frame segment
        segment[0] = out[k]

        flows = []
        # remaining 19 flows: frame k+i → k+i+1 (unchanged)
        for i in range(20):
            f = generate_optical_flow(
                segment[i][..., ::-1].copy(),
                segment[i + 1][..., ::-1].copy()
            )
            flows.append(f)

        # 3c) mask & inpaint each flow
        inp_flows = []
        masks = []
        for i, f in enumerate(flows):
            m = generate_mask(segment[i], f)
            masks.append(m)
            inp_flows.append(inpaint_flow(f, m))

        # stack → [1, 40, H, W]
        arr = np.stack(inp_flows, 0).astype(np.float32)       # (20, H, W, 2)
        t   = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        t   = t.reshape(1, -1, H, W)                         # [1, 40, H, W]

        # 3d) forward
        with torch.no_grad():
            warp_out = net(t).cpu().numpy()[0].reshape(19, 2, H, W) #[19, 2, 360, 640]

        warp_cur = warp_out[0] # [2, H, W]

        warp_reshaped = warp_cur.transpose(1,2,0) # [H, W, 2]
        warp_inpainted = inpaint_flow(warp_reshaped, masks[0])
        warp_inpainted = warp_inpainted.transpose(2,0,1) # [2, H, W]

        # 3e) take the first warp field and apply it to frame k+1
        map_x = (grid_x + warp_inpainted[0]).astype(np.float32)
        map_y = (grid_y + warp_inpainted[1]).astype(np.float32)
        warped_frame = cv.remap(
            segment[1], map_x, map_y,
            interpolation=cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT
        )
        out.append(warped_frame)

    # 4) append the last 20 frames un-changed to keep length = N
    out.extend(smooth_vid[-20:])

    # write video
    print("Writing stabilized video out...")
    fn       = os.path.basename(input_video_path)
    out_path = os.path.join(Config.output_video_path, f"stab_{fn}")
    write_video(out, out_path, fps=fps)
    print(f"Stabilized video → {out_path}")

def main():
    print("Main loop")
    
    config=Config()
    
    #print(len(os.listdir(config.base_video_path)), "folders in base path")
    #print(len([f for _,_,files in os.walk(config.base_video_path) for f in files if f.lower().endswith('.jpg')]), "frames in folders")

    # test to extract all frames from a video
    if False:
        extract_frames(r"D:\MAIN\Licenta\demo\datas\Regular\unstable\0.avi", r"D:\MAIN\Results\DEBUG")
    
    #Test to see a video sample (set to True to see video)
    if False:
        frames=load_video_frames('real-state-10k-main/transcode/_WdZ0QoFrSM')
        output_file = os.path.join(config.output_video_path, 'sample_video.mp4')
        create_and_visualize_video(frames, output_file,save=True)
        
    #Test extract 21 frame segments from a folder
    if False:
        segments=extract_21_frames('real-state-10k-main/transcode/_WdZ0QoFrSM')
        for idx,segment in enumerate(segments):
            output_file = os.path.join(config.output_video_path, f'sample_20segment_{idx}.mp4')
            #create_and_visualize_video(segment, output_file,save=False)
    
    #Test extract all 21 frames paris from all videos
    if False:
        segments_index={}
        
        folders = [
            d for d in os.listdir(config.base_video_path)
            if os.path.isdir(os.path.join(config.base_video_path, d))
        ]
        
        for idx,folder in enumerate(folders):
            folder_path=os.path.join(config.base_video_path,folder)
            
            all_files=[f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')]
            all_files.sort(key=lambda fn: int(re.search(r'(\d+)',fn).group(1)))
            
            folder_segments=[]
            i=0
            while i<len(all_files)-1:
                segment=[all_files[i]]
                jump=False
                
                for j in range(1,21):
                    if i+j>=len(all_files):
                        break
                
                    prev_fp=os.path.join(folder_path,all_files[i+j-1])
                    curr_fp=os.path.join(folder_path,all_files[i+j])
                    prev=cv.imread(prev_fp)
                    curr=cv.imread(curr_fp)
                    if np.mean(cv.absdiff(curr, prev)) > 30.0:
                        jump=True
                        break
                    segment.append(all_files[i+j])
                    
                if not jump and len(segment)==21:
                    folder_segments.append([os.path.join(folder_path,fn) for fn in segment])
                
                i+=(j+1) if jump else 21
                
            segments_index[folder]=folder_segments
            print(f'{folder}: {len(folder_segments)} valid segments  ({idx+1}/{len(folders)})')
            
        os.makedirs(config.output_video_path,exist_ok=True)
        json_path=os.path.join(config.output_video_path,"segments_index.json")
        with open(json_path,'w') as f:
            json.dump(segments_index,f,indent=2)
        print(f'Saved indexes for all folders in {json_path}')
     
    #Visualize somedata
    if False:
        all_folders = list(json.load(open("Results/segments_index.json")).keys())
        visualize_segments(
            json_path="Results/segments_index.json",
            folders_to_view=all_folders[:1],
            segments_per_folder=None
            )   
    
    #Print how many pairs of 21 frames I have
    if False:

        json_path = os.path.join(config.output_video_path, "segments_index.json")
    
        with open(json_path, 'r') as f:
            segments_index = json.load(f)
        
        total_segments = sum(len(segs) for segs in segments_index.values())
        
        print(f"Total pairs of 21 frames: {total_segments}")
    
        #for folder, segs in segments_index.items():
        #    print(f"{folder}: {len(segs)} segments")
        print(f"→ Total: {total_segments} segments")
        
    #Test the first folder and the first segment that the matching and affine transformation works
    if False:
        json_path = os.path.join(config.output_video_path, "segments_index.json")
        
        segments_index=json.load(open(json_path,'r'))
        
        # Pick the first folder and first segment
        first_folder=list(segments_index.keys())[21]
        folder_segs=segments_index[first_folder]
        
        num_to_test=min(20,len(folder_segs))
        
        for seg_idx in range(num_to_test):
            seg_paths=folder_segs[seg_idx]
            frames=[cv.imread(os.path.normpath(p)) for p in seg_paths]
            
            stabilized=stabilize_segment(frames,method='ORB',debug='True')
            
            fig, axes = plt.subplots(4, 5, figsize=(12,8))
            fig.suptitle(f"Folder '{first_folder}', Segment #{seg_idx+1}", fontsize=16)

            for i, frm in enumerate(stabilized[:20]):
                r, c = divmod(i, 5)
                axes[r,c].imshow(cv.cvtColor(frm, cv.COLOR_BGR2RGB))
                axes[r,c].axis('off')
                axes[r,c].set_title(f"f={i}")

            plt.tight_layout(rect=[0,0,1,0.95])
            plt.show()
            
    #Test to see if the RAFT model works
    if False:
        print('Testing RAFT model')
        json_path=os.path.join(config.output_video_path,'segments_index.json')
        
        segments_index=json.load(open(json_path))
        first_folder=list(segments_index.keys())[9]#9 the human one
        seg_paths=segments_index[first_folder][0]
        frames=[cv.imread(os.path.normpath(p)) for p in seg_paths]
        
        # 2) run raft on each consecutive pair
        for i in range(len(frames)-1):
            plot_img(frames[i], title=f'img{i}')
            rgb1 = frames[i][..., ::-1].copy()  # BGR→RGB + copy to fix negative strides
            rgb2 = frames[i+1][..., ::-1].copy()

            flow=generate_optical_flow(rgb1,rgb2)

            # now visualize it
            if True:
                plot_img(cv.cvtColor(rgb1, cv.COLOR_BGR2RGB),title=f'img{i}')
                plot_img(cv.cvtColor(rgb2, cv.COLOR_BGR2RGB),title=f'img{i+1}')
                hsv = flow_to_hsv(flow)
                plt.figure(figsize=(6,4))
                plt.imshow(cv.cvtColor(hsv, cv.COLOR_BGR2RGB))
                plt.title(f"{first_folder}: {i} → {i+1}")
                plt.axis("off")
                plt.show()
            if True:
                mask=generate_mask(rgb1,flow)
                plot_mask(mask,title=f'mask{i}')

    if False:
        print('Testing PCA FLOW now with workin PCA')

        json_path=os.path.join(config.output_video_path,'segments_index.json')
        segments_index=json.load(open(json_path))
        folder=list(segments_index.keys())[3]#13 pt size mai mare
        seg=segments_index[folder][0]

        rgb1=cv.imread(os.path.normpath(seg[0]))[...,::-1].copy()
        rgb2=cv.imread(os.path.normpath(seg[1]))[...,::-1].copy()

        flow=generate_optical_flow(rgb1,rgb2)
        mask=generate_mask(rgb1,flow)

        flow_filled=inpaint_flow(flow,mask)

        hsv_orig=flow_to_hsv(flow)
        hsv_filled=flow_to_hsv(flow_filled)

        plot_mask(mask, title='Inpaint Mask')
        plot_img(hsv_orig, title='Original RAFT flow')
        plot_img(hsv_filled, title='Pca-inpainted flow')

        n_before = np.sum(mask)  # number of “bad” pixels
        n_after = np.sum(np.isnan(flow_filled))  # should be zero
        print(f"Masked pixels: {n_before}, NaNs after inpaint: {n_after}")

        diff = flow_filled - flow
        mag_diff = np.linalg.norm(diff, axis=-1)

        # show a heatmap of where things actually moved
        plt.figure(figsize=(8, 4))
        plt.imshow(mag_diff, cmap='magma')
        plt.colorbar(label='|flow_filled − flow| (px)')
        plt.title('Per-pixel flow difference after inpaint')
        plt.axis('off')
        plt.show()

        print("Max change:", mag_diff.max(), "pixels")
        print("Mean change:", mag_diff.mean(), "pixels")
        plot_flow_vectors(flow, step=20, background=hsv_orig , title="Original RAFT flow")
        plot_flow_vectors(flow_filled, step=20, background=hsv_filled , title="Inpainted PCA flow")
        plot_flow_vectors(flow, step=20, background=rgb1, title="Original flow on image")

        flow_masked = np.zeros_like(flow)
        flow_masked[mask] = flow[mask]
        plot_flow_vectors(flow_masked, step=20,background=hsv_orig, title="Flow in the Mn=1 regions")

    # Saving the masks and flows
    if False: # not working too much memory usage
        print("\nStarting precomputation phase...")
        # Make sure raft, seg_model, device are loaded before this call
        # And _DYNAMIC_CLASSES is defined globally
        precompute_flow_and_mask_limited(
            index_json='Results/segments_index.json',  # Path to your index
            cache_dir='cache/dl_outputs_f16',  # Output directory
            min_free_space_gb=50.0,  # Min free space
            img_size=(640, 360),  # W, H
            raft_model=raft,  # Pass loaded RAFT model
            seg_model=seg_model,  # Pass loaded Seg model
            device=device  # Pass torch device
        )
        print("Precomputation finished or stopped. Exiting.")

    # Exporting OMNX file
    if False:
        print("Exporting StabilizationNet to ONNX…")
        # instantiate the model with the same defaults
        onnx_model = StabilizationNet(num_input_flows=20, num_output_warps=19).to(device)
        onnx_model.eval()
        # dummy input: batch=1, channels=2*T=40, H=360, W=640
        dummy = torch.randn(1, 20 * 2, 360, 640, device=device)
        os.makedirs(config.output_video_path, exist_ok=True)
        onnx_path = os.path.join(config.output_video_path, "stab_net.onnx")
        torch.onnx.export(
            onnx_model,
            dummy,
            onnx_path,
            input_names=["flow_sequence"],
            output_names=["warp_fields"],
            opset_version=11,
            do_constant_folding=True
        )
        print(f"Saved ONNX model to {onnx_path}")

    # Test the loss functions
    # Debug: train once to see loss values
    if False:
        print("\n--- Debug: Single Training Step ---")

        model = StabilizationNet(num_input_flows=20, num_output_warps=19).to(device)
        model.eval()  # disable dropout/batchnorm randomness

        dataset = VideoStabDataset('Results/segments_index.json', img_size=(360, 640), augment=True)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

        inp, inpainted_flows = next(iter(loader))  # take 1 batch
        inp = inp.to(device)
        inpainted_flows = inpainted_flows.to(device)

        with torch.no_grad():
            warp = model(inp)  # [B, 2(T-1), H, W]
            B, C, H, W = warp.shape
            T_out = inpainted_flows.shape[1] - 1
            warp = warp.reshape(B, T_out, 2, H, W)

            W0 = torch.zeros((B, 1, 2, H, W), device=warp.device)
            W_end = torch.zeros((B, 1, 2, H, W), device=warp.device)

            warp = torch.cat([W0, warp, W_end], dim=1)

            lm = motion_consistency_loss(warp, inpainted_flows)

            ls = spatial_smoothness_loss(warp)

            print(f"Motion Loss (L_m): {lm.item()}")
            print(f"Spacial loss = ", ls.item())
            print(f"Total Debug Loss: {(lm + 10.0 * ls).item()}\n")

            '''
            for i in [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,2.0,3.0]: # pare ca sigma=0.2 arata cel mai bine dar se pare ca sigma=3 tot e optim ca nu converge Lf prea repede
                lf = frequency_domain_loss(warp,sigma=i)

                print(f"Motion Loss (L_m): {lm.item()}")
                print(f"Freq-Domain Loss (L_f) with sigma={i}: {lf.item()}")
                print(f"10xFreq-Domain Loss (L_f) with sigma={i}: {10*lf.item()}")
                print(f"Spacial loss = ",ls.item())
                print(f"Total Debug Loss: {(lm + 10.0 * lf).item()}\n")
            '''

    # Testing training
    if False:
        print('Starting training phase...')
        loss = train()
        plot_loss(loss)

    # Test to see what we output
    if False:
        stabilize_video_sliding(r"D:\MAIN\Licenta\demo\datas\Regular\unstable\0.avi")

if __name__=='__main__':
    main()