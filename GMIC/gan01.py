import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image, make_grid
import random
import torch.nn.functional as F

# ---------- CONFIG ----------
CSV_PATH = "./output/train_with_folds.csv"
IMG_DIR = "./data/downloaded_data_1024"
IMG_SIZE = 256  # Keep 256 for now, can scale up later
BATCH_SIZE = 4  # Reduced for stability
EPOCHS = 200  # More epochs needed
LATENT_DIM = 128  # Increased latent dimension
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_INTERVAL = 10
LR_G = 0.0001  # Slower learning for generator
LR_D = 0.0004  # Faster learning for discriminator

# ---------- DATASET ----------
class CancerDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.df = dataframe
        self.img_dir = img_dir
        self.transform = transform
        self.image_paths = self._get_image_paths()
        print(f"Found {len(self.image_paths)} valid images")

    def _get_image_paths(self):
        paths = []
        for _, row in self.df.iterrows():
            pid = str(row['patient_id'])
            iid = str(row['image_id'])
            folder = os.path.join(self.img_dir, pid)
            if os.path.exists(folder):
                for fname in os.listdir(folder):
                    if iid in fname:
                        img_path = os.path.join(folder, fname)
                        # Check if image can be loaded
                        try:
                            with Image.open(img_path) as img:
                                img.verify()
                            paths.append(img_path)
                            break
                        except:
                            continue
        return paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("L")
            if self.transform:
                image = self.transform(image)
            return image
        except Exception as e:
            # Return a random other image if this one fails
            return self.__getitem__(random.randint(0, len(self) - 1))

# ---------- IMPROVED TRANSFORMS ----------
# Add data augmentation to increase diversity
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),  # Slightly larger for random crop
    transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=5),  # Small rotation for medical images
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
])

# ---------- IMPROVED GENERATOR ----------
class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, img_size=IMG_SIZE):
        super().__init__()
        self.img_size = img_size
        
        # Calculate the initial size after first layer
        self.init_size = img_size // 16  # 256//16 = 16
        self.l1 = nn.Sequential(
            nn.Linear(latent_dim, 512 * self.init_size ** 2),
            nn.BatchNorm1d(512 * self.init_size ** 2),
            nn.ReLU(inplace=True)
        )

        self.conv_blocks = nn.Sequential(
            # 16x16 -> 32x32
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 32x32 -> 64x64
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 64x64 -> 128x128
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 128x128 -> 256x256
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        out = self.l1(z.squeeze())
        out = out.view(out.shape[0], 512, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return img

# ---------- IMPROVED DISCRIMINATOR ----------
class Discriminator(nn.Module):
    def __init__(self, img_size=IMG_SIZE):
        super().__init__()
        
        def discriminator_block(in_filters, out_filters, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, 2, 1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            # 256x256 -> 128x128
            *discriminator_block(1, 64, normalize=False),
            # 128x128 -> 64x64
            *discriminator_block(64, 128),
            # 64x64 -> 32x32
            *discriminator_block(128, 256),
            # 32x32 -> 16x16
            *discriminator_block(256, 512),
            # 16x16 -> 8x8
            nn.Conv2d(512, 1, 4, 2, 1),
            nn.AdaptiveAvgPool2d(1),
            nn.Sigmoid()
        )

    def forward(self, img):
        validity = self.model(img)
        return validity.view(-1, 1)

# ---------- SPECTRAL NORMALIZATION (Optional, for stability) ----------
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# ---------- LOAD DATA ----------
df = pd.read_csv(CSV_PATH)
print(f"Total samples: {len(df)}")

# Filter positives and check we have enough data
df_positive = df[df["cancer"] == 1]
print(f"Positive samples: {len(df_positive)}")

if len(df_positive) < 50:
    print("WARNING: Very few positive samples. Consider using all samples or data augmentation.")
    # Optionally use all samples:
    # df_positive = df

dataset = CancerDataset(df_positive, IMG_DIR, transform)
if len(dataset) == 0:
    raise ValueError("No valid images found! Check your paths.")

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)

# ---------- INITIALIZE MODELS ----------
generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

# Apply weight initialization
generator.apply(weights_init)
discriminator.apply(weights_init)

# ---------- LOSS AND OPTIMIZERS ----------
adversarial_loss = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=LR_G, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=LR_D, betas=(0.5, 0.999))

# Learning rate schedulers
scheduler_G = optim.lr_scheduler.StepLR(optimizer_G, step_size=50, gamma=0.5)
scheduler_D = optim.lr_scheduler.StepLR(optimizer_D, step_size=50, gamma=0.5)

# ---------- TRAINING LOOP ----------
os.makedirs("generated", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# Fixed noise for consistent sample generation
fixed_noise = torch.randn(16, LATENT_DIM).to(DEVICE)

print(f"Starting training on {DEVICE}")
print(f"Batch size: {BATCH_SIZE}, Image size: {IMG_SIZE}x{IMG_SIZE}")

for epoch in range(EPOCHS):
    d_losses = []
    g_losses = []
    
    for i, real_imgs in enumerate(dataloader):
        batch_size = real_imgs.size(0)
        real_imgs = real_imgs.to(DEVICE)
        
        # Adversarial ground truths
        valid = torch.ones(batch_size, 1, device=DEVICE)
        fake = torch.zeros(batch_size, 1, device=DEVICE)
        
        # Add label smoothing
        valid_smooth = valid - 0.1 * torch.rand_like(valid)
        fake_smooth = fake + 0.1 * torch.rand_like(fake)

        # ---------------------
        #  Train Discriminator
        # ---------------------
        optimizer_D.zero_grad()
        
        # Real images
        real_pred = discriminator(real_imgs)
        real_loss = adversarial_loss(real_pred, valid_smooth)
        
        # Fake images
        z = torch.randn(batch_size, LATENT_DIM).to(DEVICE)
        fake_imgs = generator(z)
        fake_pred = discriminator(fake_imgs.detach())
        fake_loss = adversarial_loss(fake_pred, fake_smooth)
        
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

        # -----------------
        #  Train Generator
        # -----------------
        optimizer_G.zero_grad()
        
        # Generate batch of images
        fake_imgs = generator(z)
        fake_pred = discriminator(fake_imgs)
        g_loss = adversarial_loss(fake_pred, valid)
        
        g_loss.backward()
        optimizer_G.step()
        
        d_losses.append(d_loss.item())
        g_losses.append(g_loss.item())

    # Update learning rates
    scheduler_G.step()
    scheduler_D.step()
    
    avg_d_loss = sum(d_losses) / len(d_losses)
    avg_g_loss = sum(g_losses) / len(g_losses)
    
    print(f"[Epoch {epoch+1}/{EPOCHS}] D loss: {avg_d_loss:.4f} | G loss: {avg_g_loss:.4f}")

    # Save samples
    if (epoch + 1) % SAMPLE_INTERVAL == 0:
        with torch.no_grad():
            fake_imgs = generator(fixed_noise)
            save_image(fake_imgs, f"generated/epoch_{epoch+1:03d}.png", 
                      nrow=4, normalize=True, value_range=(-1, 1))
    
    # Save checkpoints
    if (epoch + 1) % 25 == 0:
        torch.save({
            'epoch': epoch,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'optimizer_G_state_dict': optimizer_G.state_dict(),
            'optimizer_D_state_dict': optimizer_D.state_dict(),
            'g_loss': avg_g_loss,
            'd_loss': avg_d_loss,
        }, f'checkpoints/checkpoint_epoch_{epoch+1}.pth')

print("Training completed!")
torch.save(generator.state_dict(), "final_generator.pth")
torch.save(discriminator.state_dict(), "final_discriminator.pth")
