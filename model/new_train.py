import torch
import model.model_sdf as sdf_model
import torch.optim as optim
import data.dataset_sdf as dataset
from torch.utils.data import random_split, DataLoader
import results.runs_sdf as runs
from utils.utils_deepsdf import SDFLoss_multishape
import os
from datetime import datetime
import numpy as np
import time
from utils import utils_deepsdf
import results
from torch.utils.tensorboard import SummaryWriter
import yaml
import config_files
import wandb  # ✅ NEW

# Select device
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')


class Trainer():
    def __init__(self, train_cfg):
        self.train_cfg = train_cfg

    def __call__(self):
        # ======== Initialize WandB ========
        wandb.init(
            project=self.train_cfg.get("wandb_project", "DeepSDF"),
            name=self.train_cfg.get("wandb_run_name", None),
            config=self.train_cfg
        )

        # ======== Directories ========
        self.timestamp_run = datetime.now().strftime('%d_%m_%H%M%S')
        self.runs_dir = os.path.dirname('./runs')
        self.run_dir = os.path.join(self.runs_dir, self.timestamp_run)
        os.makedirs(self.run_dir, exist_ok=True)

        # ======== TensorBoard Logging ========
        self.writer = SummaryWriter(log_dir=self.run_dir)
        self.log_path = os.path.join(self.run_dir, 'settings.yaml')
        with open(self.log_path, 'w') as f:
            yaml.dump(self.train_cfg, f)

        # ======== Data Setup ========
        samples_dict_path = os.path.join(os.path.dirname(results.__file__), f'samples_dict_{train_cfg["dataset"]}.npy')
        samples_dict = np.load(samples_dict_path, allow_pickle=True).item()

        # ======== Model and Optimizers ========
        self.model = sdf_model.SDFModel(
            self.train_cfg['num_layers'], 
            self.train_cfg['skip_connections'], 
            inner_dim=self.train_cfg['inner_dim'],
            latent_size=self.train_cfg['latent_size']
        ).float().to(device)

        self.optimizer_model = optim.Adam(self.model.parameters(), lr=self.train_cfg['lr_model'], weight_decay=0)

        # Latent codes
        self.latent_codes = utils_deepsdf.generate_latent_codes(self.train_cfg['latent_size'], samples_dict)
        self.optimizer_latent = optim.Adam([self.latent_codes], lr=self.train_cfg['lr_latent'], weight_decay=0)

        # ======== Load Pretrained (Optional) ========
        if self.train_cfg['pretrained']:
            print("Loading pretrained weights...")
            self.model.load_state_dict(torch.load(self.train_cfg['pretrain_weights'], map_location=device))
            self.optimizer_model.load_state_dict(torch.load(self.train_cfg['pretrain_optim_model'], map_location=device))

            results_path = self.train_cfg['pretrain_optim_model'].split(os.sep)
            results_path[-1] = 'results.npy'
            results_path = os.sep.join(results_path)
            results_latent_codes = np.load(results_path, allow_pickle=True).item()
            self.latent_codes = torch.tensor(results_latent_codes['best_latent_codes']).float().to(device)
            self.optimizer_latent = optim.Adam([self.latent_codes], lr=self.train_cfg['lr_latent'], weight_decay=0)
            self.optimizer_latent.load_state_dict(torch.load(self.train_cfg['pretrain_optim_latent'], map_location=device))

        # ======== Scheduler ========
        if self.train_cfg['lr_scheduler']:
            self.scheduler_model = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer_model, mode='min', factor=self.train_cfg['lr_multiplier'],
                patience=self.train_cfg['patience'], threshold=0.0001, threshold_mode='rel'
            )
            self.scheduler_latent = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer_latent, mode='min', factor=self.train_cfg['lr_multiplier'],
                patience=self.train_cfg['patience'], threshold=0.0001, threshold_mode='rel'
            )

        # ======== Dataloaders ========
        train_loader, val_loader = self.get_loaders()
        self.results = {'best_latent_codes': []}

        best_loss = float('inf')
        start = time.time()

        # ======== Training Loop ========
        for epoch in range(self.train_cfg['epochs']):
            print(f'============================ Epoch {epoch} ============================')
            self.epoch = epoch

            avg_train_loss = self.train(train_loader)
            with torch.no_grad():
                avg_val_loss = self.validate(val_loader)

                if avg_val_loss < best_loss:
                    best_loss = avg_val_loss
                    best_weights = self.model.state_dict()
                    best_latent_codes = self.latent_codes.detach().cpu().numpy()

                    np.save(os.path.join(self.run_dir, 'results.npy'), self.results)
                    torch.save(best_weights, os.path.join(self.run_dir, 'weights.pt'))
                    torch.save(self.optimizer_model.state_dict(), os.path.join(self.run_dir, 'optimizer_model_state.pt'))
                    torch.save(self.optimizer_latent.state_dict(), os.path.join(self.run_dir, 'optimizer_latent_state.pt'))
                    self.results['best_latent_codes'] = best_latent_codes

                    # ✅ Log best model to WandB
                    wandb.run.summary["best_val_loss"] = best_loss
                    wandb.save(os.path.join(self.run_dir, 'weights.pt'))

                if self.train_cfg['lr_scheduler']:
                    self.scheduler_model.step(avg_val_loss)
                    self.scheduler_latent.step(avg_val_loss)

                    lr_m = self.scheduler_model._last_lr[0]
                    lr_l = self.scheduler_latent._last_lr[0]
                    self.writer.add_scalar('Learning rate (model)', lr_m, epoch)
                    self.writer.add_scalar('Learning rate (latent)', lr_l, epoch)

                    wandb.log({
                        "lr_model": lr_m,
                        "lr_latent": lr_l,
                    }, step=epoch)

        end = time.time()
        print(f'Time elapsed: {end - start:.2f} s')
        wandb.finish()

    def get_loaders(self):
        data = dataset.SDFDataset(self.train_cfg['dataset'])
        if self.train_cfg['clamp']:
            data.data['sdf'] = torch.clamp(data.data['sdf'], -self.train_cfg['clamp_value'], self.train_cfg['clamp_value'])

        train_size = int(0.85 * len(data))
        val_size = len(data) - train_size
        train_data, val_data = random_split(data, [train_size, val_size])
        train_loader = DataLoader(train_data, batch_size=self.train_cfg['batch_size'], shuffle=True, drop_last=True)
        val_loader = DataLoader(val_data, batch_size=self.train_cfg['batch_size'], shuffle=False, drop_last=True)
        return train_loader, val_loader

    def generate_xy(self, batch):
        latent_classes_batch = batch[0][:, 0].view(-1, 1).to(torch.long)
        coords = batch[0][:, 1:]
        latent_codes_batch = self.latent_codes[latent_classes_batch.view(-1)]
        x = torch.hstack((latent_codes_batch, coords))
        y = batch[1]
        return x, y, latent_classes_batch.view(-1), latent_codes_batch

    def train(self, train_loader):
        total_loss = 0.0
        iterations = 0.0
        self.model.train()

        for batch in train_loader:
            iterations += 1.0
            self.optimizer_model.zero_grad()
            self.optimizer_latent.zero_grad()

            x, y, _, _ = self.generate_xy(batch)
            predictions = self.model(x)
            if self.train_cfg['clamp']:
                predictions = torch.clamp(predictions, -self.train_cfg['clamp_value'], self.train_cfg['clamp_value'])

            loss_value, loss_rec, loss_latent = (
                self.train_cfg['loss_multiplier']
                * SDFLoss_multishape(y, predictions, x[:, :self.train_cfg['latent_size']], sigma=self.train_cfg['sigma_regulariser'])
            )
            loss_value.backward()
            self.optimizer_latent.step()
            self.optimizer_model.step()

            total_loss += loss_value.data.cpu().numpy()

        avg_train_loss = total_loss / iterations
        print(f'Training: loss {avg_train_loss:.6f}')
        self.writer.add_scalar('Training loss', avg_train_loss, self.epoch)
        wandb.log({"train_loss": avg_train_loss}, step=self.epoch)
        return avg_train_loss

    def validate(self, val_loader):
        total_loss = total_loss_rec = total_loss_latent = 0.0
        iterations = 0.0
        self.model.eval()

        for batch in val_loader:
            iterations += 1.0
            x, y, _, latent_codes_batch = self.generate_xy(batch)
            predictions = self.model(x)
            if self.train_cfg['clamp']:
                predictions = torch.clamp(predictions, -self.train_cfg['clamp_value'], self.train_cfg['clamp_value'])

            loss_value, loss_rec, loss_latent = (
                self.train_cfg['loss_multiplier']
                * SDFLoss_multishape(y, predictions, latent_codes_batch, self.train_cfg['sigma_regulariser'])
            )
            total_loss += loss_value.data.cpu().numpy()
            total_loss_rec += loss_rec.data.cpu().numpy()
            total_loss_latent += loss_latent.data.cpu().numpy()

        avg_val_loss = total_loss / iterations
        avg_loss_rec = total_loss_rec / iterations
        avg_loss_latent = total_loss_latent / iterations

        print(f'Validation: loss {avg_val_loss:.6f}')
        self.writer.add_scalar('Validation loss', avg_val_loss, self.epoch)
        wandb.log({
            "val_loss": avg_val_loss,
            "val_recon_loss": avg_loss_rec,
            "val_latent_loss": avg_loss_latent
        }, step=self.epoch)

        return avg_val_loss


if __name__ == '__main__':
    train_cfg_path = os.path.join(os.path.dirname(config_files.__file__), 'train_sdf.yaml')
    with open(train_cfg_path, 'rb') as f:
        train_cfg = yaml.load(f, Loader=yaml.FullLoader)

    trainer = Trainer(train_cfg)
    trainer()
