# TomoRay

TomoRay reconstructs a 3D head CT in the brain window from five cone-beam X-ray views, using a continuous 3D autoencoder and a conditional latent diffusion model that fuses the views by back-projection. Set `root` in `config/paths.yaml`, install `requirements.txt`, then run in order: `bash run_vqgan.sh` (autoencoder pretrain on RSNA), `bash run_finetune.sh model.finetune_from=<ckpt>` (fine-tune on the internal CTs), `python train/measure_latent_stats.py` (latent statistics for `config/model/ddpm.yaml`), `bash run_ddpm_brain.sh` (render DRRs, then train the DDPM), and `python train/eval_reproj.py` (HU, PSNR, SSIM and LPIPS metrics with a wrong-patient control).

The spine variation is in a seperate branch in this repository and follows the same principles.