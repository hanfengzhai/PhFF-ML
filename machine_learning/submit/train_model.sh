#!/bin/bash
#SBATCH --job-name=TrainPhaseDispGRU
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00

mkdir -p bash_logs
python3 ml/train_convgru.py \
  --data_root ../examples/ResultsDir_random_cracks \
  --output_dir ./results_convgru \
  --train_first_config 1 \
  --train_last_config 50 \
  --test_first_config 51 \
  --test_last_config 55 \
  --seq_len 10 \
  --sensor_n 32 \
  --hidden_channels 32 \
  --use_fno_refiner \
  --fno_refiner_scale 0.1 \
  --lambda_phys 1e-6 \
  --mask_threshold 1.5 \
  --mask_type sigmoid \
  --mask_softness 0.05 \
  --interface_band 0.05 \
  --interface_weight 3.0 \
  --fracture_zero_weight 0.1 \
  --schedule_mode phi_then_disp \
  --phi_stage_epochs 30 \
  --disp_stage_epochs 60 \
  --finetune_epochs 10 \
  --fno_width 48 \
  --fno_modes_x 16 \
  --fno_modes_y 16 \
  --n_epochs 100 \
  --batch_size 1 \
  --learning_rate 1e-3 \
  --num_workers 0 \
  --cache_size 64 \
  --eval_config_id 51 \
  --device cuda

EVAL_512_DATA_ROOT="../examples/ResultsDir_random_cracks_512_dense10_24cracks"
if [ -d "$EVAL_512_DATA_ROOT" ]; then
  python3 ml/train_convgru.py \
    --plot_only \
    --output_dir ./results_convgru \
    --data_root "$EVAL_512_DATA_ROOT" \
    --pick_best_eval_config \
    --device cuda

  python3 ml/train_convgru.py \
    --plot_only \
    --damage_ratio_only \
    --output_dir ./results_convgru \
    --data_root "$EVAL_512_DATA_ROOT" \
    --test_first_config 1 \
    --test_last_config 10 \
    --damage_ratio_n_configs 10 \
    --damage_ratio_tag 512 \
    --plot_sensor_n 64 \
    --device cuda

  python3 ml/train_convgru.py \
    --plot_only \
    --evolution_video_only \
    --output_dir ./results_convgru \
    --data_root "$EVAL_512_DATA_ROOT" \
    --test_first_config 1 \
    --test_last_config 10 \
    --plot_sensor_n 64 \
    --evolution_video_tag 512 \
    --device cuda
fi
