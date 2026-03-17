# implemented_v3.md -- Option A v3 da duoc implement nhu the nao

## 1) Dinh vi v3
v3 la ban `Mean Teacher / EMA` duoc nang cap bang y tuong tu `URPC`.

- Core van la `teacher-student` voi `EMA teacher`.
- Phan URPC duoc muon la:
  - multi-head pyramid outputs,
  - uncertainty rectification tu do bat dong giua cac head,
  - deep supervision cho student.
- Metric benchmark van giu nguyen nhu codebase goc: `Dice + HD95`.

## 2) File moi / file da sua trong `DSA-v3/`
- `code/train_mean_teacher_2D_v3.py`
  - script train cho v3 hybrid.
- `code/utils/option_a_v3.py`
  - helper cho supervised pyramid loss, URPC-style teacher target, uncertainty rectification, hybrid consistency loss va validate args.
- `code/networks/boundary_aware_urpc_unet.py`
  - UNet kieu URPC co 4 segmentation heads + 1 boundary head.
- `code/networks/net_factory.py`
  - them model `boundary_aware_urpc_unet`.

## 3) Kien truc model v3
- Student va EMA teacher dung cung mot model: `boundary_aware_urpc_unet`.
- Model tra:
  - `main segmentation logits`
  - `aux1 segmentation logits`
  - `aux2 segmentation logits`
  - `aux3 segmentation logits`
  - `boundary logits` qua `forward_with_boundary()`
- `forward()` van tra 4 segmentation outputs de tuong thich voi `test_single_volume_ds`.

## 4) Logic train v3

### 4.1 Supervised branch
- Main head van dung `0.5 * (CE + Dice)`.
- Them deep supervision cho 3 aux heads theo style URPC.
- Them boundary supervision tren labeled data bang `BCE + Dice` cho boundary head.

Tong supervised branch:

`L_sup = L_seg_pyramid + lambda_b_sup * L_boundary_sup`

### 4.2 Teacher target theo URPC
- EMA teacher sinh 4 segmentation heads tren unlabeled batch.
- Chuyen thanh probability roi lay trung binh:

  `p_bar = mean(p_t_main, p_t_aux1, p_t_aux2, p_t_aux3)`

- Do bat dong giua cac head duoc tinh bang KL divergence ve `p_bar`.
- Reliability map:

  `r = exp(-disagreement / uncertainty_scale)`

Reliability nay la phan muon tu URPC de biet pixel nao teacher tu dong thuan voi chinh no.

### 4.3 Confidence + boundary weighting
- Tu `p_bar`, tao:
  - `pseudo_label`
  - `pseudo_confidence`
- Van giu cac cai tot tu v2:
  - class-wise threshold schedule,
  - soft gate,
  - boundary emphasis,
  - boundary target mem tu teacher probabilities + teacher boundary head.

Trong so pixel cuoi cung:

`w = soft_gate * reliability * (1 + beta * boundary_emphasis)`

### 4.4 Unsupervised branch
- Main hard pseudo-label CE.
- Main soft KL voi `p_bar`.
- Aux heads cua student cung bi ep KL theo `p_bar`.
- Boundary head cua student hoc theo boundary target cua teacher.

Tong quat:

`L_u = lambda_ce * L_ce_main + lambda_kl * L_kl_main + lambda_aux * L_kl_aux + lambda_b * L_boundary_unsup`

### 4.5 Ramp-up va val
- Van giu consistency ramp-up goc cua Mean Teacher.
- Van co ramp-in rieng sau `option_a_consistency_start`.
- Validation giu nguyen `Dice + HD95` nhu codebase goc.

## 5) Command template

```bash
CUDA_VISIBLE_DEVICES=0 python train_mean_teacher_2D_v3.py \
  --root_path ../data/ACDC \
  --exp ACDC/Mean_Teacher_OptionA_v3_s1337 \
  --model boundary_aware_urpc_unet \
  --num_classes 4 \
  --labeled_num 7 \
  --max_iterations 10000 \
  --batch_size 24 \
  --labeled_bs 12 \
  --base_lr 0.01 \
  --seed 1337 \
  --num_workers 0 \
  --ema_decay 0.995 \
  --consistency 0.08 \
  --consistency_rampup 80 \
  --option_a_consistency_start 1000 \
  --option_a_consistency_rampup 1500 \
  --option_a_boundary_width 2 \
  --option_a_boundary_beta 0.75 \
  --option_a_tau_in_start 0.95 \
  --option_a_tau_in_end 0.82 \
  --option_a_tau_b_start 0.97 \
  --option_a_tau_b_end 0.88 \
  --option_a_teacher_temperature 1.1 \
  --option_a_gate_gamma 2.0 \
  --option_a_classwise_quantile 0.75 \
  --option_a_classwise_relax 0.10 \
  --option_a_aux_supervision_weight 0.5 \
  --option_a_boundary_sup_weight 0.3 \
  --option_a_unsup_ce_weight 1.0 \
  --option_a_unsup_kl_weight 0.5 \
  --option_a_unsup_aux_kl_weight 0.5 \
  --option_a_unsup_boundary_weight 0.25 \
  --option_a_uncertainty_scale 1.0 \
  --option_a_uncertainty_floor 0.05
```

## 6) Ghi chu
- `DSA-v2/` khong bi sua; toan bo v3 nam trong `DSA-v3/`.
- v3 la `Mean Teacher` duoc nang cap, khong phai `URPC` thuan.
- Da chay syntax check bang `py_compile` sau khi sua file.
- Chua chay smoke train thuc te vi Python shell hien tai khong co `torch` trong runtime mac dinh.
