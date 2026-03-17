# implemented_v2.md -- Option A v2 da duoc implement nhu the nao

## 1) Muc tieu v2
Option A v2 giu khung Mean Teacher 2D, nhung nang cap ca loss va model nhe de giam nhieu pseudo-label va hoc boundary tot hon.

## 2) V2 khac gi v1
- Van giu supervised branch goc: `0.5 * (CE + Dice)` cho segmentation.
- Thay unsupervised branch bang hybrid loss:
  - hard pseudo-label CE,
  - soft KL consistency voi teacher,
  - boundary consistency cho head phu.
- Doi hard confidence gate sang soft gate.
- Doi global threshold sang class-wise adaptive threshold co gioi han relax.
- Them ramp-in rieng sau `option_a_consistency_start`.
- Them boundary head nhe vao model `boundary_aware_unet`.
- Metric validation chinh van giu nguyen theo codebase goc: Dice va HD95.

## 3) File moi / file da sua trong `DSA-v2/`
- `code/train_mean_teacher_2D_v2.py`
  - script train Mean Teacher Option A v2.
- `code/utils/option_a_v2.py`
  - helper cho threshold, boundary target, soft gate, boundary loss va Option A v2 unsupervised loss.
- `code/networks/boundary_aware_unet.py`
  - UNet + auxiliary boundary head.
- `code/networks/net_factory.py`
  - them model `boundary_aware_unet`.
- `code/val_2D.py`
  - giu metric val goc cua codebase: Dice + HD95.

## 4) Logic chinh cua v2

### 4.1 Model
- Student va EMA teacher deu dung `boundary_aware_unet`.
- Forward thong thuong tra segmentation logits.
- `forward_with_boundary()` tra them `boundary_logits` de train.

### 4.2 Supervised branch
- Segmentation supervised van la:

  `L_sup_seg = 0.5 * (CE + Dice)`

- Them boundary supervision tren labeled data:
  - tao boundary target tu ground-truth mask,
  - dung `BCE + Dice` cho boundary head.

- Tong supervised branch:

  `L_sup = L_sup_seg + lambda_b_sup * L_boundary_sup`

### 4.3 Unsupervised branch
- Teacher tao:
  - `teacher_probs = softmax(teacher_logits / T)`
  - `pseudo_label = argmax(teacher_probs)`
  - `pseudo_confidence = max(teacher_probs)`
- Boundary target khong chi tu argmax hard mask nua, ma ket hop:
  - hard boundary band tu pseudo-label,
  - soft boundary tu gradient cua teacher probabilities,
  - boundary logits cua EMA teacher neu co.
- Threshold duoc schedule theo iteration cho interior/boundary.
- Threshold duoc adapt theo class bang quantile tren tung class, co gioi han relax de tranh tha qua tay.
- Confidence gate la soft gate:

  `gate = clamp((conf - tau) / (1 - tau), 0, 1)^gamma`

- Pixel weight:

  `w = gate * (1 + beta * boundary_emphasis)`

- Unsupervised segmentation loss:
  - weighted hard CE,
  - weighted soft KL.

- Neu co boundary head, them weighted boundary consistency voi teacher boundary target.

### 4.4 Ramp-up
- Ngoai `consistency_weight` goc cua Mean Teacher, v2 con co `option_a_consistency_rampup` sau moc start de tranh bat unsupervised qua dot ngot.

### 4.5 Validation
- Van giu nguyen metric benchmark cua codebase:
  - `val_mean_dice`
  - `val_mean_hd95`

## 5) Command template

```bash
CUDA_VISIBLE_DEVICES=0 python train_mean_teacher_2D_v2.py \
  --root_path ../data/ACDC \
  --exp ACDC/Mean_Teacher_OptionA_v2_s1337 \
  --model boundary_aware_unet \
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
  --option_a_boundary_sup_weight 0.3 \
  --option_a_unsup_ce_weight 1.0 \
  --option_a_unsup_kl_weight 0.5 \
  --option_a_unsup_boundary_weight 0.25
```

## 6) Ghi chu
- `DSA/` khong bi sua; toan bo v2 nam trong `DSA-v2/`.
- Metric benchmark khong bi doi; van la Dice + HD95 nhu codebase goc.
- Da chay `py_compile` cho cac file moi/sua de check syntax.
- Chua chay train smoke test vi shell hien tai khong co `torch` trong Python mac dinh.
