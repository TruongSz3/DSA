# implemented_v4.md -- Option A v4 da duoc implement nhu the nao

## 1) Dinh vi v4
v4 la ban tiep theo cua huong `Mean Teacher / EMA` cho segmentation 2D.

- Giu loi `EMA teacher + pyramid heads + boundary-aware training` tu v3.
- Them `stochastic teacher` de uncertainty cua teacher giau hon va on dinh hon.
- Them `URPC self-consistency` phia student de giam rung giua cac scale.
- Them `distance-aware geometry loss` de tac dong truc tiep vao loi bien va HD95.
- Metric benchmark van giu nguyen theo codebase: `Dice + HD95`.

## 2) File moi / file da sua trong `DSA-v4/`
- `code/train_mean_teacher_2D_v4.py`
  - script train cho v4.
- `code/utils/option_a_v4.py`
  - helper cho teacher stochastic sampling, teacher target aggregation, URPC self-consistency, signed distance targets va geometry losses.
- `code/networks/boundary_aware_urpc_distance_unet.py`
  - UNet kieu URPC co 4 segmentation heads + 1 boundary head + 1 distance head.
- `code/networks/net_factory.py`
  - them model `boundary_aware_urpc_distance_unet`.

## 3) Kien truc model v4
- Student va EMA teacher dung cung mot model: `boundary_aware_urpc_distance_unet`.
- Model tra:
  - `main segmentation logits`
  - `aux1 segmentation logits`
  - `aux2 segmentation logits`
  - `aux3 segmentation logits`
  - `boundary logits`
  - `distance logits` cho geometry head
- `forward()` van tra 4 segmentation outputs de tuong thich `test_single_volume_ds`.
- `forward_with_geometry()` tra day du ca segmentation va geometry heads de train.

## 4) Logic train v4

### 4.1 Supervised branch
- Van giu deep supervision cho 4 segmentation heads theo kieu URPC.
- Main head duoc them `distance-aware segmentation loss`:
  - tao signed distance targets tu ground truth,
  - tao geometry weight map de nhan manh pixel gan bien,
  - ap dung weighted CE + weighted Dice tren main segmentation logits.
- Boundary head van hoc `BCE + Dice` tren boundary mask tu label.
- Distance head hoc regression toi signed distance targets bang `SmoothL1`.

Tong supervised branch:

`L_sup = L_seg_pyramid + lambda_dist_main * L_dist_main + lambda_b * L_boundary + lambda_dist_sup * L_dist_sup`

### 4.2 Stochastic EMA teacher
- Tren unlabeled batch, EMA teacher khong chi chay 1 forward deterministic.
- Teacher chay nhieu pass stochastic:
  - bat dropout / feature noise,
  - dong bang BatchNorm stats,
  - co the them input noise nho.
- Cac pass nay duoc gom lai thanh teacher targets:
  - `teacher_mean_prob`
  - `teacher_boundary_target`
  - `teacher_distance_target`
  - `teacher_disagreement`
  - `teacher_reliability`

### 4.3 Teacher-student consistency
- Tu `teacher_mean_prob` tao pseudo-label va confidence.
- Van giu cac thanh phan tot tu v3:
  - class-wise threshold schedule,
  - soft gate,
  - boundary emphasis.
- Pixel weight cuoi cung ket hop:

`w = soft_gate * teacher_reliability * (1 + beta * boundary_emphasis)`

- Unsupervised teacher-student loss gom:
  - hard pseudo-label CE tren main head,
  - soft KL tren main head,
  - soft KL tren aux heads,
  - boundary consistency,
  - distance-head consistency.

### 4.4 URPC self-consistency phia student
- Student tu tinh trung binh 4 segmentation heads tren unlabeled batch.
- Moi head bi ep nhat quan voi trung binh do.
- Student disagreement duoc rectified bang chinh uncertainty noi bo cua student.
- Muc tieu la giam rung coarse-to-fine va giu contour on dinh hon.

### 4.5 Ramp-up va validation
- Van giu consistency ramp-up goc cua Mean Teacher.
- Van co phase ramp-up rieng sau `option_a_consistency_start`.
- Validation giu nguyen `Dice + HD95` nhu codebase goc.

## 5) Command template

```bash
CUDA_VISIBLE_DEVICES=0 python train_mean_teacher_2D_v4.py \
  --root_path ../data/ACDC \
  --exp ACDC/Mean_Teacher_OptionA_v4_s1337 \
  --model boundary_aware_urpc_distance_unet \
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
  --option_a_distance_main_weight 0.35 \
  --option_a_boundary_sup_weight 0.3 \
  --option_a_distance_sup_weight 0.25 \
  --option_a_unsup_ce_weight 1.0 \
  --option_a_unsup_kl_weight 0.5 \
  --option_a_unsup_aux_kl_weight 0.5 \
  --option_a_self_urpc_weight 0.35 \
  --option_a_unsup_boundary_weight 0.25 \
  --option_a_unsup_distance_weight 0.2 \
  --option_a_teacher_mc_passes 3 \
  --option_a_teacher_input_noise 0.05 \
  --option_a_teacher_input_noise_clip 0.15 \
  --option_a_distance_clip 12.0 \
  --option_a_distance_sigma 3.0
```

## 6) Ghi chu
- `DSA-v3/` khong bi sua; toan bo v4 nam trong `DSA-v4/`.
- v4 van la huong `Mean Teacher / EMA` duoc mo rong, khong doi benchmark metric.
- Da chay syntax check bang `py_compile` sau khi sua file.
- Chua chay smoke train thuc te vi Python shell hien tai khong co `torch` trong runtime mac dinh.
