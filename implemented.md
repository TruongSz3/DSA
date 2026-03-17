# implemented.md — Option A đã được implement như thế nào

## 1) Mục tiêu Option A
Implement **Boundary-aware Consistency + Confidence Gating** vào pipeline Mean Teacher 2D để:
- giảm nhiễu pseudo-label,
- ưu tiên vùng biên (boundary) trong nhánh unsupervised,
- vẫn giữ khung train MT gốc (simple/KISS, không đổi backbone).

---

## 2) File đã chỉnh

### A. Core Option A
- `SSL4MIS-option-a-port/code/train_mean_teacher_2D.py`

### B. Fix hỗ trợ để Option A chạy ổn
- `SSL4MIS-option-a-port/code/networks/net_factory.py`
  - tránh parse arg cứng khi import (`parse_known_args`, lazy parse cho `ViT_Seg`).
- `SSL4MIS-option-a-port/code/networks/swin_transformer_unet_skip_expand_decoder_sys.py`
  - sửa import `timm.layers` để tương thích bản mới.
- `SSL4MIS-option-a-port/requirements.txt`
  - cập nhật dependency phù hợp runtime mới.

---

## 3) Những gì đã implement trong `train_mean_teacher_2D.py`

## 3.1 Thêm tham số CLI cho Option A
Đã thêm đầy đủ cờ để điều khiển Option A:
- `--option_a_consistency_start`
- `--option_a_boundary_width`
- `--option_a_boundary_beta`
- `--option_a_tau_in_start`, `--option_a_tau_in_end`
- `--option_a_tau_b_start`, `--option_a_tau_b_end`
- `--option_a_teacher_temperature`

Ngoài ra thêm:
- `--num_workers` (để tránh lỗi multiprocessing/pickling theo môi trường).

## 3.2 Hàm schedule ngưỡng confidence
Đã thêm `get_current_threshold(start, end, current_iter, max_iter)`:
- nội suy tuyến tính ngưỡng theo iteration,
- dùng riêng cho interior (`tau_in`) và boundary (`tau_b`).

## 3.3 Hàm tạo boundary band mask
Đã thêm `build_boundary_band_mask(label_map, band_width)`:
- lấy pseudo-label từ teacher,
- phát hiện biên theo khác lớp theo trục x/y,
- nếu `band_width > 1` thì giãn biên bằng max-pool để tạo dải biên.

## 3.4 Hàm loss Option A (unsupervised)
Đã thêm `option_a_consistency_loss(student_logits, teacher_logits, iter_num, max_iterations)`:

Pipeline:
1. `teacher_probs = softmax(teacher_logits / T)`
2. `pseudo_label = argmax(teacher_probs)`
3. `pseudo_confidence = max(teacher_probs)`
4. tạo `boundary_mask`
5. tính `tau_in`, `tau_b` theo schedule
6. `threshold_map`: boundary dùng `tau_b`, còn lại dùng `tau_in`
7. `confidence_mask = (pseudo_confidence >= threshold_map)`
8. `boundary_weight = 1 + beta * boundary_mask`
9. `valid_weight = confidence_mask * boundary_weight`
10. loss unsup:

\[
L_u = \frac{\sum (CE(student, pseudo) \cdot valid\_weight)}{\sum valid\_weight + 1e-6}
\]

Trả thêm stats:
- `gate_ratio_all`
- `gate_ratio_boundary`

## 3.5 Tích hợp vào vòng train
- Trước `option_a_consistency_start`: đặt `consistency_loss = 0`.
- Sau mốc start: dùng `option_a_consistency_loss`.
- Tổng loss:

\[
L = L_{sup} + w(t) \cdot L_u
\]

Trong đó:
- `L_sup = 0.5*(CE + Dice)` trên labeled batch,
- `w(t)` là consistency ramp-up gốc của MT (`get_current_consistency_weight`).

## 3.6 Logging + validation tham số
- Ghi TensorBoard:
  - `info/gate_ratio_all`
  - `info/gate_ratio_boundary`
- Thêm `validate_option_a_args()` kiểm tra:
  - threshold trong [0,1],
  - temperature > 0,
  - boundary_width >= 0,
  - boundary_beta >= 0,
  - consistency_start >= 0.

---

## 4) Fix runtime liên quan (đã áp dụng)

1. `seed_worker` đưa ra top-level + `--num_workers`
- tránh lỗi pickling worker ở Python runtime mới.

2. EMA update syntax hiện đại
- dùng `add_(param, alpha=...)`.

3. `net_factory` không parse arg cứng lúc import
- tránh crash khi có cờ mới của Option A.

---

## 5) Những gì **không** thay đổi
- Không đổi kiến trúc backbone (vẫn `unet`).
- Không đổi protocol train/val/test nền của SSL4MIS ngoài Option A và fix tương thích.
- Không đổi test script logic (test vẫn load `unet_best_model.pth`).

---

## 6) Trạng thái hoàn thành
- [x] Option A đã implement đầy đủ trong code train.
- [x] Có thể train với cờ Option A (v1, v2 đã chạy thực tế).
- [x] Có checkpoint + test sweep theo checkpoint.
- [x] Có so sánh baseline trong `report_v1.md` và `report_v1_short.md`.

---

## 7) Command template (đã dùng)

```bash
CUDA_VISIBLE_DEVICES=0 python train_mean_teacher_2D.py \
  --root_path ../data/ACDC \
  --exp ACDC/Mean_Teacher_OptionA_10k_s1337_v2 \
  --model unet \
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
  --option_a_boundary_width 2 \
  --option_a_boundary_beta 0.5 \
  --option_a_tau_in_start 0.95 \
  --option_a_tau_in_end 0.82 \
  --option_a_tau_b_start 0.99 \
  --option_a_tau_b_end 0.93 \
  --option_a_teacher_temperature 1.1
```
