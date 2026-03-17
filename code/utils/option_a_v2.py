import torch
import torch.nn.functional as F

from utils import ramps


def get_current_threshold(start, end, current_iter, max_iter):
    if max_iter <= 0:
        return end
    bounded_iter = max(0, min(current_iter, max_iter))
    return start + (end - start) * (bounded_iter / float(max_iter))


def get_option_a_phase_weight(iter_num, start_iter, rampup_iters):
    if iter_num < start_iter:
        return 0.0
    return ramps.sigmoid_rampup(iter_num - start_iter, rampup_iters)


def masked_mean(value_map, weight_map=None, eps=1e-6):
    if weight_map is None:
        return value_map.mean()
    return (value_map * weight_map).sum() / (weight_map.sum() + eps)


def build_boundary_band_mask(label_map, band_width):
    if label_map.dim() == 4 and label_map.size(1) == 1:
        label_map = label_map.squeeze(1)
    if band_width <= 0:
        return torch.zeros_like(label_map, dtype=torch.float32)

    boundary = torch.zeros_like(label_map, dtype=torch.float32)
    boundary[:, 1:, :] = torch.maximum(
        boundary[:, 1:, :], (label_map[:, 1:, :] != label_map[:, :-1, :]).float())
    boundary[:, :-1, :] = torch.maximum(
        boundary[:, :-1, :], (label_map[:, :-1, :] != label_map[:, 1:, :]).float())
    boundary[:, :, 1:] = torch.maximum(
        boundary[:, :, 1:], (label_map[:, :, 1:] != label_map[:, :, :-1]).float())
    boundary[:, :, :-1] = torch.maximum(
        boundary[:, :, :-1], (label_map[:, :, :-1] != label_map[:, :, 1:]).float())

    if band_width > 1:
        kernel_size = 2 * band_width + 1
        boundary = F.max_pool2d(
            boundary.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=band_width
        ).squeeze(1)
    return boundary


def build_soft_boundary_target(prob_map, band_width):
    boundary = torch.zeros(
        prob_map.shape[0], prob_map.shape[2], prob_map.shape[3],
        device=prob_map.device, dtype=prob_map.dtype)

    diff_y = torch.abs(prob_map[:, :, 1:, :] - prob_map[:, :, :-1, :]).amax(dim=1)
    boundary[:, 1:, :] = torch.maximum(boundary[:, 1:, :], diff_y)
    boundary[:, :-1, :] = torch.maximum(boundary[:, :-1, :], diff_y)

    diff_x = torch.abs(prob_map[:, :, :, 1:] - prob_map[:, :, :, :-1]).amax(dim=1)
    boundary[:, :, 1:] = torch.maximum(boundary[:, :, 1:], diff_x)
    boundary[:, :, :-1] = torch.maximum(boundary[:, :, :-1], diff_x)

    if band_width > 1:
        boundary = F.max_pool2d(
            boundary.unsqueeze(1), kernel_size=2 * band_width + 1,
            stride=1, padding=band_width).squeeze(1)
    return boundary.clamp_(0.0, 1.0)


def build_classwise_threshold_map(pseudo_label, pseudo_confidence, boundary_mask,
                                  tau_in, tau_b, num_classes, quantile,
                                  relax, min_pixels):
    boundary_region = boundary_mask > 0.5
    class_tau_in = pseudo_confidence.new_full((num_classes,), tau_in)
    class_tau_b = pseudo_confidence.new_full((num_classes,), tau_b)

    for class_idx in range(1, num_classes):
        class_mask = pseudo_label == class_idx
        interior_conf = pseudo_confidence[class_mask & (~boundary_region)]
        if interior_conf.numel() >= min_pixels:
            adaptive_tau = torch.quantile(interior_conf.detach(), quantile)
            lower_bound = max(0.0, tau_in - relax)
            class_tau_in[class_idx] = torch.clamp(
                adaptive_tau, min=lower_bound, max=tau_in)

        boundary_conf = pseudo_confidence[class_mask & boundary_region]
        if boundary_conf.numel() >= min_pixels:
            adaptive_tau = torch.quantile(boundary_conf.detach(), quantile)
            lower_bound = max(0.0, tau_b - relax)
            class_tau_b[class_idx] = torch.clamp(
                adaptive_tau, min=lower_bound, max=tau_b)

    threshold_map = torch.where(
        boundary_region, class_tau_b[pseudo_label], class_tau_in[pseudo_label])
    return threshold_map, class_tau_in, class_tau_b


def build_soft_gate_weight(confidence_map, threshold_map, gamma):
    normalized_gap = (confidence_map - threshold_map) / (1.0 - threshold_map + 1e-6)
    return normalized_gap.clamp_(0.0, 1.0).pow(gamma)


def weighted_binary_dice_loss(prob_map, target_map, weight_map=None, eps=1e-6):
    if weight_map is None:
        weight_map = torch.ones_like(target_map)
    prob_map = prob_map.float()
    target_map = target_map.float()
    weight_map = weight_map.float()

    intersection = torch.sum(prob_map * target_map * weight_map)
    prob_sum = torch.sum(prob_map * weight_map)
    target_sum = torch.sum(target_map * weight_map)
    dice_score = (2 * intersection + eps) / (prob_sum + target_sum + eps)
    return 1.0 - dice_score


def compute_boundary_supervision_loss(boundary_logits, boundary_target):
    boundary_logits = boundary_logits.squeeze(1)
    positive_ratio = boundary_target.float().mean()
    pos_weight = ((1.0 - positive_ratio) / (positive_ratio + 1e-6)).clamp(1.0, 10.0)
    boundary_bce = F.binary_cross_entropy_with_logits(
        boundary_logits, boundary_target.float(), pos_weight=pos_weight)
    boundary_dice = weighted_binary_dice_loss(
        torch.sigmoid(boundary_logits), boundary_target.float())
    return boundary_bce + boundary_dice


def option_a_v2_consistency_loss(student_logits, teacher_logits,
                                 student_boundary_logits, teacher_boundary_logits,
                                 iter_num, max_iterations, args):
    if student_logits.shape[0] == 0:
        zero_loss = student_logits.sum() * 0.0
        zero_stat = student_logits.new_tensor(0.0)
        return zero_loss, {
            'unsup_ce': zero_stat,
            'unsup_kl': zero_stat,
            'unsup_boundary': zero_stat,
            'gate_ratio_all': zero_stat,
            'gate_ratio_boundary': zero_stat,
            'gate_strength_all': zero_stat,
            'gate_strength_boundary': zero_stat,
            'tau_in_mean': zero_stat,
            'tau_b_mean': zero_stat,
        }

    schedule_iter = max(0, iter_num - args.option_a_consistency_start)
    schedule_total = max(1, max_iterations - args.option_a_consistency_start)
    tau_in = get_current_threshold(
        args.option_a_tau_in_start, args.option_a_tau_in_end, schedule_iter, schedule_total)
    tau_b = get_current_threshold(
        args.option_a_tau_b_start, args.option_a_tau_b_end, schedule_iter, schedule_total)

    teacher_probs = torch.softmax(
        teacher_logits.detach() / args.option_a_teacher_temperature, dim=1)
    pseudo_confidence, pseudo_label = torch.max(teacher_probs, dim=1)
    hard_boundary_mask = build_boundary_band_mask(
        pseudo_label, args.option_a_boundary_width)
    soft_boundary_target = build_soft_boundary_target(
        teacher_probs, args.option_a_boundary_width)

    boundary_sources = [hard_boundary_mask, soft_boundary_target]
    if teacher_boundary_logits is not None:
        boundary_sources.append(torch.sigmoid(teacher_boundary_logits.detach()).squeeze(1))
    teacher_boundary_target = torch.stack(boundary_sources, dim=0).mean(dim=0).clamp_(0.0, 1.0)
    boundary_emphasis = torch.maximum(hard_boundary_mask, teacher_boundary_target)

    threshold_map, class_tau_in, class_tau_b = build_classwise_threshold_map(
        pseudo_label, pseudo_confidence, hard_boundary_mask, tau_in, tau_b,
        student_logits.shape[1], args.option_a_classwise_quantile,
        args.option_a_classwise_relax, args.option_a_classwise_min_pixels)

    gate_weight = build_soft_gate_weight(
        pseudo_confidence, threshold_map, args.option_a_gate_gamma)
    pixel_weight = gate_weight * (1.0 + args.option_a_boundary_beta * boundary_emphasis)

    unsup_ce = masked_mean(
        F.cross_entropy(student_logits, pseudo_label, reduction='none'), pixel_weight)

    per_pixel_kl = F.kl_div(
        F.log_softmax(student_logits, dim=1), teacher_probs, reduction='none').sum(dim=1)
    unsup_kl = masked_mean(per_pixel_kl, pixel_weight)

    total_unsup = (
        args.option_a_unsup_ce_weight * unsup_ce +
        args.option_a_unsup_kl_weight * unsup_kl)

    unsup_boundary = student_logits.sum() * 0.0
    if student_boundary_logits is not None:
        boundary_logits = student_boundary_logits.squeeze(1)
        boundary_bce = masked_mean(
            F.binary_cross_entropy_with_logits(
                boundary_logits, teacher_boundary_target, reduction='none'),
            pixel_weight)
        boundary_dice = weighted_binary_dice_loss(
            torch.sigmoid(boundary_logits), teacher_boundary_target, pixel_weight)
        unsup_boundary = boundary_bce + boundary_dice
        total_unsup = total_unsup + args.option_a_unsup_boundary_weight * unsup_boundary

    boundary_region = hard_boundary_mask > 0.5
    gate_ratio_all = (gate_weight > 0).float().mean()
    gate_ratio_boundary = masked_mean(
        (gate_weight > 0).float(), boundary_region.float())
    gate_strength_all = gate_weight.mean()
    gate_strength_boundary = masked_mean(gate_weight, boundary_region.float())

    return total_unsup, {
        'unsup_ce': unsup_ce,
        'unsup_kl': unsup_kl,
        'unsup_boundary': unsup_boundary,
        'gate_ratio_all': gate_ratio_all,
        'gate_ratio_boundary': gate_ratio_boundary,
        'gate_strength_all': gate_strength_all,
        'gate_strength_boundary': gate_strength_boundary,
        'tau_in_mean': class_tau_in.mean(),
        'tau_b_mean': class_tau_b.mean(),
    }


def validate_option_a_v2_args(args):
    threshold_values = [
        args.option_a_tau_in_start,
        args.option_a_tau_in_end,
        args.option_a_tau_b_start,
        args.option_a_tau_b_end,
    ]
    if any(value < 0.0 or value > 1.0 for value in threshold_values):
        raise ValueError("Option A thresholds must be in [0, 1].")
    if args.option_a_teacher_temperature <= 0.0:
        raise ValueError("option_a_teacher_temperature must be > 0.")
    if args.option_a_boundary_width < 0:
        raise ValueError("option_a_boundary_width must be >= 0.")
    if args.option_a_boundary_beta < 0.0:
        raise ValueError("option_a_boundary_beta must be >= 0.")
    if args.option_a_consistency_start < 0:
        raise ValueError("option_a_consistency_start must be >= 0.")
    if args.option_a_consistency_rampup < 0:
        raise ValueError("option_a_consistency_rampup must be >= 0.")
    if args.option_a_gate_gamma <= 0.0:
        raise ValueError("option_a_gate_gamma must be > 0.")
    if args.option_a_classwise_quantile < 0.0 or args.option_a_classwise_quantile > 1.0:
        raise ValueError("option_a_classwise_quantile must be in [0, 1].")
    if args.option_a_classwise_relax < 0.0:
        raise ValueError("option_a_classwise_relax must be >= 0.")
    if args.option_a_classwise_min_pixels < 1:
        raise ValueError("option_a_classwise_min_pixels must be >= 1.")
    if args.option_a_boundary_sup_weight < 0.0:
        raise ValueError("option_a_boundary_sup_weight must be >= 0.")
    if args.option_a_unsup_ce_weight < 0.0:
        raise ValueError("option_a_unsup_ce_weight must be >= 0.")
    if args.option_a_unsup_kl_weight < 0.0:
        raise ValueError("option_a_unsup_kl_weight must be >= 0.")
    if args.option_a_unsup_boundary_weight < 0.0:
        raise ValueError("option_a_unsup_boundary_weight must be >= 0.")
