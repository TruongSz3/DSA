import torch
import torch.nn.functional as F

from utils.option_a_v2 import (
    build_boundary_band_mask,
    build_classwise_threshold_map,
    build_soft_boundary_target,
    build_soft_gate_weight,
    compute_boundary_supervision_loss,
    get_current_threshold,
    get_option_a_phase_weight,
    masked_mean,
    weighted_binary_dice_loss,
)


def compute_pyramid_supervised_loss(segmentation_logits, labels, ce_loss, dice_loss,
                                    aux_weight):
    total_loss = segmentation_logits[0].sum() * 0.0
    total_weight = 0.0
    for head_index, logits in enumerate(segmentation_logits):
        probs = torch.softmax(logits, dim=1)
        head_loss = 0.5 * (
            ce_loss(logits, labels.long()) +
            dice_loss(probs, labels.unsqueeze(1))
        )
        head_weight = 1.0 if head_index == 0 else aux_weight
        total_loss = total_loss + head_weight * head_loss
        total_weight += head_weight
    return total_loss / max(total_weight, 1e-6)


def compute_teacher_pyramid_target(teacher_logits_list, teacher_temperature,
                                   uncertainty_scale, uncertainty_floor):
    teacher_probs_list = [
        torch.softmax(logits.detach() / teacher_temperature, dim=1)
        for logits in teacher_logits_list
    ]
    teacher_mean_prob = torch.stack(teacher_probs_list, dim=0).mean(dim=0)

    disagreement_maps = []
    for teacher_prob in teacher_probs_list:
        disagreement_maps.append(
            F.kl_div(
                torch.log(teacher_prob.clamp_min(1e-6)),
                teacher_mean_prob,
                reduction='none').sum(dim=1)
        )
    disagreement_map = torch.stack(disagreement_maps, dim=0).mean(dim=0)
    reliability_weight = torch.exp(-disagreement_map / uncertainty_scale).clamp_(
        min=uncertainty_floor, max=1.0)
    return teacher_mean_prob, disagreement_map, reliability_weight


def weighted_multiclass_kl(student_logits, teacher_probs, pixel_weight):
    per_pixel_kl = F.kl_div(
        F.log_softmax(student_logits, dim=1),
        teacher_probs,
        reduction='none').sum(dim=1)
    return masked_mean(per_pixel_kl, pixel_weight)


def build_zero_v3_stats(reference_tensor):
    zero_stat = reference_tensor.new_tensor(0.0)
    return {
        'unsup_ce': zero_stat,
        'unsup_kl': zero_stat,
        'unsup_aux_kl': zero_stat,
        'unsup_boundary': zero_stat,
        'gate_ratio_all': zero_stat,
        'gate_ratio_boundary': zero_stat,
        'gate_strength_all': zero_stat,
        'gate_strength_boundary': zero_stat,
        'teacher_disagreement': zero_stat,
        'teacher_reliability': zero_stat,
        'tau_in_mean': zero_stat,
        'tau_b_mean': zero_stat,
    }


def option_a_v3_consistency_loss(student_logits_list, teacher_logits_list,
                                 student_boundary_logits, teacher_boundary_logits,
                                 iter_num, max_iterations, args):
    if student_logits_list[0].shape[0] == 0:
        zero_loss = student_logits_list[0].sum() * 0.0
        return zero_loss, build_zero_v3_stats(student_logits_list[0])

    schedule_iter = max(0, iter_num - args.option_a_consistency_start)
    schedule_total = max(1, max_iterations - args.option_a_consistency_start)
    tau_in = get_current_threshold(
        args.option_a_tau_in_start, args.option_a_tau_in_end, schedule_iter, schedule_total)
    tau_b = get_current_threshold(
        args.option_a_tau_b_start, args.option_a_tau_b_end, schedule_iter, schedule_total)

    teacher_mean_prob, disagreement_map, reliability_weight = compute_teacher_pyramid_target(
        teacher_logits_list,
        args.option_a_teacher_temperature,
        args.option_a_uncertainty_scale,
        args.option_a_uncertainty_floor,
    )

    pseudo_confidence, pseudo_label = torch.max(teacher_mean_prob, dim=1)
    hard_boundary_mask = build_boundary_band_mask(
        pseudo_label, args.option_a_boundary_width)
    soft_boundary_target = build_soft_boundary_target(
        teacher_mean_prob, args.option_a_boundary_width)

    boundary_sources = [hard_boundary_mask, soft_boundary_target]
    if teacher_boundary_logits is not None:
        boundary_sources.append(torch.sigmoid(teacher_boundary_logits.detach()).squeeze(1))
    teacher_boundary_target = torch.stack(boundary_sources, dim=0).mean(dim=0).clamp_(0.0, 1.0)
    boundary_emphasis = torch.maximum(hard_boundary_mask, teacher_boundary_target)

    threshold_map, class_tau_in, class_tau_b = build_classwise_threshold_map(
        pseudo_label,
        pseudo_confidence,
        hard_boundary_mask,
        tau_in,
        tau_b,
        student_logits_list[0].shape[1],
        args.option_a_classwise_quantile,
        args.option_a_classwise_relax,
        args.option_a_classwise_min_pixels,
    )
    gate_weight = build_soft_gate_weight(
        pseudo_confidence, threshold_map, args.option_a_gate_gamma)
    pixel_weight = gate_weight * reliability_weight * (
        1.0 + args.option_a_boundary_beta * boundary_emphasis)

    unsup_ce = masked_mean(
        F.cross_entropy(student_logits_list[0], pseudo_label, reduction='none'),
        pixel_weight,
    )
    unsup_kl = weighted_multiclass_kl(
        student_logits_list[0], teacher_mean_prob, pixel_weight)

    aux_kl_terms = []
    for aux_logits in student_logits_list[1:]:
        aux_kl_terms.append(
            weighted_multiclass_kl(aux_logits, teacher_mean_prob, pixel_weight))
    unsup_aux_kl = torch.stack(aux_kl_terms).mean() if aux_kl_terms else unsup_ce * 0.0

    total_unsup = (
        args.option_a_unsup_ce_weight * unsup_ce +
        args.option_a_unsup_kl_weight * unsup_kl +
        args.option_a_unsup_aux_kl_weight * unsup_aux_kl
    )

    unsup_boundary = student_logits_list[0].sum() * 0.0
    if student_boundary_logits is not None:
        boundary_logits = student_boundary_logits.squeeze(1)
        boundary_bce = masked_mean(
            F.binary_cross_entropy_with_logits(
                boundary_logits, teacher_boundary_target, reduction='none'),
            pixel_weight,
        )
        boundary_dice = weighted_binary_dice_loss(
            torch.sigmoid(boundary_logits), teacher_boundary_target, pixel_weight)
        unsup_boundary = boundary_bce + boundary_dice
        total_unsup = total_unsup + args.option_a_unsup_boundary_weight * unsup_boundary

    boundary_region = hard_boundary_mask > 0.5
    stats = {
        'unsup_ce': unsup_ce,
        'unsup_kl': unsup_kl,
        'unsup_aux_kl': unsup_aux_kl,
        'unsup_boundary': unsup_boundary,
        'gate_ratio_all': (gate_weight > 0).float().mean(),
        'gate_ratio_boundary': masked_mean((gate_weight > 0).float(), boundary_region.float()),
        'gate_strength_all': gate_weight.mean(),
        'gate_strength_boundary': masked_mean(gate_weight, boundary_region.float()),
        'teacher_disagreement': disagreement_map.mean(),
        'teacher_reliability': reliability_weight.mean(),
        'tau_in_mean': class_tau_in.mean(),
        'tau_b_mean': class_tau_b.mean(),
    }
    return total_unsup, stats


def validate_option_a_v3_args(args):
    threshold_values = [
        args.option_a_tau_in_start,
        args.option_a_tau_in_end,
        args.option_a_tau_b_start,
        args.option_a_tau_b_end,
    ]
    if any(value < 0.0 or value > 1.0 for value in threshold_values):
        raise ValueError('Option A thresholds must be in [0, 1].')
    if args.option_a_teacher_temperature <= 0.0:
        raise ValueError('option_a_teacher_temperature must be > 0.')
    if args.option_a_boundary_width < 0:
        raise ValueError('option_a_boundary_width must be >= 0.')
    if args.option_a_boundary_beta < 0.0:
        raise ValueError('option_a_boundary_beta must be >= 0.')
    if args.option_a_consistency_start < 0:
        raise ValueError('option_a_consistency_start must be >= 0.')
    if args.option_a_consistency_rampup < 0:
        raise ValueError('option_a_consistency_rampup must be >= 0.')
    if args.option_a_gate_gamma <= 0.0:
        raise ValueError('option_a_gate_gamma must be > 0.')
    if args.option_a_classwise_quantile < 0.0 or args.option_a_classwise_quantile > 1.0:
        raise ValueError('option_a_classwise_quantile must be in [0, 1].')
    if args.option_a_classwise_relax < 0.0:
        raise ValueError('option_a_classwise_relax must be >= 0.')
    if args.option_a_classwise_min_pixels < 1:
        raise ValueError('option_a_classwise_min_pixels must be >= 1.')
    if args.option_a_boundary_sup_weight < 0.0:
        raise ValueError('option_a_boundary_sup_weight must be >= 0.')
    if args.option_a_aux_supervision_weight < 0.0:
        raise ValueError('option_a_aux_supervision_weight must be >= 0.')
    if args.option_a_unsup_ce_weight < 0.0:
        raise ValueError('option_a_unsup_ce_weight must be >= 0.')
    if args.option_a_unsup_kl_weight < 0.0:
        raise ValueError('option_a_unsup_kl_weight must be >= 0.')
    if args.option_a_unsup_aux_kl_weight < 0.0:
        raise ValueError('option_a_unsup_aux_kl_weight must be >= 0.')
    if args.option_a_unsup_boundary_weight < 0.0:
        raise ValueError('option_a_unsup_boundary_weight must be >= 0.')
    if args.option_a_uncertainty_scale <= 0.0:
        raise ValueError('option_a_uncertainty_scale must be > 0.')
    if args.option_a_uncertainty_floor < 0.0 or args.option_a_uncertainty_floor > 1.0:
        raise ValueError('option_a_uncertainty_floor must be in [0, 1].')
