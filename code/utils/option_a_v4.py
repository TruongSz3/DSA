import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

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
from utils.option_a_v3 import compute_pyramid_supervised_loss


def compute_signed_distance_targets(label_map, num_classes, clip_value):
    label_np = label_map.detach().cpu().numpy()
    batch_size, height, width = label_np.shape
    distance_targets = np.zeros((batch_size, num_classes, height, width), dtype=np.float32)

    for batch_index in range(batch_size):
        for class_index in range(num_classes):
            class_mask = label_np[batch_index] == class_index
            inside_distance = distance_transform_edt(class_mask)
            outside_distance = distance_transform_edt(~class_mask)
            signed_distance = inside_distance - outside_distance
            distance_targets[batch_index, class_index] = np.clip(
                signed_distance / float(max(clip_value, 1e-6)), -1.0, 1.0)

    return torch.from_numpy(distance_targets).to(label_map.device)


def build_distance_weight_map(distance_targets, clip_value, sigma, weight_scale):
    sigma_norm = max(sigma / float(max(clip_value, 1e-6)), 1e-6)
    min_abs_distance = distance_targets.abs().amin(dim=1)
    return 1.0 + weight_scale * torch.exp(
        -(min_abs_distance ** 2) / (2.0 * sigma_norm ** 2)
    )


def weighted_multiclass_dice_loss(prob_map, label_map, weight_map=None, eps=1e-6):
    target_map = F.one_hot(label_map.long(), num_classes=prob_map.shape[1]).permute(0, 3, 1, 2).float()
    if weight_map is None:
        weight_map = torch.ones_like(label_map, dtype=prob_map.dtype)
    weight_map = weight_map.unsqueeze(1).float()

    intersection = torch.sum(prob_map * target_map * weight_map, dim=(0, 2, 3))
    prob_sum = torch.sum(prob_map * weight_map, dim=(0, 2, 3))
    target_sum = torch.sum(target_map * weight_map, dim=(0, 2, 3))
    dice_score = (2.0 * intersection + eps) / (prob_sum + target_sum + eps)
    return 1.0 - dice_score.mean()


def compute_distance_aware_segmentation_loss(segmentation_logits, label_map, distance_weight_map):
    probability_map = torch.softmax(segmentation_logits, dim=1)
    weighted_ce = masked_mean(
        F.cross_entropy(segmentation_logits, label_map.long(), reduction='none'),
        distance_weight_map,
    )
    weighted_dice = weighted_multiclass_dice_loss(probability_map, label_map, distance_weight_map)
    return 0.5 * (weighted_ce + weighted_dice)


def compute_distance_regression_loss(distance_logits, distance_targets, weight_map=None):
    per_pixel_loss = F.smooth_l1_loss(torch.tanh(distance_logits), distance_targets, reduction='none').mean(dim=1)
    return masked_mean(per_pixel_loss, weight_map)


def weighted_multiclass_kl(student_logits, teacher_probs, pixel_weight):
    per_pixel_kl = F.kl_div(
        F.log_softmax(student_logits, dim=1),
        teacher_probs,
        reduction='none').sum(dim=1)
    return masked_mean(per_pixel_kl, pixel_weight)


def set_batchnorm_eval(module):
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()


def sample_stochastic_teacher_outputs(model, inputs, forward_fn, mc_passes,
                                      input_noise_std, input_noise_clip):
    was_training = model.training
    segmentation_passes = []
    boundary_passes = []
    distance_passes = []

    model.train()
    model.apply(set_batchnorm_eval)
    with torch.no_grad():
        for _ in range(mc_passes):
            teacher_inputs = inputs
            if input_noise_std > 0.0:
                noise = torch.clamp(
                    torch.randn_like(inputs) * input_noise_std,
                    -input_noise_clip,
                    input_noise_clip,
                )
                teacher_inputs = inputs + noise
            segmentation_logits, boundary_logits, distance_logits = forward_fn(model, teacher_inputs)
            segmentation_passes.append([logits.detach() for logits in segmentation_logits])
            boundary_passes.append(None if boundary_logits is None else boundary_logits.detach())
            distance_passes.append(None if distance_logits is None else distance_logits.detach())

    if was_training:
        model.train()
    else:
        model.eval()
    return segmentation_passes, boundary_passes, distance_passes


def aggregate_teacher_predictions(segmentation_passes, boundary_passes,
                                  distance_passes, teacher_temperature,
                                  uncertainty_scale, uncertainty_floor):
    teacher_head_probs = []
    for segmentation_logits in segmentation_passes:
        for logits in segmentation_logits:
            teacher_head_probs.append(torch.softmax(logits / teacher_temperature, dim=1))

    teacher_mean_prob = torch.stack(teacher_head_probs, dim=0).mean(dim=0)
    disagreement_maps = []
    for head_prob in teacher_head_probs:
        disagreement_maps.append(
            F.kl_div(
                torch.log(head_prob.clamp_min(1e-6)),
                teacher_mean_prob,
                reduction='none').sum(dim=1)
        )
    disagreement_map = torch.stack(disagreement_maps, dim=0).mean(dim=0)
    reliability_weight = torch.exp(-disagreement_map / uncertainty_scale).clamp_(
        min=uncertainty_floor, max=1.0)

    teacher_boundary_target = None
    valid_boundary = [torch.sigmoid(logits).squeeze(1) for logits in boundary_passes if logits is not None]
    if valid_boundary:
        teacher_boundary_target = torch.stack(valid_boundary, dim=0).mean(dim=0)

    teacher_distance_target = None
    valid_distance = [torch.tanh(logits) for logits in distance_passes if logits is not None]
    if valid_distance:
        teacher_distance_target = torch.stack(valid_distance, dim=0).mean(dim=0)

    return {
        'teacher_mean_prob': teacher_mean_prob,
        'teacher_disagreement': disagreement_map,
        'teacher_reliability': reliability_weight,
        'teacher_boundary_target': teacher_boundary_target,
        'teacher_distance_target': teacher_distance_target,
    }


def compute_student_urpc_self_consistency(student_logits_list, base_pixel_weight, args):
    student_probs = [torch.softmax(logits, dim=1) for logits in student_logits_list]
    student_mean_prob = torch.stack(student_probs, dim=0).mean(dim=0).detach()
    loss_terms = []
    disagreement_terms = []
    reliability_terms = []

    for student_prob in student_probs:
        disagreement_map = F.kl_div(
            torch.log(student_prob.clamp_min(1e-6)),
            student_mean_prob,
            reduction='none').sum(dim=1)
        student_reliability = torch.exp(
            -disagreement_map / args.option_a_student_uncertainty_scale).clamp_(
                min=args.option_a_student_uncertainty_floor, max=1.0)
        rectified_weight = base_pixel_weight * student_reliability
        consistency_map = torch.sum((student_prob - student_mean_prob) ** 2, dim=1)
        loss_terms.append(masked_mean(consistency_map, rectified_weight))
        disagreement_terms.append(masked_mean(disagreement_map, base_pixel_weight))
        reliability_terms.append(student_reliability.mean())

    self_consistency = torch.stack(loss_terms).mean()
    disagreement_penalty = torch.stack(disagreement_terms).mean()
    total_loss = self_consistency + args.option_a_student_disagreement_weight * disagreement_penalty
    return total_loss, {
        'student_disagreement': disagreement_penalty,
        'student_reliability': torch.stack(reliability_terms).mean(),
    }


def build_zero_v4_stats(reference_tensor):
    zero_stat = reference_tensor.new_tensor(0.0)
    return {
        'unsup_ce': zero_stat,
        'unsup_kl': zero_stat,
        'unsup_aux_kl': zero_stat,
        'unsup_self_urpc': zero_stat,
        'unsup_boundary': zero_stat,
        'unsup_distance': zero_stat,
        'gate_ratio_all': zero_stat,
        'gate_ratio_boundary': zero_stat,
        'gate_strength_all': zero_stat,
        'gate_strength_boundary': zero_stat,
        'teacher_disagreement': zero_stat,
        'teacher_reliability': zero_stat,
        'student_disagreement': zero_stat,
        'student_reliability': zero_stat,
        'tau_in_mean': zero_stat,
        'tau_b_mean': zero_stat,
    }


def option_a_v4_consistency_loss(student_logits_list, student_boundary_logits,
                                 student_distance_logits, teacher_targets,
                                 iter_num, max_iterations, args):
    if student_logits_list[0].shape[0] == 0:
        zero_loss = student_logits_list[0].sum() * 0.0
        return zero_loss, build_zero_v4_stats(student_logits_list[0])

    schedule_iter = max(0, iter_num - args.option_a_consistency_start)
    schedule_total = max(1, max_iterations - args.option_a_consistency_start)
    tau_in = get_current_threshold(
        args.option_a_tau_in_start, args.option_a_tau_in_end, schedule_iter, schedule_total)
    tau_b = get_current_threshold(
        args.option_a_tau_b_start, args.option_a_tau_b_end, schedule_iter, schedule_total)

    teacher_mean_prob = teacher_targets['teacher_mean_prob']
    teacher_boundary_target = teacher_targets['teacher_boundary_target']
    teacher_distance_target = teacher_targets['teacher_distance_target']
    reliability_weight = teacher_targets['teacher_reliability']

    pseudo_confidence, pseudo_label = torch.max(teacher_mean_prob, dim=1)
    hard_boundary_mask = build_boundary_band_mask(pseudo_label, args.option_a_boundary_width)
    soft_boundary_target = build_soft_boundary_target(teacher_mean_prob, args.option_a_boundary_width)
    boundary_sources = [hard_boundary_mask, soft_boundary_target]
    if teacher_boundary_target is not None:
        boundary_sources.append(teacher_boundary_target)
    merged_boundary_target = torch.stack(boundary_sources, dim=0).mean(dim=0).clamp_(0.0, 1.0)

    distance_emphasis = hard_boundary_mask
    if teacher_distance_target is not None:
        sigma_norm = max(args.option_a_distance_sigma / float(max(args.option_a_distance_clip, 1e-6)), 1e-6)
        distance_emphasis = torch.exp(
            -(teacher_distance_target.abs().amin(dim=1) ** 2) / (2.0 * sigma_norm ** 2)
        ).clamp_(0.0, 1.0)
    boundary_emphasis = torch.maximum(merged_boundary_target, distance_emphasis)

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
    unsup_kl = weighted_multiclass_kl(student_logits_list[0], teacher_mean_prob, pixel_weight)
    aux_kl_terms = [
        weighted_multiclass_kl(aux_logits, teacher_mean_prob, pixel_weight)
        for aux_logits in student_logits_list[1:]
    ]
    unsup_aux_kl = torch.stack(aux_kl_terms).mean() if aux_kl_terms else unsup_ce * 0.0

    self_urpc_loss, self_urpc_stats = compute_student_urpc_self_consistency(
        student_logits_list, pixel_weight, args)

    total_unsup = (
        args.option_a_unsup_ce_weight * unsup_ce +
        args.option_a_unsup_kl_weight * unsup_kl +
        args.option_a_unsup_aux_kl_weight * unsup_aux_kl +
        args.option_a_self_urpc_weight * self_urpc_loss
    )

    unsup_boundary = student_logits_list[0].sum() * 0.0
    if student_boundary_logits is not None:
        boundary_logits = student_boundary_logits.squeeze(1)
        boundary_bce = masked_mean(
            F.binary_cross_entropy_with_logits(
                boundary_logits, merged_boundary_target, reduction='none'),
            pixel_weight,
        )
        boundary_dice = weighted_binary_dice_loss(
            torch.sigmoid(boundary_logits), merged_boundary_target, pixel_weight)
        unsup_boundary = boundary_bce + boundary_dice
        total_unsup = total_unsup + args.option_a_unsup_boundary_weight * unsup_boundary

    unsup_distance = student_logits_list[0].sum() * 0.0
    if student_distance_logits is not None and teacher_distance_target is not None:
        unsup_distance = compute_distance_regression_loss(
            student_distance_logits, teacher_distance_target, pixel_weight)
        total_unsup = total_unsup + args.option_a_unsup_distance_weight * unsup_distance

    boundary_region = hard_boundary_mask > 0.5
    stats = {
        'unsup_ce': unsup_ce,
        'unsup_kl': unsup_kl,
        'unsup_aux_kl': unsup_aux_kl,
        'unsup_self_urpc': self_urpc_loss,
        'unsup_boundary': unsup_boundary,
        'unsup_distance': unsup_distance,
        'gate_ratio_all': (gate_weight > 0).float().mean(),
        'gate_ratio_boundary': masked_mean((gate_weight > 0).float(), boundary_region.float()),
        'gate_strength_all': gate_weight.mean(),
        'gate_strength_boundary': masked_mean(gate_weight, boundary_region.float()),
        'teacher_disagreement': teacher_targets['teacher_disagreement'].mean(),
        'teacher_reliability': reliability_weight.mean(),
        'student_disagreement': self_urpc_stats['student_disagreement'],
        'student_reliability': self_urpc_stats['student_reliability'],
        'tau_in_mean': class_tau_in.mean(),
        'tau_b_mean': class_tau_b.mean(),
    }
    return total_unsup, stats


def validate_option_a_v4_args(args):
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
    if args.option_a_distance_main_weight < 0.0:
        raise ValueError('option_a_distance_main_weight must be >= 0.')
    if args.option_a_distance_sup_weight < 0.0:
        raise ValueError('option_a_distance_sup_weight must be >= 0.')
    if args.option_a_unsup_ce_weight < 0.0:
        raise ValueError('option_a_unsup_ce_weight must be >= 0.')
    if args.option_a_unsup_kl_weight < 0.0:
        raise ValueError('option_a_unsup_kl_weight must be >= 0.')
    if args.option_a_unsup_aux_kl_weight < 0.0:
        raise ValueError('option_a_unsup_aux_kl_weight must be >= 0.')
    if args.option_a_self_urpc_weight < 0.0:
        raise ValueError('option_a_self_urpc_weight must be >= 0.')
    if args.option_a_unsup_boundary_weight < 0.0:
        raise ValueError('option_a_unsup_boundary_weight must be >= 0.')
    if args.option_a_unsup_distance_weight < 0.0:
        raise ValueError('option_a_unsup_distance_weight must be >= 0.')
    if args.option_a_uncertainty_scale <= 0.0:
        raise ValueError('option_a_uncertainty_scale must be > 0.')
    if args.option_a_uncertainty_floor < 0.0 or args.option_a_uncertainty_floor > 1.0:
        raise ValueError('option_a_uncertainty_floor must be in [0, 1].')
    if args.option_a_teacher_mc_passes < 1:
        raise ValueError('option_a_teacher_mc_passes must be >= 1.')
    if args.option_a_teacher_input_noise < 0.0:
        raise ValueError('option_a_teacher_input_noise must be >= 0.')
    if args.option_a_teacher_input_noise_clip < 0.0:
        raise ValueError('option_a_teacher_input_noise_clip must be >= 0.')
    if args.option_a_student_uncertainty_scale <= 0.0:
        raise ValueError('option_a_student_uncertainty_scale must be > 0.')
    if args.option_a_student_uncertainty_floor < 0.0 or args.option_a_student_uncertainty_floor > 1.0:
        raise ValueError('option_a_student_uncertainty_floor must be in [0, 1].')
    if args.option_a_student_disagreement_weight < 0.0:
        raise ValueError('option_a_student_disagreement_weight must be >= 0.')
    if args.option_a_distance_clip <= 0.0:
        raise ValueError('option_a_distance_clip must be > 0.')
    if args.option_a_distance_sigma <= 0.0:
        raise ValueError('option_a_distance_sigma must be > 0.')
    if args.option_a_distance_weight_scale < 0.0:
        raise ValueError('option_a_distance_weight_scale must be >= 0.')
