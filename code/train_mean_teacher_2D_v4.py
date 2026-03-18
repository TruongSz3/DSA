import argparse
import logging
import os
import random
import shutil
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataloaders.dataset import BaseDataSets, RandomGenerator, TwoStreamBatchSampler
from networks.net_factory import net_factory
from utils import losses, ramps
from utils.option_a_v2 import build_boundary_band_mask
from utils.option_a_v4 import (
    aggregate_teacher_predictions,
    build_distance_weight_map,
    build_zero_v4_stats,
    compute_boundary_supervision_loss,
    compute_distance_aware_segmentation_loss,
    compute_distance_regression_loss,
    compute_pyramid_supervised_loss,
    compute_signed_distance_targets,
    get_option_a_phase_weight,
    option_a_v4_consistency_loss,
    sample_stochastic_teacher_outputs,
    validate_option_a_v4_args,
)
from val_2D import test_single_volume_ds


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str,
                    default='ACDC/Mean_Teacher_OptionA_v4', help='experiment_name')
parser.add_argument('--model', type=str,
                    default='boundary_aware_urpc_distance_unet', help='model_name')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--num_workers', type=int, default=4,
                    help='number of dataloader workers')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list, default=[256, 256],
                    help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=4,
                    help='output channel of network')

parser.add_argument('--labeled_bs', type=int, default=12,
                    help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=136,
                    help='labeled data')

parser.add_argument('--ema_decay', type=float, default=0.99, help='ema_decay')
parser.add_argument('--consistency', type=float,
                    default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float,
                    default=200.0, help='consistency_rampup')

parser.add_argument('--option_a_consistency_start', type=int, default=1000,
                    help='start iter for Option A v4 unsupervised loss')
parser.add_argument('--option_a_consistency_rampup', type=int, default=1500,
                    help='sigmoid ramp-up iterations after Option A v4 starts')
parser.add_argument('--option_a_boundary_width', type=int, default=2,
                    help='boundary band width in pixels')
parser.add_argument('--option_a_boundary_beta', type=float, default=0.75,
                    help='extra weight for boundary pixels')
parser.add_argument('--option_a_tau_in_start', type=float, default=0.95,
                    help='initial confidence threshold for interior pixels')
parser.add_argument('--option_a_tau_in_end', type=float, default=0.82,
                    help='final confidence threshold for interior pixels')
parser.add_argument('--option_a_tau_b_start', type=float, default=0.97,
                    help='initial confidence threshold for boundary pixels')
parser.add_argument('--option_a_tau_b_end', type=float, default=0.88,
                    help='final confidence threshold for boundary pixels')
parser.add_argument('--option_a_teacher_temperature', type=float, default=1.1,
                    help='temperature applied on teacher logits')
parser.add_argument('--option_a_gate_gamma', type=float, default=2.0,
                    help='soft-gating sharpness')
parser.add_argument('--option_a_classwise_quantile', type=float, default=0.75,
                    help='quantile for adaptive class-wise thresholds')
parser.add_argument('--option_a_classwise_relax', type=float, default=0.10,
                    help='maximum class-wise threshold relaxation')
parser.add_argument('--option_a_classwise_min_pixels', type=int, default=32,
                    help='minimum pixels required before adapting class-wise thresholds')
parser.add_argument('--option_a_boundary_sup_weight', type=float, default=0.3,
                    help='weight for supervised boundary loss')
parser.add_argument('--option_a_aux_supervision_weight', type=float, default=0.5,
                    help='relative weight for auxiliary supervised segmentation heads')
parser.add_argument('--option_a_distance_main_weight', type=float, default=0.35,
                    help='weight for distance-aware main segmentation loss')
parser.add_argument('--option_a_distance_sup_weight', type=float, default=0.25,
                    help='weight for supervised distance-head regression')
parser.add_argument('--option_a_unsup_ce_weight', type=float, default=1.0,
                    help='weight for hard pseudo-label CE in Option A v4')
parser.add_argument('--option_a_unsup_kl_weight', type=float, default=0.5,
                    help='weight for soft KL consistency in Option A v4')
parser.add_argument('--option_a_unsup_aux_kl_weight', type=float, default=0.5,
                    help='weight for auxiliary KL consistency in Option A v4')
parser.add_argument('--option_a_self_urpc_weight', type=float, default=0.35,
                    help='weight for student-side URPC self-consistency')
parser.add_argument('--option_a_unsup_boundary_weight', type=float, default=0.25,
                    help='weight for unlabeled boundary consistency in Option A v4')
parser.add_argument('--option_a_unsup_distance_weight', type=float, default=0.2,
                    help='weight for unlabeled distance-head consistency in Option A v4')
parser.add_argument('--option_a_uncertainty_scale', type=float, default=1.0,
                    help='temperature-like scale for teacher disagreement weighting')
parser.add_argument('--option_a_uncertainty_floor', type=float, default=0.05,
                    help='minimum teacher reliability kept after rectification')
parser.add_argument('--option_a_teacher_mc_passes', type=int, default=3,
                    help='number of stochastic teacher passes on unlabeled data')
parser.add_argument('--option_a_teacher_input_noise', type=float, default=0.05,
                    help='standard deviation of teacher-side stochastic input noise')
parser.add_argument('--option_a_teacher_input_noise_clip', type=float, default=0.15,
                    help='clamp value for teacher-side stochastic input noise')
parser.add_argument('--option_a_student_uncertainty_scale', type=float, default=1.0,
                    help='scale for student self-consistency disagreement weighting')
parser.add_argument('--option_a_student_uncertainty_floor', type=float, default=0.1,
                    help='minimum student reliability kept during self-consistency')
parser.add_argument('--option_a_student_disagreement_weight', type=float, default=0.2,
                    help='penalty weight for student disagreement minimization')
parser.add_argument('--option_a_distance_clip', type=float, default=12.0,
                    help='clip value in pixels for signed distance targets')
parser.add_argument('--option_a_distance_sigma', type=float, default=3.0,
                    help='bandwidth in pixels for geometry weight maps')
parser.add_argument('--option_a_distance_weight_scale', type=float, default=1.0,
                    help='amplitude for distance-derived weight maps')
args = parser.parse_args()


def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if 'ACDC' in dataset:
        ref_dict = {'3': 68, '7': 136,
                    '14': 256, '21': 396, '28': 512, '35': 664, '140': 1312}
    elif 'Prostate' in dataset:
        ref_dict = {'2': 27, '4': 53, '8': 120,
                    '12': 179, '16': 256, '21': 312, '42': 623}
    else:
        print('Error')
    return ref_dict[str(patiens_num)]


def get_current_consistency_weight(epoch):
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def seed_worker(worker_id):
    random.seed(args.seed + worker_id)


def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.data.copy_(buffer.data)


def forward_model(model, inputs):
    if hasattr(model, 'forward_with_geometry'):
        outputs = model.forward_with_geometry(inputs)
        return list(outputs[:4]), outputs[4], outputs[5]
    if hasattr(model, 'forward_with_boundary'):
        outputs = model.forward_with_boundary(inputs)
        return list(outputs[:4]), outputs[4], None

    outputs = model(inputs)
    if isinstance(outputs, tuple):
        return list(outputs), None, None
    return [outputs], None, None


def train(args, snapshot_path):
    num_classes = args.num_classes
    base_lr = args.base_lr
    max_iterations = args.max_iterations

    def create_model(ema=False):
        model = net_factory(net_type=args.model, in_chns=1, class_num=num_classes)
        if ema:
            for param in model.parameters():
                param.detach_()
            model.eval()
        return model

    model = create_model()
    ema_model = create_model(ema=True)

    db_train = BaseDataSets(base_dir=args.root_path, split='train', num=None, transform=transforms.Compose([
        RandomGenerator(args.patch_size)
    ]))
    db_val = BaseDataSets(base_dir=args.root_path, split='val')

    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path, args.labeled_num)
    print('Total silices is: {}, labeled slices is: {}'.format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size - args.labeled_bs)

    worker_init = seed_worker if args.num_workers > 0 else None
    trainloader = DataLoader(
        db_train,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init,
    )
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=0)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info('{} iterations per epoch'.format(len(trainloader)))

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            unlabeled_volume_batch = volume_batch[args.labeled_bs:]

            student_logits_list, boundary_logits, distance_logits = forward_model(model, volume_batch)
            main_logits = student_logits_list[0]
            main_probs = torch.softmax(main_logits, dim=1)

            with torch.no_grad():
                teacher_seg_passes, teacher_boundary_passes, teacher_distance_passes = sample_stochastic_teacher_outputs(
                    ema_model,
                    unlabeled_volume_batch,
                    forward_model,
                    args.option_a_teacher_mc_passes,
                    args.option_a_teacher_input_noise,
                    args.option_a_teacher_input_noise_clip,
                )
                teacher_targets = aggregate_teacher_predictions(
                    teacher_seg_passes,
                    teacher_boundary_passes,
                    teacher_distance_passes,
                    args.option_a_teacher_temperature,
                    args.option_a_uncertainty_scale,
                    args.option_a_uncertainty_floor,
                )

            labeled_labels = label_batch[:args.labeled_bs]
            loss_ce = ce_loss(main_logits[:args.labeled_bs], labeled_labels.long())
            loss_dice = dice_loss(main_probs[:args.labeled_bs], labeled_labels.unsqueeze(1))
            supervised_seg_loss = compute_pyramid_supervised_loss(
                [logits[:args.labeled_bs] for logits in student_logits_list],
                labeled_labels,
                ce_loss,
                dice_loss,
                args.option_a_aux_supervision_weight,
            )

            distance_targets = compute_signed_distance_targets(
                labeled_labels, num_classes, args.option_a_distance_clip)
            distance_weight_map = build_distance_weight_map(
                distance_targets,
                args.option_a_distance_clip,
                args.option_a_distance_sigma,
                args.option_a_distance_weight_scale,
            )
            distance_main_loss = compute_distance_aware_segmentation_loss(
                main_logits[:args.labeled_bs], labeled_labels, distance_weight_map)

            boundary_supervised_loss = main_logits.sum() * 0.0
            if boundary_logits is not None:
                boundary_target = build_boundary_band_mask(
                    labeled_labels, args.option_a_boundary_width)
                boundary_supervised_loss = compute_boundary_supervision_loss(
                    boundary_logits[:args.labeled_bs], boundary_target)

            distance_supervised_loss = main_logits.sum() * 0.0
            if distance_logits is not None:
                distance_supervised_loss = compute_distance_regression_loss(
                    distance_logits[:args.labeled_bs], distance_targets, distance_weight_map)

            supervised_total = supervised_seg_loss
            supervised_total = supervised_total + args.option_a_distance_main_weight * distance_main_loss
            supervised_total = supervised_total + args.option_a_boundary_sup_weight * boundary_supervised_loss
            supervised_total = supervised_total + args.option_a_distance_sup_weight * distance_supervised_loss

            consistency_weight = get_current_consistency_weight(iter_num // 150)
            option_a_phase_weight = get_option_a_phase_weight(
                iter_num, args.option_a_consistency_start, args.option_a_consistency_rampup)

            consistency_loss = main_logits.sum() * 0.0
            option_stats = build_zero_v4_stats(main_logits)
            if option_a_phase_weight > 0.0:
                consistency_loss, option_stats = option_a_v4_consistency_loss(
                    [logits[args.labeled_bs:] for logits in student_logits_list],
                    None if boundary_logits is None else boundary_logits[args.labeled_bs:],
                    None if distance_logits is None else distance_logits[args.labeled_bs:],
                    teacher_targets,
                    iter_num,
                    max_iterations,
                    args,
                )

            loss = supervised_total + consistency_weight * option_a_phase_weight * consistency_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, args.ema_decay, iter_num)
            ema_model.eval()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num += 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_dice, iter_num)
            writer.add_scalar('info/supervised_seg_loss', supervised_seg_loss, iter_num)
            writer.add_scalar('info/distance_main_loss', distance_main_loss, iter_num)
            writer.add_scalar('info/boundary_supervised_loss', boundary_supervised_loss, iter_num)
            writer.add_scalar('info/distance_supervised_loss', distance_supervised_loss, iter_num)
            writer.add_scalar('info/supervised_total', supervised_total, iter_num)
            writer.add_scalar('info/consistency_loss', consistency_loss, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('info/option_a_phase_weight', option_a_phase_weight, iter_num)
            writer.add_scalar('info/unsup_ce', option_stats['unsup_ce'], iter_num)
            writer.add_scalar('info/unsup_kl', option_stats['unsup_kl'], iter_num)
            writer.add_scalar('info/unsup_aux_kl', option_stats['unsup_aux_kl'], iter_num)
            writer.add_scalar('info/unsup_self_urpc', option_stats['unsup_self_urpc'], iter_num)
            writer.add_scalar('info/unsup_boundary', option_stats['unsup_boundary'], iter_num)
            writer.add_scalar('info/unsup_distance', option_stats['unsup_distance'], iter_num)
            writer.add_scalar('info/gate_ratio_all', option_stats['gate_ratio_all'], iter_num)
            writer.add_scalar('info/gate_ratio_boundary', option_stats['gate_ratio_boundary'], iter_num)
            writer.add_scalar('info/gate_strength_all', option_stats['gate_strength_all'], iter_num)
            writer.add_scalar('info/gate_strength_boundary', option_stats['gate_strength_boundary'], iter_num)
            writer.add_scalar('info/teacher_disagreement', option_stats['teacher_disagreement'], iter_num)
            writer.add_scalar('info/teacher_reliability', option_stats['teacher_reliability'], iter_num)
            writer.add_scalar('info/student_disagreement', option_stats['student_disagreement'], iter_num)
            writer.add_scalar('info/student_reliability', option_stats['student_reliability'], iter_num)
            writer.add_scalar('info/tau_in_mean', option_stats['tau_in_mean'], iter_num)
            writer.add_scalar('info/tau_b_mean', option_stats['tau_b_mean'], iter_num)

            logging.info(
                'iteration %d : loss %f, sup %f, dist_sup %f, unsup %f, teacher_dis %f, student_dis %f' % (
                    iter_num,
                    loss.item(),
                    supervised_total.item(),
                    distance_supervised_loss.item(),
                    consistency_loss.item(),
                    option_stats['teacher_disagreement'].item(),
                    option_stats['student_disagreement'].item(),
                ))

            if iter_num % 20 == 0:
                image = volume_batch[1, 0:1, :, :]
                writer.add_image('train/Image', image, iter_num)
                prediction = torch.argmax(torch.softmax(main_logits, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction', prediction[1, ...] * 50, iter_num)
                labs = label_batch[1, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)
                if boundary_logits is not None:
                    writer.add_image('train/BoundaryPrediction', torch.sigmoid(boundary_logits[1, ...]), iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = test_single_volume_ds(
                        sampled_batch['image'], sampled_batch['label'], model,
                        classes=num_classes, patch_size=args.patch_size)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)

                for class_i in range(num_classes - 1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i + 1),
                                      metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i + 1),
                                      metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                mean_hd95 = np.mean(metric_list, axis=0)[1]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)
                writer.add_scalar('info/val_mean_hd95', mean_hd95, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(
                        snapshot_path,
                        'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best)

                logging.info('iteration %d : mean_dice %f mean_hd95 %f' % (
                    iter_num, performance, mean_hd95))
                model.train()

            if iter_num % 3000 == 0:
                save_mode_path = os.path.join(snapshot_path, 'iter_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info('save model to {}'.format(save_mode_path))

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()
    return 'Training Finished!'


if __name__ == '__main__':
    validate_option_a_v4_args(args)
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = '../model/{}_{}_labeled/{}'.format(
        args.exp, args.labeled_num, args.model)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('.', snapshot_path + '/code',
                    shutil.ignore_patterns('.git', '__pycache__'))

    logging.basicConfig(filename=snapshot_path + '/log.txt', level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
