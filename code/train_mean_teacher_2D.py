import argparse
import logging
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn import BCEWithLogitsLoss
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm

from dataloaders import utils
from dataloaders.dataset import (BaseDataSets, RandomGenerator,
                                 TwoStreamBatchSampler)
from networks.net_factory import net_factory
from utils import losses, metrics, ramps
from val_2D import test_single_volume

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str,
                    default='ACDC/Mean_Teacher_OptionA', help='experiment_name')
parser.add_argument('--model', type=str,
                    default='unet', help='model_name')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--num_workers', type=int, default=4,
                    help='number of dataloader workers')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list,  default=[256, 256],
                    help='patch size of network input')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--num_classes', type=int,  default=4,
                    help='output channel of network')

# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=12,
                    help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=136,
                    help='labeled data')
# costs
parser.add_argument('--ema_decay', type=float,  default=0.99, help='ema_decay')
parser.add_argument('--consistency_type', type=str,
                    default="mse", help='consistency_type')
parser.add_argument('--consistency', type=float,
                    default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float,
                    default=200.0, help='consistency_rampup')
# Option A: boundary-aware consistency + confidence gating
parser.add_argument('--option_a_consistency_start', type=int, default=1000,
                    help='start iter for Option A unsupervised loss')
parser.add_argument('--option_a_boundary_width', type=int, default=2,
                    help='boundary band width in pixels')
parser.add_argument('--option_a_boundary_beta', type=float, default=1.0,
                    help='extra weight for boundary pixels')
parser.add_argument('--option_a_tau_in_start', type=float, default=0.95,
                    help='initial confidence threshold for interior pixels')
parser.add_argument('--option_a_tau_in_end', type=float, default=0.80,
                    help='final confidence threshold for interior pixels')
parser.add_argument('--option_a_tau_b_start', type=float, default=0.99,
                    help='initial confidence threshold for boundary pixels')
parser.add_argument('--option_a_tau_b_end', type=float, default=0.90,
                    help='final confidence threshold for boundary pixels')
parser.add_argument('--option_a_teacher_temperature', type=float, default=1.0,
                    help='temperature applied on teacher logits')
args = parser.parse_args()


def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "140": 1312}
    elif "Prostate":
        ref_dict = {"2": 27, "4": 53, "8": 120,
                    "12": 179, "16": 256, "21": 312, "42": 623}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]


def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def get_current_threshold(start, end, current_iter, max_iter):
    if max_iter <= 0:
        return end
    bounded_iter = max(0, min(current_iter, max_iter))
    return start + (end - start) * (bounded_iter / float(max_iter))


def build_boundary_band_mask(label_map, band_width):
    if band_width <= 0:
        return torch.zeros_like(label_map).float()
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


def option_a_consistency_loss(student_logits, teacher_logits, iter_num, max_iterations):
    if student_logits.shape[0] == 0:
        zero_loss = student_logits.sum() * 0.0
        zero_stat = student_logits.new_tensor(0.0)
        return zero_loss, zero_stat, zero_stat

    schedule_iter = max(0, iter_num - args.option_a_consistency_start)
    schedule_total = max(1, max_iterations - args.option_a_consistency_start)

    teacher_probs = torch.softmax(
        teacher_logits.detach() / args.option_a_teacher_temperature, dim=1)
    pseudo_confidence, pseudo_label = torch.max(teacher_probs, dim=1)

    boundary_mask = build_boundary_band_mask(
        pseudo_label, args.option_a_boundary_width)
    tau_in = get_current_threshold(
        args.option_a_tau_in_start, args.option_a_tau_in_end, schedule_iter, schedule_total)
    tau_b = get_current_threshold(
        args.option_a_tau_b_start, args.option_a_tau_b_end, schedule_iter, schedule_total)

    threshold_map = torch.full_like(pseudo_confidence, tau_in)
    threshold_map = torch.where(boundary_mask > 0.5,
                                torch.full_like(threshold_map, tau_b),
                                threshold_map)
    confidence_mask = (pseudo_confidence >= threshold_map).float()
    boundary_weight = 1.0 + args.option_a_boundary_beta * boundary_mask
    valid_weight = confidence_mask * boundary_weight

    per_pixel_ce = F.cross_entropy(student_logits, pseudo_label, reduction='none')
    zero_loss = (per_pixel_ce * valid_weight).sum() / (valid_weight.sum() + 1e-6)

    gate_ratio_all = confidence_mask.mean()
    gate_ratio_boundary = (
        confidence_mask * boundary_mask).sum() / (boundary_mask.sum() + 1e-6)
    return zero_loss, gate_ratio_all, gate_ratio_boundary


def validate_option_a_args():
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


def seed_worker(worker_id):
    random.seed(args.seed + worker_id)


def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations

    def create_model(ema=False):
        # Network definition
        model = net_factory(net_type=args.model, in_chns=1,
                            class_num=num_classes)
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model()
    ema_model = create_model(ema=True)

    db_train = BaseDataSets(base_dir=args.root_path, split="train", num=None, transform=transforms.Compose([
        RandomGenerator(args.patch_size)
    ]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")

    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path, args.labeled_num)
    print("Total silices is: {}, labeled slices is: {}".format(
        total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, batch_size, batch_size-args.labeled_bs)

    worker_init = seed_worker if args.num_workers > 0 else None
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler,
                             num_workers=args.num_workers, pin_memory=True, worker_init_fn=worker_init)

    model.train()

    valloader = DataLoader(db_val, batch_size=1, shuffle=False,
                           num_workers=0)

    optimizer = optim.SGD(model.parameters(), lr=base_lr,
                          momentum=0.9, weight_decay=0.0001)
    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):

            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            unlabeled_volume_batch = volume_batch[args.labeled_bs:]

            noise = torch.clamp(torch.randn_like(
                unlabeled_volume_batch) * 0.1, -0.2, 0.2)
            ema_inputs = unlabeled_volume_batch + noise

            outputs = model(volume_batch)
            outputs_soft = torch.softmax(outputs, dim=1)
            with torch.no_grad():
                ema_output = ema_model(ema_inputs)

            loss_ce = ce_loss(outputs[:args.labeled_bs],
                              label_batch[:][:args.labeled_bs].long())
            loss_dice = dice_loss(
                outputs_soft[:args.labeled_bs], label_batch[:args.labeled_bs].unsqueeze(1))
            supervised_loss = 0.5 * (loss_dice + loss_ce)
            consistency_weight = get_current_consistency_weight(iter_num//150)
            if iter_num < args.option_a_consistency_start:
                consistency_loss = outputs_soft[args.labeled_bs:].sum() * 0.0
                gate_ratio_all = torch.zeros(1, device=volume_batch.device)
                gate_ratio_boundary = torch.zeros(1, device=volume_batch.device)
            else:
                consistency_loss, gate_ratio_all, gate_ratio_boundary = option_a_consistency_loss(
                    outputs[args.labeled_bs:], ema_output, iter_num, max_iterations)
            loss = supervised_loss + consistency_weight * consistency_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, args.ema_decay, iter_num)
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_dice, iter_num)
            writer.add_scalar('info/consistency_loss',
                              consistency_loss, iter_num)
            writer.add_scalar('info/consistency_weight',
                              consistency_weight, iter_num)
            writer.add_scalar('info/gate_ratio_all',
                              gate_ratio_all, iter_num)
            writer.add_scalar('info/gate_ratio_boundary',
                              gate_ratio_boundary, iter_num)

            logging.info(
                'iteration %d : loss : %f, loss_ce: %f, loss_dice: %f' %
                (iter_num, loss.item(), loss_ce.item(), loss_dice.item()))

            if iter_num % 20 == 0:
                image = volume_batch[1, 0:1, :, :]
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(
                    outputs, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction',
                                 outputs[1, ...] * 50, iter_num)
                labs = label_batch[1, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for i_batch, sampled_batch in enumerate(valloader):
                    metric_i = test_single_volume(
                        sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1),
                                      metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1),
                                      metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]

                mean_hd95 = np.mean(metric_list, axis=0)[1]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)
                writer.add_scalar('info/val_mean_hd95', mean_hd95, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path,
                                                  'iter_{}_dice_{}.pth'.format(
                                                      iter_num, round(best_performance, 4)))
                    save_best = os.path.join(snapshot_path,
                                             '{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best)

                logging.info(
                    'iteration %d : mean_dice : %f mean_hd95 : %f' % (iter_num, performance, mean_hd95))
                model.train()

            if iter_num % 3000 == 0:
                save_mode_path = os.path.join(
                    snapshot_path, 'iter_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()
    return "Training Finished!"


if __name__ == "__main__":
    validate_option_a_args()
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

    snapshot_path = "../model/{}_{}_labeled/{}".format(
        args.exp, args.labeled_num, args.model)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('.', snapshot_path + '/code',
                    shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
