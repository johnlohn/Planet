import os
import sys
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from tensorboardX import SummaryWriter

from dataloaders.dataloader import CaFNetDataLoader

from models.losses import *
from utils.utils import post_process_depth, flip_lr, compute_errors

# 导入所有模型

from models.basemodel import CaFNet_student as basemodel
from models.gemodel import GEModel as gemodel
from models.gemodel_ls import GEModelLearnableSigma as gemodel_ls
from models.kdemodel import KDEModel as kdemodel
from models.progressfusionmodel import ProgressiveFusionModel
from models.gaussian_progressive_fusion_model import GaussianProgressiveFusionModel
from models.hybridradarencodermodel import HybridRadarModel

os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"

def convert_arg_line_to_args(arg_line):
    for arg in arg_line.split():
        if not arg.strip():
            continue
        yield arg

def weights_init_xavier(m):
    if isinstance(m, nn.Conv2d):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)

def get_dataloader_class(model_name):
    """根据模型名称选择合适的dataloader"""
    
    # 所有模型都使用CaFNetDataLoader
    print(f"使用CaFNetDataLoader for {model_name}")
    return CaFNetDataLoader

def add_model_specific_params(args):
    """根据模型名称添加模型特定的参数"""
    
    # 模型特定参数的默认值
    model_specific_defaults = {
        'gemodel': {
            'gaussian_sigma': 0.5,  # 高斯核的标准差（固定模式）
        },
        'gemodel_ls': {
            'initial_gaussian_sigma': 0.5,  # 高斯核的初始sigma值（可学习模式）
        },
        'GaussianProgressiveFusion': {
            'gaussian_sigma': 0.5,  # 高斯核的标准差
        },
        'HybridRadarModel': {
            'gaussian_sigma': 0.5,  # 高斯核的标准差
            'grid_size': 64,  # 输出网格分辨率
        }
    }
    
    # 为当前模型添加特定参数（兼容时间戳前缀的模型名）
    original_model_name = args.model_name
    if '_' in args.model_name and len(args.model_name.split('_')) >= 2:
        parts = args.model_name.split('_')
        if len(parts) >= 2 and parts[0].count('-') == 5:
            original_model_name = parts[-1]
    if original_model_name in model_specific_defaults:
        defaults = model_specific_defaults[original_model_name]
        for param_name, default_value in defaults.items():
            if not hasattr(args, param_name):
                setattr(args, param_name, default_value)
                print(f"为模型 {original_model_name} 添加参数 {param_name} = {default_value}")

def create_model(args):
    """模型工厂函数 - 根据模型名称创建对应的模型"""
    
    # 添加模型特定参数到args
    add_model_specific_params(args)
    
    # 提取原始模型名称（去掉时间戳）
    original_model_name = args.model_name
    if '_' in args.model_name and len(args.model_name.split('_')) >= 2:
        # 检查是否是时间戳格式 (YYYY-MM-DD-HH-MM-SS_modelname)
        parts = args.model_name.split('_')
        # 检查第一部分是否包含5个'-'（时间戳格式：YYYY-MM-DD-HH-MM-SS）
        if len(parts) >= 2 and parts[0].count('-') == 5:  # 时间戳格式
            # 时间戳格式：2025-10-19-02-26-25_GaussianProgressiveFusion
            # 取最后一个部分作为模型名称
            original_model_name = parts[-1]
        else:
            original_model_name = args.model_name  # 保持原样
    
    model_configs = {
        'basemodel': {
            'class': basemodel,
            'forward_args': ['image', 'radar'],
            'description': '基础模型',
            'specific_params': []
        },
        'gemodel': {
            'class': gemodel,
            'forward_args': ['image', 'radar'],
            'description': '高斯编码模型（固定sigma）',
            'specific_params': ['gaussian_sigma']
        },
        'gemodel_ls': {
            'class': gemodel_ls,
            'forward_args': ['image', 'radar'],
            'description': '高斯编码模型（可学习sigma）',
            'specific_params': ['initial_gaussian_sigma']
        },
        'kdemodel': {
            'class': kdemodel,
            'forward_args': ['image', 'radar'],
            'description': 'KDE模型',
            'specific_params': []
        },
        'ProgressiveFusion': {
            'class': ProgressiveFusionModel,
            'forward_args': ['image', 'radar'],
            'description': '渐进式融合模型',
            'specific_params': []
        },
        'GaussianProgressiveFusion': {
            'class': GaussianProgressiveFusionModel,
            'forward_args': ['image', 'radar'],
            'description': '高斯渐进式融合模型（融合gemodel和progressfusionmodel）',
            'specific_params': ['gaussian_sigma']
        },
        'HybridRadarModel': {
            'class': HybridRadarModel,
            'forward_args': ['image', 'radar'],
            'description': '混合雷达模型（稀疏卷积 + 高斯扩展）',
            'specific_params': ['gaussian_sigma', 'grid_size']
        }
    }
    
    if original_model_name not in model_configs:
        available_models = list(model_configs.keys())
        raise ValueError(f"未知的模型名称: {original_model_name}. 可用模型: {available_models}")
    
    config = model_configs[original_model_name]
    model_class = config['class']
    
    print(f"创建模型: {original_model_name} - {config['description']}")
    print(f"前向传播参数: {config['forward_args']}")
    
    return model_class(args), config

def get_model_forward_args(model_config, sample_batched):
    """根据模型配置获取前向传播参数"""
    forward_args = model_config['forward_args']
    args_dict = {
        'image': sample_batched['image'],
        'radar': sample_batched['radar'],
        'radar_channels': sample_batched['radar'],
        'radar_points': sample_batched.get('radar_points'),
        'uv_coords': sample_batched.get('uv_coords'),
        'valid_mask': sample_batched.get('valid_mask')
    }
    
    # 只返回模型实际需要的参数
    result_args = []
    for arg in forward_args:
        if arg in args_dict and args_dict[arg] is not None:
            result_args.append(args_dict[arg])
        elif arg in ['uv_coords', 'valid_mask', 'radar_points']:
            # 对于PLANet模型特有的参数，如果不存在则跳过
            continue
        else:
            # 对于必需参数，如果不存在则报错
            raise ValueError(f"模型需要参数 {arg}，但数据中不存在")
    
    return result_args

parser = argparse.ArgumentParser(description='Multi-Model Training Framework', fromfile_prefix_chars='@')
parser.convert_arg_line_to_args = convert_arg_line_to_args

# ======= Core =======
parser.add_argument('--mode',                                       type=str, default='train', help='train or test')
parser.add_argument('--model_name',                                 type=str, default='basemodel', 
                   help='模型名称: basemodel, gemodel, gemodel_ls, kdemodel, ProgressiveFusion, GaussianProgressiveFusion, HybridRadarModel')
parser.add_argument('--main_path',                                  type=str, required=True)

# ======= Data paths =======
parser.add_argument('--train_radar_path',                           type=str, required=True)
parser.add_argument('--train_image_path',                           type=str, required=True)
parser.add_argument('--train_ground_truth_path',                    type=str, required=True)

parser.add_argument('--test_image_path',                            type=str, required=True)
parser.add_argument('--test_ground_truth_path',                     type=str, required=True)
parser.add_argument('--test_radar_path',                            type=str, required=True)

# ======= Model =======
parser.add_argument('--k',                                          type=int, default=4)
parser.add_argument('--encoder_radar',                              type=str, default='mobilenetv2')
parser.add_argument('--radar_input_channels',                       type=int, default=4)

parser.add_argument('--encoder',                                    type=str, default='mobilenetv2')
parser.add_argument('--n_filters_decoder',                          type=int, nargs='+', default=[512, 128, 128, 64, 32])
parser.add_argument('--input_height',                               type=int, default=352)
parser.add_argument('--input_width',                                type=int, default=704)
parser.add_argument('--max_depth',                                  type=float, default=100)

# ======= 模型特定参数 =======
parser.add_argument('--initial_gaussian_sigma', type=float, default=0.5, 
                   help='高斯核的初始sigma值 (用于gemodel_ls)')
parser.add_argument('--gaussian_sigma', type=float, default=0.5, 
                   help='高斯核的标准差 (用于gemodel、GaussianProgressiveFusion和HybridRadarModel)')
parser.add_argument('--grid_size', type=int, default=64, 
                   help='输出网格分辨率 (用于HybridRadarModel)')

# ======= Logging / Checkpoints =======
parser.add_argument('--log_directory',                              type=str, default='')
parser.add_argument('--checkpoint_path',                            type=str, default='')
parser.add_argument('--log_freq',                                   type=int, default=100)
parser.add_argument('--save_freq',                                  type=int, default=500)

# ======= Train =======
parser.add_argument('--weight_decay',                               type=float, default=1e-2)
parser.add_argument('--retrain',                                    action='store_true')
parser.add_argument('--adam_eps',                                   type=float, default=1e-6)
parser.add_argument('--reg_loss',                                   type=str, default='l1', choices=['l1','l2','silog'])
parser.add_argument('--w_smoothness',                               type=float, default=0.00)
parser.add_argument('--variance_focus',                             type=float, default=0.85)

parser.add_argument('--batch_size',                                 type=int, default=4)
parser.add_argument('--num_epochs',                                 type=int, default=100)
parser.add_argument('--learning_rate',                              type=float, default=1e-4)
parser.add_argument('--end_learning_rate',                          type=float, default=-1)
parser.add_argument('--num_threads',                                type=int, default=1)

# ======= Eval =======
parser.add_argument('--do_online_eval',                             action='store_true')
parser.add_argument('--min_depth_eval',                             type=float, default=1e-3)
parser.add_argument('--max_depth_eval',                             type=float, default=80)
parser.add_argument('--eval_freq',                                  type=int, default=500)
parser.add_argument('--eval_summary_directory',                     type=str, default='')

# ======= Distributed =======
parser.add_argument('--distributed',                                action='store_true', help='use DistributedDataParallel')
parser.add_argument('--dist_url',                                   default='env://', type=str, help='url to set up distributed training')
parser.add_argument('--local_rank',                                 default=-1, type=int, help='local rank passed by torchrun')
parser.add_argument('--seed',                                       default=42, type=int)

eval_metrics = ['silog', 'abs_rel', 'log10', 'rms', 'sq_rel', 'log_rms', 'mae', 'd1', 'd2', 'd3']

# ------------------ Distributed helpers ------------------
def init_distributed_mode(args):
    args.distributed = args.distributed or ("RANK" in os.environ and "WORLD_SIZE" in os.environ)
    if not args.distributed:
        args.rank = 0
        args.world_size = 1
        args.local_rank = -1 if args.local_rank is None else args.local_rank
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.local_rank == -1:
        args.local_rank = int(os.environ["LOCAL_RANK"])
    args.rank = int(os.environ["RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend='nccl', init_method=args.dist_url, world_size=args.world_size, rank=args.rank)
    dist.barrier()
    return torch.device('cuda', args.local_rank)

def is_main_process(args):
    return (not args.distributed) or args.rank == 0

def cleanup_distributed(args):
    if args.distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

# ------------------ Eval ------------------
def online_eval(model, dataloader_eval, device_index, args, model_config, post_process=False):
    model.eval()
    eval_measures = torch.zeros(11, device=device_index if device_index is not None else 'cpu')

    for _, eval_sample_batched in enumerate(tqdm(dataloader_eval, disable=not is_main_process(args))):
        with torch.no_grad():
            # 所有模型都使用相同的GPU数据传输
            eval_sample_batched['image'] = eval_sample_batched['image'].cuda(device_index, non_blocking=True)
            eval_sample_batched['radar'] = eval_sample_batched['radar'].cuda(device_index, non_blocking=True)
            
            gt_depth = eval_sample_batched['depth']

            # 获取模型前向传播参数
            forward_args = get_model_forward_args(model_config, eval_sample_batched)
            pred_depth = model(*forward_args)

            if post_process:
                # 翻转处理
                eval_sample_batched['image'] = flip_lr(eval_sample_batched['image'])
                eval_sample_batched['radar'] = flip_lr(eval_sample_batched['radar'])
                
                pred_depth_flipped = model(*get_model_forward_args(model_config, eval_sample_batched))
                pred_depth = post_process_depth(pred_depth, pred_depth_flipped)

            pred_depth = pred_depth.detach().cpu().numpy().squeeze()
            gt_depth = gt_depth.cpu().numpy().squeeze()

        pred_depth[pred_depth < args.min_depth_eval] = args.min_depth_eval
        pred_depth[pred_depth > args.max_depth_eval] = args.max_depth_eval
        pred_depth[np.isinf(pred_depth)] = args.max_depth_eval
        pred_depth[np.isnan(pred_depth)] = args.min_depth_eval

        valid_mask = np.logical_and(gt_depth > args.min_depth_eval, gt_depth < args.max_depth_eval)
        measures = compute_errors(gt_depth[valid_mask], pred_depth[valid_mask])

        eval_measures[:-1] += torch.tensor(measures, device=eval_measures.device)
        eval_measures[-1] += 1

    if args.distributed:
        dist.all_reduce(eval_measures, op=dist.ReduceOp.SUM)

    cnt = eval_measures[-1].item()
    if cnt > 0:
        eval_measures /= cnt

    if is_main_process(args) and cnt > 0:
        print('-------------Depth Estimation-------------')
        print('Computing errors for {} eval samples'.format(int(cnt)))
        print("{:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}".format(
            'silog', 'abs_rel', 'log10', 'rms', 'sq_rel', 'log_rms', 'mae', 'd1', 'd2', 'd3'))
        for i in range(9):
            print('{:7.3f}, '.format(eval_measures[i].item()), end='')
        print('{:7.3f}'.format(eval_measures[9].item()))

    model.train()
    return eval_measures

def main_worker(args):
    # ---------- Setup distributed/device ----------
    device = init_distributed_mode(args)
    set_seed(args.seed)
    cudnn.benchmark = True

    # ---------- Datasets & DataLoaders ----------
    # 根据模型类型选择合适的dataloader
    DataLoaderClass = get_dataloader_class(args.model_name)
    td_train = DataLoaderClass(args, 'train')
    td_val   = DataLoaderClass(args, 'test')

    train_loader = td_train.data
    val_loader_rank0 = td_val.data if is_main_process(args) else None

    # ---------- Model ----------
    model, model_config = create_model(args)
    num_params = sum([np.prod(p.size()) for p in model.parameters()])
    print("Total number of parameters: {}".format(num_params))
    
    # 初始化解码器权重
    if hasattr(model, 'decoder'):
        model.decoder.apply(weights_init_xavier)
    
    model.to(device)

    if args.distributed:
        model = DDP(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False   
        )
    elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    base_model = model.module if hasattr(model, 'module') else model

    # ---------- Optimizer ----------
    optimizer = torch.optim.AdamW(
        [
            {'params': base_model.encoder.parameters(), 'weight_decay': args.weight_decay},
            {'params': base_model.encoder_radar.parameters(), 'weight_decay': args.weight_decay},
            {'params': base_model.decoder.parameters(), 'weight_decay': 0.0},
        ],
        lr=args.learning_rate,
        eps=args.adam_eps
    )

    # ---------- Checkpoint load ----------
    global_step = 0
    best_eval_measures_lower_better = torch.zeros(7).cpu() + 1e3
    best_eval_measures_higher_better = torch.zeros(3).cpu()
    best_eval_steps = np.zeros(10, dtype=np.int32)

    model_just_loaded = False
    if args.checkpoint_path:
        if os.path.isfile(args.checkpoint_path):
            if is_main_process(args):
                print(f"Loading checkpoint '{args.checkpoint_path}'")
            map_location = {'cuda:%d' % 0: 'cuda:%d' % args.local_rank} if args.distributed else None
            checkpoint = torch.load(args.checkpoint_path, map_location=map_location)

            state_dict = checkpoint['model']
            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError:
                from collections import OrderedDict
                new_state = OrderedDict()
                for k, v in state_dict.items():
                    new_k = k.replace('module.', '') if k.startswith('module.') else k
                    new_state[new_k] = v
                base_model.load_state_dict(new_state, strict=True)

            if 'global_step' in checkpoint:
                global_step = checkpoint['global_step']
            try:
                best_eval_measures_higher_better = checkpoint['best_eval_measures_higher_better'].cpu()
                best_eval_measures_lower_better = checkpoint['best_eval_measures_lower_better'].cpu()
                best_eval_steps = checkpoint['best_eval_steps']
            except KeyError:
                if is_main_process(args):
                    print("Could not load values for online evaluation")

            if is_main_process(args):
                print(f"Loaded checkpoint '{args.checkpoint_path}' (global_step {global_step})")
        else:
            if is_main_process(args):
                print(f"No checkpoint found at '{args.checkpoint_path}'")
        model_just_loaded = True

    if args.retrain:
        global_step = 0

    # ---------- Logging ----------
    if is_main_process(args):
        writer = SummaryWriter(os.path.join(args.log_directory, args.model_name, 'summaries'), flush_secs=30)
        eval_summary_writer = None
        if args.do_online_eval:
            eval_summary_path = os.path.join(args.eval_summary_directory or os.path.join(args.log_directory, 'eval'),
                                             args.model_name)
            eval_summary_writer = SummaryWriter(eval_summary_path, flush_secs=30)
    else:
        writer = None
        eval_summary_writer = None

    # ---------- Losses ----------
    if args.reg_loss == 'silog':
        loss_depth = silog_loss(variance_focus=args.variance_focus)
    elif args.reg_loss == 'l2':
        loss_depth = l2_loss()
    else:
        loss_depth = l1_loss()
    loss_smoothness = smoothness_loss_func()

    # ---------- LR schedule params ----------
    end_learning_rate = args.end_learning_rate if args.end_learning_rate != -1 else 0.1 * args.learning_rate

    # ---------- Make run folder on rank-0 ----------
    if is_main_process(args):
        os.makedirs(os.path.join(args.log_directory, args.model_name), exist_ok=True)

    # ---------- Train Loop ----------
    steps_per_epoch = len(train_loader)
    num_total_steps = max(1, args.num_epochs * steps_per_epoch)
    start_epoch = global_step // max(steps_per_epoch, 1)

    for epoch in range(start_epoch, args.num_epochs + 1):
        if args.distributed:
            td_train.set_epoch(epoch)

        loop = tqdm(train_loader, unit='batch', disable=not is_main_process(args))
        loop.set_description(f"Epoch {epoch}")

        for sample_batched in loop:
            optimizer.zero_grad(set_to_none=True)

            # ---- Move to device
            sample_batched['image'] = sample_batched['image'].to(device, non_blocking=True)
            sample_batched['depth'] = sample_batched['depth'].to(device, non_blocking=True)
            sample_batched['radar'] = sample_batched['radar'].to(device, non_blocking=True)
            
            # 只有PLANet模型才需要uv坐标数据
            planet_models = ['PLANet']
            if args.model_name in planet_models:
                if 'radar_points' in sample_batched:
                    sample_batched['radar_points'] = sample_batched['radar_points'].to(device, non_blocking=True)
                if 'uv_coords' in sample_batched:
                    sample_batched['uv_coords'] = sample_batched['uv_coords'].to(device, non_blocking=True)
                if 'valid_mask' in sample_batched:
                    sample_batched['valid_mask'] = sample_batched['valid_mask'].to(device, non_blocking=True)

            # ---- Forward
            forward_args = get_model_forward_args(model_config, sample_batched)
            depth_est = model(*forward_args)

            # ---- Depth loss
            mask = sample_batched['depth'] > 0.01
            loss_d = loss_depth(depth_est, sample_batched['depth'], mask.bool())

            # ---- Smoothness (optional)
            if args.w_smoothness > 0.00:
                loss_s = loss_smoothness(depth_est, sample_batched['image']) * args.w_smoothness
            else:
                loss_s = torch.tensor(0.0, device=device)

            loss = loss_d + loss_s
            loss.backward()

            optimizer.step()

            # ---- LR decay (per step, consistent across ranks)
            current_lr = (args.learning_rate - end_learning_rate) * (1 - global_step / num_total_steps) ** 0.9 + end_learning_rate
            for pg in optimizer.param_groups:
                pg['lr'] = current_lr

            # ---- Save checkpoints (rank-0 only)
            if is_main_process(args) and (not args.do_online_eval) and global_step and (global_step % args.save_freq == 0):
                checkpoint = {
                    'global_step': global_step,
                    'model': (model.module.state_dict() if hasattr(model, 'module') else model.state_dict()),
                    'optimizer': optimizer.state_dict(),
                }
                torch.save(checkpoint, os.path.join(args.log_directory, args.model_name, f'model-{global_step}'))

            # ---- Online eval (rank-0 only)
            if args.do_online_eval and global_step and (global_step % args.eval_freq == 0) and (not model_just_loaded):
                if args.distributed:
                    dist.barrier()
                if is_main_process(args):
                    eval_measures = online_eval(model, val_loader_rank0, args.local_rank if args.distributed else (torch.cuda.current_device() if torch.cuda.is_available() else None), args, model_config, post_process=True)
                    if eval_measures is not None and eval_summary_writer is not None:
                        for i in range(10):
                            eval_summary_writer.add_scalar(eval_metrics[i], eval_measures[i].cpu(), int(global_step))
                            measure = eval_measures[i].item()
                            is_best = False
                            if i < 7:
                                if measure < best_eval_measures_lower_better[i]:
                                    old_best = best_eval_measures_lower_better[i].item()
                                    best_eval_measures_lower_better[i] = measure
                                    is_best = True
                            else:
                                idx = i - 7
                                if measure > best_eval_measures_higher_better[idx]:
                                    old_best = best_eval_measures_higher_better[idx].item()
                                    best_eval_measures_higher_better[idx] = measure
                                    is_best = True
                            if is_best:
                                old_best_step = best_eval_steps[i]
                                old_best_name = f"/model-{old_best_step}-best_{eval_metrics[i]}_{old_best:.5f}"
                                old_path = os.path.join(args.log_directory, args.model_name + old_best_name)
                                if os.path.exists(old_path):
                                    os.remove(old_path)
                                best_eval_steps[i] = global_step
                                model_save_name = f"/model-{global_step}-best_{eval_metrics[i]}_{measure:.5f}"
                                print(f'New best for {eval_metrics[i]}. Saving model: {model_save_name}')
                                checkpoint = {
                                    'global_step': global_step,
                                    'model': (model.module.state_dict() if hasattr(model, 'module') else model.state_dict()),
                                    'optimizer': optimizer.state_dict(),
                                    'best_eval_measures_higher_better': best_eval_measures_higher_better,
                                    'best_eval_measures_lower_better': best_eval_measures_lower_better,
                                    'best_eval_steps': best_eval_steps
                                }
                                torch.save(checkpoint, os.path.join(args.log_directory, args.model_name + model_save_name))
                        eval_summary_writer.flush()
                model.train()
                if args.distributed:
                    dist.barrier()

            model_just_loaded = False
            global_step += 1

            if is_main_process(args):
                loop.set_postfix(loss=float(loss.item()), depth=float(loss_d.item()))

    # ---------- Close writers ----------
    if is_main_process(args):
        if writer is not None:
            writer.close()
        if args.do_online_eval and eval_summary_writer is not None:
            eval_summary_writer.close()

    cleanup_distributed(args)

def main():
    # 改进的参数解析逻辑
    if len(sys.argv) == 2:
        if sys.argv[1].startswith('@'):
            # 情况1: 参数已经以@开头
            args = parser.parse_args([sys.argv[1]])
            config_file = sys.argv[1][1:]  # 去掉@前缀
        else:
            # 情况2: 参数没有@前缀，添加@前缀
            arg_filename_with_prefix = '@' + sys.argv[1]
            args = parser.parse_args([arg_filename_with_prefix])
            config_file = sys.argv[1]  # 原始文件名
    else:
        # 情况3: 直接命令行参数
        args = parser.parse_args()
        config_file = None

    if args.mode != 'train':
        print('multimodel_main.py is only for training. Use test.py instead.')
        return -1

    # runtime-based model name on rank-0
    runtime = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    args.model_name = runtime + '_' + args.model_name

    # pre-create run dir and copy config on rank-0 only
    os.makedirs(os.path.join(args.log_directory, args.model_name), exist_ok=True)
    
    # 改进的配置文件复制逻辑
    if config_file and os.path.exists(config_file):
        args_out_path = os.path.join(args.log_directory, args.model_name, os.path.basename(config_file))
        try:
            import shutil
            shutil.copy2(config_file, args_out_path)
            print(f"配置文件已复制到: {args_out_path}")
        except Exception as e:
            print(f"配置文件复制失败: {e}")
    elif config_file:
        print(f"警告: 配置文件不存在: {config_file}")

    torch.cuda.empty_cache()
    if args.do_online_eval:
        print("You have specified --do_online_eval.")
        print(f"This will evaluate the model every eval_freq {args.eval_freq} steps and save best models for individual eval metrics.")

    main_worker(args)

if __name__ == '__main__':
    main()
