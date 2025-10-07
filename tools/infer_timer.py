import os
import torch
import numpy as np
import argparse
from os.path import join as pjoin

import utils.paramUtil as paramUtil
from torch.utils.data import DataLoader
from utils.plot_script import *
from utils.get_opt import get_opt
from datasets.evaluator_models import MotionLenEstimatorBiGRU
from datasets import Text2MotionDataset

from trainers import FMTrainer
from models import MotionTransformer
from utils.word_vectorizer import WordVectorizer, POS_enumerator
from utils.utils import *
from utils.motion_process import recover_from_ric

from utils.word_vectorizer import WordVectorizer

import argparse, os, subprocess, sys
from pathlib import Path

def build_models(opt):
    encoder = MotionTransformer(
        input_feats=opt.dim_pose,
        num_frames=opt.max_motion_length,
        num_layers=opt.num_layers,
        latent_dim=opt.latent_dim,
        no_clip=opt.no_clip,
        no_eff=opt.no_eff)
    return encoder

def parse_line(line: str):

    parts = [p.strip() for p in line.strip().split("#")]

    if not line.strip():
        return None

    if line.lstrip().startswith("#"):
        return None
    if len(parts) < 2:
        raise ValueError(f"line format uncorrect, need 2 parts separated by '#': {line!r}")
    text = parts[0].strip()
    motion_len = parts[1].split()[0].strip() 
    if not text:
        raise ValueError(f"no text: {line!r}")
    if not motion_len.isdigit():
        raise ValueError(f"motion_len need to be int: {line!r}")
    return text, motion_len

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt_path', type=str, help='Opt path')
    parser.add_argument('--text', type=str, default="", help='Text description for motion generation')
    parser.add_argument('--gpu_id', type=int, default=-1, help="which gpu to use")
    args = parser.parse_args()
    
    device = torch.device('cuda:%d' % args.gpu_id if args.gpu_id != -1 else 'cpu')
    opt = get_opt(args.opt_path, device)
    opt.do_denoise = True

    if opt.dataset_name == "t2m":
        opt.data_root = './data/HumanML3D'
        opt.motion_dir = pjoin(opt.data_root, 'new_joint_vecs')
        opt.text_dir = pjoin(opt.data_root, 'texts')
        opt.joints_num = 22
        opt.dim_pose = 263
        dim_word = 300
        dim_pos_ohot = len(POS_enumerator)
        num_classes = 200 // opt.unit_length
    elif opt.dataset_name == 'emot2m':
        opt.data_root = './data/EmoT2M'
        opt.motion_dir = pjoin(opt.data_root, 'new_joint_vecs')
        opt.text_dir = pjoin(opt.data_root, 'texts')
        opt.joints_num = 22
        opt.dim_pose = 263
        dim_word = 300
        dim_pos_ohot = len(POS_enumerator)
        num_classes = 200 // opt.unit_length

    mean = np.load(pjoin(opt.meta_dir, 'mean.npy'))
    std = np.load(pjoin(opt.meta_dir, 'std.npy'))

    encoder = build_models(opt).to(device)
    trainer = FMTrainer(opt, encoder) 
    trainer.load(pjoin(opt.model_dir, opt.which_epoch + '.tar'))

    trainer.eval_mode()
    trainer.to(opt.device)
    trainer.encoder.clip = trainer.encoder.clip.to(opt.device)

    input_text = Path(args.text)
    if not input_text.exists():
        print("[ERR] no text input")
        exit(1)

    lines = input_text.read_text(encoding="utf-8").splitlines()
    total = 0
    caption = []
    motion_lens = []
    for ln, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            parsed = parse_line(line)
        except Exception as e:
            print(f"[Line {ln}] skip: {e}")
            continue
        if parsed is None:
            continue
        text, motion_len = parsed
        caption.append(text)
        motion_lens.append(int(motion_len))
        total += 1

    print(f"Loaded {total} text descriptions from {input_text!r}")

    result_dict = {}
    with torch.no_grad():
            m_lens = torch.LongTensor(motion_lens).to(device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            pred_motions = trainer.generate(caption, m_lens, opt.dim_pose)
            print(f"Generated {len(pred_motions)} motions")
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time
            print(f"[Timing] trainer.generate 耗时: {elapsed*1000:.2f} ms ({elapsed:.4f} s)")
            print(f"[Timing] 平均每个文本描述耗时: {elapsed*1000/len(pred_motions):.2f} ms ({elapsed/len(pred_motions):.4f} s)")