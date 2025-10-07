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


def plot_t2m(data, result_path, npy_path, caption):
    print(data.shape)
    joint = recover_from_ric(torch.from_numpy(data).float(), opt.joints_num).numpy()
    print(joint.shape)
    joint = motion_temporal_filter(joint, sigma=1)
    print(joint.shape)
    plot_3d_motion(result_path, paramUtil.t2m_kinematic_chain, joint, title=caption, fps=20)
    if npy_path != "":
        np.save(npy_path, joint)


def build_models(opt):
    encoder = MotionTransformer(
        input_feats=opt.dim_pose,
        num_frames=opt.max_motion_length,
        num_layers=opt.num_layers,
        latent_dim=opt.latent_dim,
        no_clip=opt.no_clip,
        no_eff=opt.no_eff)
    return encoder


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt_path', type=str, help='Opt path')
    parser.add_argument('--text', type=str, default="", help='Text description for motion generation')
    parser.add_argument('--motion_length', type=int, default=60, help='Number of frames for motion generation')
    parser.add_argument('--result_path', type=str, default="test_sample.gif", help='Path to save generation result')
    parser.add_argument('--npy_path', type=str, default="", help='Path to save 3D keypoints sequence')
    parser.add_argument('--gpu_id', type=int, default=-1, help="which gpu to use")
    args = parser.parse_args()
    
    device = torch.device('cuda:%d' % args.gpu_id if args.gpu_id != -1 else 'cpu')
    opt = get_opt(args.opt_path, device)
    opt.do_denoise = True

    if opt.dataset_name == "t2m":
        assert args.motion_length <= 196
        opt.data_root = './data/HumanML3D'
        opt.motion_dir = pjoin(opt.data_root, 'new_joint_vecs')
        opt.text_dir = pjoin(opt.data_root, 'texts')
        opt.joints_num = 22
        opt.dim_pose = 263
        dim_word = 300
        dim_pos_ohot = len(POS_enumerator)
        num_classes = 200 // opt.unit_length
    elif opt.dataset_name == 'emot2m':
        assert args.motion_length <= 196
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

    test_prompt0 = ["a man is jumping"]

    test_prompt1 = ["person sit"]

    result_dict = {}
    with torch.no_grad():
        if args.motion_length != -1:
            caption = [args.text]
            m_lens = torch.LongTensor([args.motion_length]).to(device)
            pred_motions = trainer.generate(caption, m_lens, opt.dim_pose)
            x1 = trainer.generate(test_prompt0, m_lens, opt.dim_pose)
            x2 = trainer.generate(test_prompt1, m_lens, opt.dim_pose)
            x1_tensor = torch.stack(x1) if isinstance(x1, list) else x1
            x2_tensor = torch.stack(x2) if isinstance(x2, list) else x2
            xf_proj1, xf_out1 = trainer.encoder.encode_text(test_prompt0, device)
            xf_proj2, xf_out2 = trainer.encoder.encode_text(test_prompt1, device)
            print("text proj1 mean:", xf_proj1.mean().item(), "std:", xf_proj1.std().item())
            print("text out1 mean:", xf_out1.mean().item(), "std:", xf_out1.std().item())
            print("text proj2 mean:", xf_proj2.mean().item(), "std:", xf_proj2.std().item())
            print("text out2 mean:", xf_out2.mean().item(), "std:", xf_out2.std().item())

            print((x1_tensor - x2_tensor).abs().mean())
            motion = pred_motions[0].cpu().numpy()
            print("file shape:", motion.shape)
            motion = motion * std + mean
            title = args.text + " #%d" % motion.shape[0]
            plot_t2m(motion, args.result_path, args.npy_path, title)
