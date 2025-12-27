# train.py
#!/usr/bin/env	python3

import argparse
import os
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import config as config
from dataset import Dataset_seg_baseline
from sklearn import metrics
from sklearn.metrics import auc
from torch.nn import functional as F
from net.net_util import get_net
from singlecenterloss import SingleCenterLoss
import matplotlib.pyplot as plt
from facol_loss import FocalLoss


@torch.no_grad()
def eval_generate_training(floder, result_file):
    input_path = os.path.join(config.CHECKPOINT_PATH, floder)
    img_floder_list = os.listdir(input_path)
    img_floder_list.sort()
    for path in img_floder_list:
        weight_path = os.path.join(input_path, path)
        state_dict = torch.load(weight_path)
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        print('############ '+ path +' generation test   ###########', file=result_file, flush=True)
        print('', file=result_file, flush=True)
        print('', file=result_file, flush=True)
        dataset_list = ['celeb_v1', 'celeb_v2', 'dfdc']
        dataset_type = ['test', 'test', 'test']
       
        for i in range(len(dataset_list)):
            print(dataset_list[i], dataset_type[i], file=result_file, flush=True)
            test_dataset = Dataset_seg_baseline(dataset_type[i], dataset_list[i], ifswap=False)
            valid_loader = torch.utils.data.DataLoader(
                test_dataset,
                num_workers=8,
                batch_size=config.BATCH_SIZE,
                shuffle=True,
                drop_last=True,
                pin_memory=True
            )
            start = time.time()
            test_loss = 0.0 # cost function error
            correct = 0.0
            label_set = []
            score_set = []
            for (images, labels) in valid_loader:
                if torch.cuda.is_available():
                    images = images.cuda()
                    labels = labels.cuda()
                x, seg = model(images)
                loss = LOSS_FOCAL(x, labels)
                preds = torch.max(x, dim=1)[1]
                scores = F.softmax(x,dim=1)[:,1]
                test_loss += loss.item()
                correct += preds.eq(labels).sum()
                label_set = np.concatenate([label_set,  labels.cpu().numpy()], axis=0)
                score_set = np.concatenate([score_set,  scores.cpu().numpy()], axis=0)
            finish = time.time()
            FPR, TPR, THRESH = metrics.roc_curve(label_set, score_set, pos_label=1, drop_intermediate=False)
            roc_auc = metrics.auc(FPR, TPR)
            print('Average loss: {:.4f}, Accuracy: {:.4f}, AUC: {:.4f}, Time consumed:{:.2f}s'.format(
                test_loss / len(label_set),
                correct.float() / len(label_set),
                roc_auc,
                finish - start
            ), file=result_file, flush=True)
            print('', file=result_file, flush=True)


if __name__ == '__main__':
    print('##cuda:',torch.cuda.is_available())
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_name', type=str, default='globalcenter_feature_refine_modify_c23_argu_generation', help='what are u doning')
    parser.add_argument('--net', type=str, default='globalcenter_feature_refine_modify', help='network name')
    parser.add_argument('--weight_floder', type=str, default='globalcenter_feature_refine_modify_c23_argu', help='frozen or not')
    args = parser.parse_args()

    # todo result_path
    result_path = os.path.join(config.logDir, args.project_name)
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    result_file = open(os.path.join(result_path, 'result.txt'), 'a+')
    
    model = get_net(args.net).cuda()
    print(model, file=result_file, flush=True)


    LOSS_CSE = nn.CrossEntropyLoss().cuda()
    LOSS_L1 = nn.L1Loss().cuda()
    LOSS_SCL = SingleCenterLoss(D = 4096)
    LOSS_FOCAL = FocalLoss(gamma=2.0, alpha=0.75, size_average=False).cuda()
    # checkpoint_path = os.path.join(settings.CHECKPOINT_PATH, args.net, settings.TIME_NOW)
    checkpoint_path = os.path.join(config.CHECKPOINT_PATH, args.project_name)
    # create checkpoint folder to save models
    eval_generate_training(args.weight_floder, result_file)
