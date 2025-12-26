import numpy as np
import os
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from viz import *

import config as c
from model import *
from utils import *


def localize(image, depth, st_pixel, labels, fg, mask, batch_ind):
    for i in range(fg.shape[0]):
        if labels[i] > 0:
            fg_i = t2np(fg[i, 0])
            depth_viz = t2np(depth[i, 0])
            depth_viz[fg_i == 0] = np.nan
            viz_maps(t2np(image[i]), depth_viz, t2np(mask[i, 0]), t2np(st_pixel[i]), fg_i,
                     str(batch_ind) + '_' + str(i), norm=True)


def evaluate(test_loader):
    teacher = Model()
    teacher = load_weights(teacher, 'teacher')

    test_loss = list()
    test_labels = list()
    img_nll = list()
    max_nlls = list()
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader, disable=c.hide_tqdm_bar)):
            depth, fg, labels, image, features, mask = data
            depth, fg, image, features, mask = to_device([depth, fg, image, features, mask])

            fg = dilation(fg, c.dilate_size) if c.dilate_mask else fg

            img_in = features if c.pre_extracted else image
            fg_down = downsampling(fg, (c.map_len, c.map_len), bin=False)
            z, jac = teacher(img_in, depth)
            loss = get_nf_loss(z, jac, fg_down, per_sample=True)
            nll = get_nf_loss(z, jac, fg_down, per_pixel=True)

            img_nll.append(t2np(loss))
            max_nlls.append(np.max(t2np(nll), axis=(-1, -2)))
            test_loss.append(loss.mean().item())
            test_labels.append(labels)

    img_nll = np.concatenate(img_nll)
    max_nlls = np.concatenate(max_nlls)

    test_labels = np.concatenate(test_labels)
    is_anomaly = np.array([0 if l == 0 else 1 for l in test_labels])


    mean_st_auc = roc_auc_score(is_anomaly, img_nll)
    max_st_auc = roc_auc_score(is_anomaly, max_nlls)

    print('AUROC %\tmean over maps: {:.2f} \t max over maps: {:.2f}'.format(mean_st_auc * 100, max_st_auc * 100))

    compare_histogram(img_nll, is_anomaly, log=True, name='mean')
    compare_histogram(max_nlls, is_anomaly, log=True, name='max')

    return mean_st_auc, max_st_auc


if __name__ == "__main__":
    all_classes = [d for d in os.listdir(c.dataset_dir) if os.path.isdir(join(c.dataset_dir, d))]
    max_scores = list()
    mean_scores = list()
    for i_c, cn in enumerate(all_classes):
        c.class_name = cn
        print('\nEvaluate class ' + c.class_name)
        train_set, test_set = load_datasets(get_mask=True)
        _, test_loader = make_dataloaders(train_set, test_set)
        mean_sc, max_sc = evaluate(test_loader)
        mean_scores.append(mean_sc)
        max_scores.append(max_sc)
    mean_scores = np.mean(mean_scores) * 100
    max_scores = np.mean(max_scores) * 100
    print('\nmean AUROC % over all classes\n\tmean over maps: {:.2f} \t max over maps: {:.2f}'.format(mean_scores, max_scores))
