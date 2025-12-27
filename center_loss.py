import torch
import torch.nn as nn
import torch.nn.functional as F

cos = nn.CosineSimilarity(dim=1,eps=1e-6)
class CenterLoss(nn.Module):

    def __init__(self, D = 2184):
        super(CenterLoss, self).__init__()
        self.D = D
        self.C = nn.Parameter(torch.randn(self.D).cuda())

    def forward(self, x, labels):
        batch_size = x.size(0)
        x = x.squeeze(2).squeeze(2)
        smility = cos(x, self.C.expand(batch_size, self.C.size(0)))
        eud_mat = torch.arccos(smility)
        real_count = labels.sum()
        dist_real = (eud_mat * labels.float()).sum()
        dist_fake = ((1 - labels.float()) * eud_mat).sum()

        loss = 0.0
        
        if real_count != 0:
            dist_real = dist_real / real_count
            loss = dist_real

        if real_count != batch_size:
            dist_fake = dist_fake / (batch_size - real_count)
            fake_loss = 3.15/2 -  dist_fake
            if fake_loss < 0:
                fake_loss = 0.0
            # fake_loss = 3.15 -  dist_fake
            loss = loss + fake_loss
        # print('loss', loss)
        return loss