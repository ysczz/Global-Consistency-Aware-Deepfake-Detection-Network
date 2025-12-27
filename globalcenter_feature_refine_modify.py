# change the seg map as 20 20  and input as 320 * 320
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
from net.xception import Xception
from torch.nn.parameter import Parameter
import torch.nn as nn
import config as config

cos = nn.CosineSimilarity(dim=1,eps=1e-6)

class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv_avg = nn.Linear(channel, channel // reduction, bias=False)
        self.conv_max = nn.Linear(channel, channel // reduction, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.conv_fuse = nn.Linear(channel // reduction, channel, bias=False)
        
    def forward(self, x):
        b, c, _, _ = x.size()
        residul = x
        avg_ = self.avg_pool(x).view(b, c)
        max_ =  self.max_pool(x).view(b, c)
        
        avg_ = self.conv_avg(avg_)
        max_ = self.conv_max(max_)
        fuse = self.relu(avg_) + self.relu(max_)
        y = self.conv_fuse(fuse).view(b, c, 1, 1)
        return residul * y.expand_as(residul)


class FeatureRefine(nn.Module):
    def __init__(self):
        super(FeatureRefine, self).__init__()
        self.single_in_channels = 728
        self.channelAtt_shallow = ChannelAttention(self.single_in_channels)
        self.channelAtt_deep= ChannelAttention(self.single_in_channels)
        self.channelAtt_medium= ChannelAttention(self.single_in_channels)

        self.shallow_conv = nn.Conv2d(self.single_in_channels, self.single_in_channels , 1, 1, 0, bias=False)
        self.medium_conv = nn.Conv2d(self.single_in_channels, self.single_in_channels , 1, 1, 0, bias=False)
        self.deep_conv = nn.Conv2d(self.single_in_channels, self.single_in_channels , 1, 1, 0, bias=False)
        
        convs_h2l = []
        bns_h2l = []
        
        convs_l2h = []
        bns_l2h = []
        for i in range(3):
            convs_h2l.append(nn.Conv2d(self.single_in_channels, self.single_in_channels, kernel_size=3, stride=1, padding=1, bias=False))
            convs_l2h.append(nn.Conv2d(self.single_in_channels, self.single_in_channels, kernel_size=3, stride=1, padding=1, bias=False))
            bns_h2l.append(nn.BatchNorm2d(self.single_in_channels))
            bns_l2h.append(nn.BatchNorm2d(self.single_in_channels))
            
        self.convs_h2l = nn.ModuleList(convs_h2l)
        self.bns_h2l = nn.ModuleList(bns_h2l)
        self.convs_l2h = nn.ModuleList(convs_l2h)
        self.bns_l2h = nn.ModuleList(bns_l2h)

        self.conv3 = nn.Conv2d(self.single_in_channels*3, self.single_in_channels*3, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.single_in_channels*3)
        self.conv3_fea = nn.Conv2d(self.single_in_channels*3, self.single_in_channels*3, kernel_size=1, bias=False)
        self.bn3_fea = nn.BatchNorm2d(self.single_in_channels*3)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, shallow, medium, deep):
        fea = torch.cat((shallow, medium), 1)
        fea = torch.cat((fea, deep), 1)
        
        _shallow = self.channelAtt_shallow(shallow)
        _medium = self.channelAtt_medium(medium)
        _deep = self.channelAtt_deep(deep)
        
        _shallow = self.shallow_conv(_shallow)
        _medium=  self.medium_conv(_medium)
        _deep = self.deep_conv(_deep)
        h = [_shallow, _medium, _deep]
        for i in range(3):
            if i==0:
                sp_l2h = h[i]
                sp_h2l = h[2-i]
            else:
                sp_l2h = sp_l2h + h[i]
                sp_h2l = sp_h2l + h[2-i]
            sp_l2h = self.convs_l2h[i](sp_l2h)
            sp_l2h = self.relu(self.bns_l2h[i](sp_l2h))
            sp_h2l = self.convs_h2l[2-i](sp_h2l)
            sp_h2l = self.relu(self.bns_h2l[2-i](sp_h2l))
            if i==0:
                out_l2h  = sp_l2h
                out_h2l  = sp_h2l
            else:
                out_l2h = torch.cat((out_l2h, sp_l2h), 1)
                out_h2l = torch.cat((sp_h2l, out_h2l), 1)

            out = out_l2h + out_h2l
            
        out = self.conv3(out)
        out = self.bn3(out)
        
        fea = self.conv3_fea(fea)
        fea = self.bn3_fea(fea)
        out = out + fea
        return out



# 1. 尝试将注意力转化成一个channel, 然后 x + x* att
# 2. 尝试将注意力直接接一个conv 然后 直接 x + 每个通道和全局中心的距离
# 3. 尝试使用频域组成全局中心
# 4. 尝试使用gap组成全局中心
# 5. 使用globalcenteratt 代替 nonlocal
class GlobalCenterAttention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GlobalCenterAttention, self).__init__()

        self.globalCenterFilter = Parameter(torch.rand(in_channels, 20, 20))
        self.convert = nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                         kernel_size=1, stride=1, padding=0)
        
        self.seg = nn.Conv2d(in_channels=out_channels, out_channels=1,
                         kernel_size=3, stride=1, padding=1)
        self.s = nn.Sigmoid()

    def forward(self, x):
        b,c,h,w = x.size()
        m = x.clone()
        g_x = x * self.globalCenterFilter
        g_x = torch.sum(g_x, dim=[2,3], keepdim=True)
        g_x_copy = g_x.clone()
        x_copy = x.clone()
        seg = cos(g_x, x)
        seg = seg.unsqueeze(1)
        seg = self.s(seg)
        return  seg



class Relation(nn.Module):
    def __init__(self, num_classes=2):
        super(Relation, self).__init__()
        self.backbone = Xception()
        state_dict = self.get_xcep_state_dict()
        self.backbone.load_state_dict(state_dict, False)
        #  self.relation = NonLocalBlock2D(1456,2048)
        self.feature_refine = FeatureRefine()
        self.globalCenterAtt = GlobalCenterAttention(2184,2184)
        self.conv1 =  nn.Conv2d(2184, 2184 , 1, 1, 0, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(2184+2048, 2)
        self.dp = nn.Dropout(p=0.2)

    def features(self, input):
        x = self.backbone.fea_0_3(input)
        shallow = x.clone()
        x = self.backbone.fea_4_7(x)
        medium = x.clone()
        # x = self.globalCenterAtt(x)
        x = self.backbone.fea_8_11(x)
        deep = x.clone()
        x = self.backbone.fea_12(x)
        x = self._norm_fea_rgb(x)

        relation_input = self.feature_refine(shallow, medium, deep)
 
        seg = self.globalCenterAtt(relation_input)

        relation_fea = relation_input * ( torch.ones((config.BATCH_SIZE,1,20,20)).cuda() -  seg)
        relation_fea = self._norm_fea_relation(relation_fea)
        # fc / 1*1
        x = torch.cat((x, relation_fea),1)
        return x, seg

    def forward(self, input):
        x,seg = self.features(input)
        # y = torch.cat((fea_.FAD, fea_LFS), dim=1)
        #  add fc layer
        f = self.dp(x)  #  --> BN+relu
        f = self.fc(f)
        return f,seg


    def get_xcep_state_dict(self, pretrained_path = '/home/10701001/code/sobel/net/xception-b5690688.pth'):
        # load Xception
        print('load xception', pretrained_path)
        state_dict = torch.load(pretrained_path)
        for name, weights in state_dict.items():
            if 'pointwise' in name:
                state_dict[name] = weights.unsqueeze(-1).unsqueeze(-1)
        state_dict = {k:v for k, v in state_dict.items() if 'fc' not in k}
        return state_dict

    def _norm_fea_rgb(self, fea):
        f = self.relu(fea)
        f = F.adaptive_avg_pool2d(f, (1,1))
        f = f.view(f.size(0), -1)
        return f
    
    def _norm_fea_relation(self, fea):
        f = self.relu(fea)
        f = F.adaptive_avg_pool2d(f, (1,1))
        f = f.view(f.size(0), -1)
        return f
        
def get_Relation():
  net = Relation()
  return net
  