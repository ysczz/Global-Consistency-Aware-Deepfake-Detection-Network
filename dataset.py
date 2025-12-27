import torch.utils.data as Data
from PIL import Image
import cv2
from imageio import imread
import numpy as np
import os
import config
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
from albumentations import Compose, RandomBrightnessContrast, \
    HorizontalFlip, FancyPCA, HueSaturationValue, OneOf, ToGray, \
    ShiftScaleRotate, ImageCompression, PadIfNeeded, GaussNoise, GaussianBlur
from ag import IsotropicResize
from scipy.ndimage import binary_erosion, binary_dilation
from facenet_pytorch.models.mtcnn import MTCNN
import math
import random

class Dataset:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])
            
        self.transform_mask = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['map_size']),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])


    def load_image(self, path):
        return self.transform(imread(path))

    def load_mask(self, path):
        image = cv2.imread(path)
        ## doc : 2-0
        image = cv2.resize(image, (300,300))
        # image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_blur = cv2.GaussianBlur(image,(3,3),2)
        image_blur = np.array(image_blur,dtype= int)
        image_final = image_blur - image
        # image_final = np.where(image_final>-0.01, 255, image_final)
        image_final = image_final.astype(np.uint8)
        image_final = np.where(image_final<0, 255, image_final)
        image_final = cv2.cvtColor(image_final, cv2.COLOR_BGR2GRAY)
        image_final = np.where(image_final > 120, 255, 0)
        image_final = image_final.astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        eroded=cv2.erode(image_final,kernel);
        #膨胀图像  
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
        dilated = cv2.dilate(eroded,kernel)
        return self.transform_mask(dilated)

    def __getitem__(self, index):
        img_item = self.imgs[index]
        img = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
        if self.datatype == 'train':
            msk = self.load_mask(config.DATA_SOURCE_PATH + img_item[1])
            # return {'img': img, 'msk': msk, 'lab': label, 'im_name': im_name}
            return img, msk, label
        else:
            return img, label

    def __len__(self):
        return len(self.imgs)


class Dataset_seg_baseline:
    def __init__(self, datatype, datapath, ifswap=True, ifargu=False):
        self.ifswap = ifswap
        self.ifargu = ifargu
        self.datatype = datatype
        self.datapath = datapath
        self.type_index = {'original':0, 'Deepfakes': 1, 'FaceSwap': 2,'Face2Face':3, 'NeuralTextures':4}
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

        self.transform_val = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.Center['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.Center['norms'])
        ])
        size = 299
        
        self.transform =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.Center['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.Center['norms'])
        ])
        
        self.shuffle_transform =  transforms.Compose([
            transforms.Resize(config.Center['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.Center['norms'])
        ])
        self.shuffle_mask = transforms.Compose([
            transforms.Resize(config.Center['map_size']),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])
        self.transform_mask = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.Center['map_size']),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])
        
    def argu(self, image, mask):
        size = 299
        if self.ifargu:
            return Compose([ImageCompression(quality_lower=60, quality_upper=100, p=0.5),
                GaussNoise(p=0.1),
                GaussianBlur(blur_limit=3, p=0.05),
                HorizontalFlip(),
                OneOf([
                    IsotropicResize(max_side=size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC),
                    IsotropicResize(max_side=size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_LINEAR),
                    IsotropicResize(max_side=size, interpolation_down=cv2.INTER_LINEAR, interpolation_up=cv2.INTER_LINEAR),
                ], p=1),
                PadIfNeeded(min_height=size, min_width=size, border_mode=cv2.BORDER_CONSTANT),
                OneOf([RandomBrightnessContrast(), FancyPCA(), HueSaturationValue()], p=0.7),
                ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=10, border_mode=cv2.BORDER_CONSTANT, p=0.5),
                ToGray(p=0.2),])(image=image, mask=mask)
        else:
            return Compose([ImageCompression(quality_lower=60, quality_upper=100, p=0.5),
                GaussNoise(p=0.1),
                GaussianBlur(blur_limit=3, p=0.05),
                HorizontalFlip(),
                ToGray(p=0.2),])(image=image, mask=mask)


    def load_image(self, path):
        try:
            img = cv2.imread(path)
        except Error:
            print('no img', path)
        return img

    def load_gt_mask(self, path):
        mask = cv2.imread(path)
        return mask

    def __getitem__(self, index):
        img_item = self.imgs[index]
        # print('img', config.DATA_SOURCE_PATH + img_item[1])
        img = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]

        if 'train' in self.datatype :
            gt_path = img_item[1].replace('ffpp', 'ffpp_ffd_mask').replace('c23', 'raw').replace('c40', 'raw')
            gt_msk = self.load_gt_mask(config.DATA_SOURCE_PATH + gt_path)
            img = cv2.resize(img, (300,300))
            gt_msk = cv2.resize(gt_msk, (300,300))
            if random.random() > 0.5:
                image = self.argu(img, gt_msk)
                img = image['image']
                gt_msk = image['mask']
            if self.ifswap and random.random() > 0.5:
                swap_range = 10*10 
                swap_law1 = [(i-(swap_range//2))/swap_range for i in range(swap_range)]
                img_swap, mask_swap = self.swap(Image.fromarray(img),Image.fromarray(gt_msk),(10,10))
                return self.shuffle_transform(img_swap), self.shuffle_mask(mask_swap), label
            else:
                return self.transform(img),self.transform_mask(gt_msk), label
           
        if self.datatype == 'eval' and (self.datapath == 'ffpp_c0' or self.datapath == 'ffpp_c23' or self.datapath == 'ffpp_c40'):
            a = img_item[1].replace('ffpp/', '').replace('manipulated/','').split('/')[0]
            return self.transform(img), label, self.type_index[a]

       
        return self.transform(img), label

    def swap(self, img, mask, crop):
        def crop_image(image, cropnum):
            width, high = image.size
            crop_x = [int((width / cropnum[0]) * i) for i in range(cropnum[0] + 1)]
            crop_y = [int((high / cropnum[1]) * i) for i in range(cropnum[1] + 1)]
            im_list = []
            for j in range(len(crop_y) - 1):
                for i in range(len(crop_x) - 1):
                    im_list.append(image.crop((crop_x[i], crop_y[j], min(crop_x[i + 1], width), min(crop_y[j + 1], high))))
            return im_list

        widthcut, highcut = img.size
        img = img.crop((10, 10, widthcut-10, highcut-10))
        mask = mask.crop((10, 10, widthcut-10, highcut-10))
        images = crop_image(img, crop)
        masks = crop_image(mask, crop)
        img_set = []
        for i in range(len(images)):
            img_set.append({'img': images[i],'mask':masks[i]})
        pro = 5
        if pro >= 5:          
            tmpx = []
            tmpy = []
            count_x = 0
            count_y = 0
            k = 1
            RAN = 2
            for i in range(crop[1] * crop[0]):
                tmpx.append(img_set[i])
                count_x += 1
                if len(tmpx) >= k:
                    tmp = tmpx[count_x - RAN:count_x]
                    random.shuffle(tmp)
                    tmpx[count_x - RAN:count_x] = tmp
                if count_x == crop[0]:
                    tmpy.append(tmpx)
                    count_x = 0
                    count_y += 1
                    tmpx = []
                if len(tmpy) >= k:
                    tmp2 = tmpy[count_y - RAN:count_y]
                    random.shuffle(tmp2)
                    tmpy[count_y - RAN:count_y] = tmp2
            random_im = []
            for line in tmpy:
                random_im.extend(line)
            
            # random.shuffle(images)
            width, high = img.size
            iw = int(width / crop[0])
            ih = int(high / crop[1])
            toImage = Image.new('RGB', (iw * crop[0], ih * crop[1]))
            toMask = Image.new('RGB', (iw * crop[0], ih * crop[1]))
            x = 0
            y = 0
            for i in random_im:
                i_c = i['img'].resize((iw, ih), Image.ANTIALIAS)
                m_c = i['mask'].resize((iw, ih), Image.ANTIALIAS)
                toImage.paste(i_c, (x * iw, y * ih))
                toMask.paste(m_c, (x * iw, y * ih))
                x += 1
                if x == crop[0]:
                    x = 0
                    y += 1
        else:
            toImage = img
        toImage = toImage.resize((widthcut, highcut))
        toMask = toMask.resize((widthcut, highcut))
        return toImage,toMask
        
    def __len__(self):
        return len(self.imgs)


def get_landmarks(nt_img):
    detector = MTCNN(margin=0, thresholds=[0.65, 0.75, 0.75], device="cpu")
    batch_boxes, conf, landmarks = detector.detect(nt_img, landmarks=True)
    if landmarks is not None:
        landmarks = np.around(landmarks[0]).astype(np.int16)
        return landmarks
    return None
    

def remove_eyes(image, img_mask, landmarks):
    image = image.copy()
    (x1, y1), (x2, y2) = landmarks[:2]
    mask = np.zeros_like(image[..., 0])
    line = cv2.line(mask, (x1, y1), (x2, y2), color=(1), thickness=2)
    w = dist((x1, y1), (x2, y2))
    dilation = int(w // 4)
    line = binary_dilation(line, iterations=dilation)
    img_mask[line, :] = 0
    image[line, :] = 0
    return image, img_mask

def dist(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def remove_nose(image, img_mask,landmarks):
    image = image.copy()
    (x1, y1), (x2, y2) = landmarks[:2]
    x3, y3 = landmarks[2]
    mask = np.zeros_like(image[..., 0])
    x4 = int((x1 + x2) / 2)
    y4 = int((y1 + y2) / 2)
    line = cv2.line(mask, (x3, y3), (x4, y4), color=(1), thickness=2)
    w = dist((x1, y1), (x2, y2))
    dilation = int(w // 4)
    line = binary_dilation(line, iterations=dilation)
    img_mask[line, :] = 0
    image[line, :] = 0
    return image, img_mask


def remove_mouth(image, img_mask,landmarks):
    image = image.copy()
    (x1, y1), (x2, y2) = landmarks[-2:]
    mask = np.zeros_like(image[..., 0])
    line = cv2.line(mask, (x1, y1), (x2, y2), color=(1), thickness=2)
    w = dist((x1, y1), (x2, y2))
    dilation = int(w // 3)
    line = binary_dilation(line, iterations=dilation)
    img_mask[line, :] = 0
    image[line, :] = 0
    return image, img_mask

def remove_landmark(image, mask, landmarks):
    if random.random() > 0.5:
        image, mask = remove_eyes(image, mask, landmarks)
    elif random.random() > 0.5:
        image, mask = remove_mouth(image, mask, landmarks)
    elif random.random() > 0.5:
        image, mask = remove_nose(image, mask, landmarks)
    return image, mask

class Dataset_baseline:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        self.datapath = datapath
        self.type_index = {'original':0, 'Deepfakes': 1, 'FaceSwap': 2,'Face2Face':3, 'NeuralTextures':4}
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

        self.transform_val = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])
        size = 299
        
        self.transform =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])
        
    def argu(self, image):
        size = 299
        return Compose([ImageCompression(quality_lower=60, quality_upper=100, p=0.5),
            GaussNoise(p=0.1),
            GaussianBlur(blur_limit=3, p=0.05),
            HorizontalFlip(),
            OneOf([
                IsotropicResize(max_side=size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC),
                IsotropicResize(max_side=size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_LINEAR),
                IsotropicResize(max_side=size, interpolation_down=cv2.INTER_LINEAR, interpolation_up=cv2.INTER_LINEAR),
            ], p=1),
            PadIfNeeded(min_height=size, min_width=size, border_mode=cv2.BORDER_CONSTANT),
            OneOf([RandomBrightnessContrast(), FancyPCA(), HueSaturationValue()], p=0.7),
            ToGray(p=0.2),
            ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=10, border_mode=cv2.BORDER_CONSTANT, p=0.5),])(image=image)

    def load_image(self, path):
        img = cv2.imread(path)
        if self.datatype == 'train' and random.random() > 0.5:
            img = cv2.resize(img, (299,299))
            img = self.argu(img)
            # print(img)
            img = self.transform(img['image'])
            return img
        return self.transform(img)

    def __getitem__(self, index):
        img_item = self.imgs[index]
        # print('img', config.DATA_SOURCE_PATH + img_item[1])
        img = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
        if self.datatype == 'eval' and (self.datapath == 'ffpp_c0' or self.datapath == 'ffpp_c23' or self.datapath == 'ffpp_c40'):
            a = img_item[1].replace('ffpp/', '').replace('manipulated/','').split('/')[0]
            # print(a)
            # print(self.type_index[a])
            return img, label, self.type_index[a]
        return img, label

    def __len__(self):
        return len(self.imgs)


class Dataset_baseline_freq:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        self.datapath = datapath
        self.type_index = {'original':0, 'Deepfakes': 1, 'FaceSwap': 2,'Face2Face':3, 'NeuralTextures':4}
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs
        size = 299
        
        self.transform =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            # transforms.Normalize(*config.XCEPTION['norms'])
        ])
        

    def load_image(self, path):
        img = cv2.imread(path)
        return self.transform(img)

    def __getitem__(self, index):
        img_item = self.imgs[index]
        # print('img', config.DATA_SOURCE_PATH + img_item[1])
        img = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
        if self.datatype == 'eval' and (self.datapath == 'ffpp_c0' or self.datapath == 'ffpp_c23' or self.datapath == 'ffpp_c40'):
            a = img_item[1].replace('ffpp/', '').replace('manipulated/','').split('/')[0]
            return img, label, self.type_index[a]
        return img, label

    def __len__(self):
        return len(self.imgs)

class Dataset_baseline_freq_fuse:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        self.datapath = datapath
        self.type_index = {'original':0, 'Deepfakes': 1, 'FaceSwap': 2,'Face2Face':3, 'NeuralTextures':4}
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

        self.transform_val = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])
        size = 299
        
        self.transform =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            # transforms.Normalize(*config.XCEPTION['norms'])
        ])
        
    def argu(self, image):
        size = 299
        return Compose([ImageCompression(quality_lower=60, quality_upper=100, p=0.5),
            GaussNoise(p=0.1),
            GaussianBlur(blur_limit=3, p=0.05),
            HorizontalFlip(),
            OneOf([
                IsotropicResize(max_side=size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC),
                IsotropicResize(max_side=size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_LINEAR),
                IsotropicResize(max_side=size, interpolation_down=cv2.INTER_LINEAR, interpolation_up=cv2.INTER_LINEAR),
            ], p=1),
            PadIfNeeded(min_height=size, min_width=size, border_mode=cv2.BORDER_CONSTANT),
            OneOf([RandomBrightnessContrast(), FancyPCA(), HueSaturationValue()], p=0.7),
            ToGray(p=0.2),
            ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=10, border_mode=cv2.BORDER_CONSTANT, p=0.5),])(image=image)

    def load_image(self, path):
        img = cv2.imread(path)
        # if self.datatype == 'train':
        #     img = cv2.resize(img, (299,299))
        #     img = self.argu(img)
        #     # print(img)
        #     img = self.transform(img['image'])
        #     return img
        import copy
        img2 = copy.deepcopy(img)
        return self.transform_val(img), self.transform(img2)

    def __getitem__(self, index):
        img_item = self.imgs[index]
        # print('img', config.DATA_SOURCE_PATH + img_item[1])
        img, img2 = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
        if self.datatype == 'eval' and (self.datapath == 'ffpp_c0' or self.datapath == 'ffpp_c23' or self.datapath == 'ffpp_c40'):
            a = img_item[1].replace('ffpp/', '').replace('manipulated/','').split('/')[0]
            # print(a)
            # print(self.type_index[a])
            return img, img2, label, self.type_index[a]
        return img, img2, label

    def __len__(self):
        return len(self.imgs)


class Dataset_seg_freq:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        self.datapath = datapath
        self.type_index = {'original':0, 'Deepfakes': 1, 'FaceSwap': 2,'Face2Face':3, 'NeuralTextures':4}
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

    
        size = 299
        
        self.transform =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])

        self.transform_freq =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor()
        ])
        
       
        self.transform_mask = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['map_size']),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])
        # mix radius=20

        self.mask = self.create_circular_mask(299,299,radius=5)
        self.mask = np.invert(self.mask)
    
    def create_circular_mask(self, h, w, center=None, radius=None):
        if center is None: # use the middle of the image
            center = [int(w/2), int(h/2)]
        if radius is None: # use the smallest distance between the center and image walls
            radius = min(center[0], center[1], w-center[0], h-center[1])
        Y, X = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((X - center[0])**2 + (Y-center[1])**2)
        mask = dist_from_center <= radius
        return mask
    
    def load_image(self, path):
        img = cv2.imread(path)

        img = cv2.resize(img, (299,299))
        img_freq = img
        img_freq = self.get_freq(img_freq)
        return self.transform(img), self.transform_freq(img_freq)

    def load_gt_mask(self, path):
        mask = cv2.imread(path)
        return self.transform_mask(mask)

    def __getitem__(self, index):
        img_item = self.imgs[index]
        # print('img', config.DATA_SOURCE_PATH + img_item[1])
        img,freq = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
       
        if self.datatype == 'train':
            gt_path = img_item[1].replace('ffpp', 'ffpp_ffd_mask').replace('c23', 'raw').replace('c40', 'raw')
            gt_msk = self.load_gt_mask(config.DATA_SOURCE_PATH + gt_path)
            # eturn self.transform(img),self.transform_mask(gt_msk), label
            return img, freq, gt_msk, label
           
        if self.datatype == 'eval' and (self.datapath == 'ffpp_c0' or self.datapath == 'ffpp_c23' or self.datapath == 'ffpp_c40'):
            a = img_item[1].replace('ffpp/', '').replace('manipulated/','').split('/')[0]
            return  img,freq,  label, self.type_index[a]

        return img, freq,  label

    def get_freq(self, img_color):
        img_color = cv2.resize(img_color, (299,299))
        img_r = img_color[:,:,0]
        img_b = img_color[:,:,1]
        img_g = img_color[:,:,2]

        # Calculate FFT and appply mask for each channel
        f_r = np.fft.fft2(img_r)
        fshift_r = np.fft.fftshift(f_r)       
        fshift_r = fshift_r*self.mask       
        f_ishift_r = np.fft.ifftshift(fshift_r)
        img_back_r = np.fft.ifft2(f_ishift_r)
        img_back_r = np.abs(img_back_r)

        f_b = np.fft.fft2(img_b)
        fshift_b = np.fft.fftshift(f_b)
        fshift_b = fshift_b*self.mask   
        f_ishift_b = np.fft.ifftshift(fshift_b)
        img_back_b = np.fft.ifft2(f_ishift_b)
        img_back_b = np.abs(img_back_b)

        f_g = np.fft.fft2(img_g)
        fshift_g = np.fft.fftshift(f_g)
        fshift_g = fshift_g*self.mask   
        f_ishift_g = np.fft.ifftshift(fshift_g)
        img_back_g = np.fft.ifft2(f_ishift_g)
        img_back_g = np.abs(img_back_g)

        inv= [ img_back_r/img_back_r.max(), img_back_b/img_back_b.max(), img_back_g/img_back_g.max()]
        inv = np.array(inv) * 4 * 255
        inv = np.transpose(inv,(1,2,0))
        inv = inv.astype(np.uint8)
        return inv
    
    def __len__(self):
        return len(self.imgs)

class Dataset_seg_freq_resnet:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        self.datapath = datapath
        self.type_index = {'original':0, 'Deepfakes': 1, 'FaceSwap': 2,'Face2Face':3, 'NeuralTextures':4}
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

    
        size = 299
        
        self.transform =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])

        self.transform_freq =  transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224,224)),
            transforms.ToTensor()
        ])
        
       
        self.transform_mask = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['map_size']),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])
        # mix radius=20
        
        self.mask = self.create_circular_mask(299,299,radius=20)
        self.mask = np.invert(self.mask)
    
    def create_circular_mask(self, h, w, center=None, radius=None):
        if center is None: # use the middle of the image
            center = [int(w/2), int(h/2)]
        if radius is None: # use the smallest distance between the center and image walls
            radius = min(center[0], center[1], w-center[0], h-center[1])
        Y, X = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((X - center[0])**2 + (Y-center[1])**2)
        mask = dist_from_center <= radius
        return mask
    
    def load_image(self, path):
        img = cv2.imread(path)
        img = cv2.resize(img, (299,299))
        img_freq = img
        img_freq = self.get_freq(img_freq)
        return self.transform(img), self.transform_freq(img_freq)

    def load_gt_mask(self, path):
        mask = cv2.imread(path)
        return self.transform_mask(mask)

    def __getitem__(self, index):
        img_item = self.imgs[index]
        # print('img', config.DATA_SOURCE_PATH + img_item[1])
        img,freq = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
       
        if self.datatype == 'train':
            gt_path = img_item[1].replace('ffpp', 'ffpp_ffd_mask').replace('c23', 'raw').replace('c40', 'raw')
            gt_msk = self.load_gt_mask(config.DATA_SOURCE_PATH + gt_path)
            # eturn self.transform(img),self.transform_mask(gt_msk), label
            return img, freq, gt_msk, label
           
        if self.datatype == 'test' and (self.datapath == 'ffpp_c0' or self.datapath == 'ffpp_c23' or self.datapath == 'ffpp_c40'):
            a = img_item[1].replace('ffpp/', '').replace('manipulated/','').split('/')[0]
            return  img,freq,  label, self.type_index[a]

        return img, freq, label

    def get_freq(self, img_color):
        img_color = cv2.resize(img_color, (299,299))
        img_r = img_color[:,:,0]
        img_b = img_color[:,:,1]
        img_g = img_color[:,:,2]

        # Calculate FFT and appply mask for each channel
        f_r = np.fft.fft2(img_r)
        fshift_r = np.fft.fftshift(f_r)       
        fshift_r = fshift_r*self.mask       
        f_ishift_r = np.fft.ifftshift(fshift_r)
        img_back_r = np.fft.ifft2(f_ishift_r)
        img_back_r = np.abs(img_back_r)

        f_b = np.fft.fft2(img_b)
        fshift_b = np.fft.fftshift(f_b)
        fshift_b = fshift_b*self.mask   
        f_ishift_b = np.fft.ifftshift(fshift_b)
        img_back_b = np.fft.ifft2(f_ishift_b)
        img_back_b = np.abs(img_back_b)

        f_g = np.fft.fft2(img_g)
        fshift_g = np.fft.fftshift(f_g)
        fshift_g = fshift_g*self.mask   
        f_ishift_g = np.fft.ifftshift(fshift_g)
        img_back_g = np.fft.ifft2(f_ishift_g)
        img_back_g = np.abs(img_back_g)

        inv= [ img_back_r/img_back_r.max(), img_back_b/img_back_b.max(), img_back_g/img_back_g.max()]
        inv = np.array(inv) * 4 * 255
        inv = np.transpose(inv,(1,2,0))
        inv = inv.astype(np.uint8)
        return inv
    
    def __len__(self):
        return len(self.imgs)

class Dataset_high_low_mask:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])
            
        self.transform_mask = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['map_size']),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])


    def load_image(self, path):
        return self.transform(imread(path))
    
    def get_edge_area(self, path):
        image = cv2.imread(path)
        ## doc : 2-0
        image = cv2.resize(image, (300,300))
        # image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_blur = cv2.GaussianBlur(image,(3,3),2)
        image_blur = np.array(image_blur,dtype= int)
        image_final = image_blur - image
        # image_final = np.where(image_final>-0.01, 255, image_final)
        image_final = image_final.astype(np.uint8)
        image_final = np.where(image_final<0, 255, image_final)
        image_final = cv2.cvtColor(image_final, cv2.COLOR_BGR2GRAY)
        image_final = np.where(image_final > 120, 255, 0)
        image_final = image_final.astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        eroded=cv2.erode(image_final,kernel);
        #膨胀图像  
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
        dilated = cv2.dilate(eroded,kernel)
        return dilated
    
    def load_high_mask(self, path):
        dilated = self.get_edge_area(path)
        return self.transform_mask(np.array(dilated, dtype=np.uint8))

    def load_low_mask(self, path):
        dilated = self.get_edge_area(path)
        dilated = np.where(dilated > 120, 0, 255)
        return self.transform_mask(np.array(dilated, dtype=np.uint8))

    def __getitem__(self, index):
        img_item = self.imgs[index]
        img = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
        
        high_mask = self.load_high_mask(config.DATA_SOURCE_PATH + img_item[1])
        low_mask = self.load_low_mask(config.DATA_SOURCE_PATH + img_item[1])
       
        return img, label, high_mask, low_mask


    def __len__(self):
        return len(self.imgs)

class Dataset_dct_no_mask:
    def __init__(self, datatype, datapath):
        self.datatype = datatype
        fh = open(config.DATA_PATH + datapath +'/'+ datatype + '.txt', 'r')
        data_content = fh.read().splitlines()
        #print(len(content))
        imgs = list([])
        for img_line in data_content:
            words = img_line.rstrip().split(' ')
            imgs.append((int(words[0]), words[1]))
        self.imgs = imgs

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(config.XCEPTION['img_size']),
            transforms.ToTensor(),
            transforms.Normalize(*config.XCEPTION['norms'])
        ])
        
    def generate_filter(self, start, end, size):
        return [[0. if i + j > end or i + j <= start else 1. for j in range(size)] for i in range(size)]



    def load_image(self, path):
        size = 300
        high_filter = np.array(self.generate_filter(size//8, size * 2, size))
        high = []
        image_3 = cv2.imread(path)
        image_3 = cv2.resize(image_3,(size,size))
        for channel in range(3): 
            image = image_3[:,:,channel]
            image = image.astype('float')
            img_dct = cv2.dct(image) 
            high_frenquency = np.array(img_dct) * high_filter
            img_high = cv2.idct(high_frenquency)
            high.append(img_high)
        enhance_high = np.transpose(high, (1,2,0))
        # plt.subplot(331)
        # plt.imshow(enhance_high)
        # plt.title('original image')
        # plt.show()
        enhance_high = np.array(enhance_high, dtype=np.uint8)
        return enhance_high

    def __getitem__(self, index):
        img_item = self.imgs[index]
        img = self.load_image(config.DATA_SOURCE_PATH + img_item[1])
        label = img_item[0]
        img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.imgs)










def getStat(train_data):
    '''
    Compute mean and variance for training data
    :param train_data: 自定义类Dataset(或ImageFolder即可)
    :return: (mean, std)
    '''
    print('Compute mean and variance for training data.')
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=True)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    for X, _ in tqdm(train_loader):
        for d in range(3):
            mean[d] += X[:, d, :, :].mean()
            std[d] += X[:, d, :, :].std()
    mean.div_(len(train_data))
    std.div_(len(train_data))
    return list(mean.numpy()), list(std.numpy())
 
if __name__ == '__main__':
    train_dataset = Dataset_patch_dct_no_mask('eval','ffpp_c23')
    print(getStat(train_dataset))
