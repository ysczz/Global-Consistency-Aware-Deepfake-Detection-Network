
ROOT_PATH = '/home/10701001/code/sobel/'
CHECKPOINT_PATH = ROOT_PATH + 'checkpoint/'
DATA_SOURCE_PATH = '/home/10701001/dataset/'
logDir = ROOT_PATH + 'log'

DATASET_NAME = 'ffpp'   ## e.g. ffpp  celeb  dffd
DATASET_TYPE = '_c23'       ##   e.g.  _c0  _c23  _c40  _v1  _v2
DATA_PATH ='/home/10701001/data/' 

device_ids = [0, 1]
BATCH_SIZE = 32
MAX_EPOCHS = 100
LEARNING_RATE = 0.0002
SAVE_EPOCH = 5
XCEPTION = { 
    'img_size': (299, 299),
    'map_size': (19, 19),
    'norms': [[0.5] * 3, [0.5] * 3]
}

Center = { 
    'img_size': (320, 320),
    'map_size': (20, 20),
    'norms': [[0.5] * 3, [0.5] * 3]
}
