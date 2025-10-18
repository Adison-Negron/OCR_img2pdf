import os
import numpy
import torch
import pandas
import torchvision
from torchvision.io import decode_image
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import matplotlib
import PIL
import glob
from PIL import Image






matplotlib.use('TkAgg')
###Path definitions###

dataset1_imglbls = "Datasets/OCR/Scanset1/Book-Scan-OCR/final_ground_truth.csv"
dataset1_imgs = "Datasets/OCR/Scanset1/Book-Scan-OCR/altered_images"

dataset2_imglbls = "Datasets/OCR/old-books-dataset-master/groundtruth"
dataset2_imgs = "Datasets/OCR/old-books-dataset-master/500dpi/tiff"

FIELDS = ['filename','text']


def resize_images(input_folder, output_folder,size = (720,1024)):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    

        image_paths = glob.glob(os.path.join(input_folder, '*.jpg'))
        for img in image_paths:
            with Image.open(img) as im:
                temp = im.resize(size)
                temp.save(os.path.join(output_folder, os.path.basename(img)))
        return
    else:
        print("Output folder already exists. Skipping resizing.")
        return


###Functions###

def read_image(path):
    return torchvision.io.read_image(path)/255


class OCRDataset(Dataset):
    def __init__(self, imglbls_path: str, imgs_path: str, transform=None, target_transform=None):
        df = pandas.read_csv(imglbls_path, usecols=FIELDS, keep_default_na=False)
        df['filename'] = df['filename'].astype(str).str.strip()
        df['text']     = df['text'].astype(str).str.strip()
        df['text']= df['text'].replace(r'[\n\r\t]', ' ', regex=True)
        df['text'] = df['text'].str.replace('  ', ' ')


        self.imglbls = df
        self.imgs_path = imgs_path
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.imglbls)

    def __getitem__(self, idx):
        fname = self.imglbls.loc[idx, 'filename']
        img_path = os.path.join(self.imgs_path,str(fname))

        img = read_image(img_path)
        label = self.imglbls.loc[idx, 'text']

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            label = self.target_transform(label)
        return img, label



def get_dataset_image(idx):
    df = pandas.read_csv(dataset1_imglbls, usecols=FIELDS, keep_default_na=False)
    df['filename'] = df['filename'].astype(str).str.strip()
    df['text']     = df['text'].astype(str).str.strip()
    df['text']= df['text'].replace(r'[\n\r\t]', ' ', regex=True)
    df['text'] = df['text'].str.replace('  ', ' ')


    imglbls = df
    fname = imglbls.loc[idx, 'filename']
    img_path = os.path.join(dataset1_imgs,str(fname))
    print(f"Image path: {img_path}")
    img = read_image(img_path).float() / 255.0
    label = imglbls.loc[idx, 'text']
    print(f"Label: {label}")

    image = decode_image(torch.from_numpy(numpy.fromfile(img_path, dtype=numpy.uint8)))
    plt.imshow(image.permute(1, 2, 0))
    plt.show()



def main():

    resize_images("Datasets/OCR/Scanset1/Book-Scan-OCR/images",
                  "Datasets/OCR/Scanset1/Book-Scan-OCR/altered_images",
                  size=(720,1024))

    #Setup training and validation dataset
    OCR_training_dataset = OCRDataset(imglbls_path=dataset1_imglbls,
                                      imgs_path=dataset1_imgs)
    OCR_validation_dataset = OCRDataset(imglbls_path=dataset1_imglbls,
                                        imgs_path=dataset1_imgs)
    

    training_dataloader = DataLoader(OCR_training_dataset, batch_size=10, shuffle=True)
    validation_dataloader = DataLoader(OCR_validation_dataset, batch_size=10, shuffle=False)



    #test# 
    train_features, train_labels = next(iter(training_dataloader))
    print(f"Feature batch shape: {train_features.size()}")
    print(f"Labels batch shape: {len(train_labels)}")
    img = train_features[0].squeeze()
    label = train_labels[0]
    plt.imshow(img.permute(1, 2, 0))
    plt.show()
    print(f"Label: {label}")


if __name__ == "__main__":
    main()