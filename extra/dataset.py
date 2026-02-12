import collections
import os
import shutil
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import matplotlib

# matplotlib.use("TKAgg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO
import yaml

import numpy as np
import cv2
import torch
import torchvision
from torch.utils.data import Dataset as DT, DataLoader, Subset
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import pickle
import glob as glob


class Dataset:

    def __init__(self, name="dataset", path="./dataset", n_classes=0, class_map={}):
        self.name = name
        self.path = path
        self.n_classes = n_classes
        self.class_map = class_map
        self.loaded = False

        self.train_df = pd.DataFrame()
        self.val_df = pd.DataFrame()
        self.test_df = pd.DataFrame()

        self.images_path = os.path.join(path, "images")
        self.labels_path = os.path.join(path, "labels")

        if os.path.exists(path):
            shutil.rmtree(path)

        os.mkdir(path)
        os.mkdir(self.images_path)
        os.mkdir(self.labels_path)

    def delete(self):
        if os.path.exists(self.path):
            shutil.rmtree(self.path)

    def from_raw(
        self,
        raw_path,
        preprocess,
        fraction=1,
        skew=False,
        normalize=False,
        max=0,
        equal=False,
    ):
        if preprocess is None:
            raise Exception("Preprocess not defined")

        preprocess(
            fig_name=self.name,
            src=raw_path,
            out=self.path,
            n_classes=self.n_classes,
            fraction=fraction,
            skew=skew,
            normalize=normalize,
            max=max,
            equal=equal,
        )

        self.loaded = True

    def from_datasets(self, datasets=[]):
        for dataset in datasets:
            if dataset.loaded:
                self.train_df = pd.concat(
                    [self.train_df, dataset.train_df], ignore_index=True
                )
                self.val_df = pd.concat(
                    [self.val_df, dataset.val_df], ignore_index=True
                )
                self.test_df = pd.concat(
                    [self.test_df, dataset.test_df], ignore_index=True
                )

                shutil.copytree(
                    dataset.images_path, self.images_path, dirs_exist_ok=True
                )
                shutil.copytree(
                    dataset.labels_path, self.labels_path, dirs_exist_ok=True
                )

        self.loaded = True

    def show_distribution(self, title, class_list, df):
        class_distribution = []
        class_labels = []

        color = plt.cm.viridis(np.linspace(0, 1, len(class_list)))
        for i in sorted(class_list):
            try:
                # class_distribution.append(100 * np.count_nonzero(df[i]) / df.shape[0])
                class_distribution.append(np.sum(df[i]))
                class_labels.append(self.class_map[int(i)])
            except Exception:
                class_distribution.append(0)

        # Make plot
        plt.figure(figsize=(10, 5))
        plt.bar(class_labels, class_distribution, color=color, width=1, edgecolor="k")
        plt.title(f"{title}    nImages: {str(len(df))}")
        plt.xticks(rotation=90)
        plt.xlabel("Classes")
        plt.ylabel("Instances")
        plt.yticks(
            np.arange(
                0,
                max(class_distribution) + int(max(class_distribution) / 10),
                int(max(class_distribution) / 10),
            )
        )
        plt.ylim(0, max(class_distribution))
        # plt.show()
        plt.savefig(self.name + title, bbox_inches="tight")
        plt.close()

    def get_distribution(self):
        labels_column = []
        total_labels = []
        image_names_column = []

        # Get the labels from the txt files and make a label column list of all image labels (without duplicates)
        for split in ["train", "test", "val"]:
            for file in os.listdir(os.path.join(self.labels_path, split)):
                if os.path.isfile(os.path.join(self.labels_path, split, file)):
                    filename, extension = os.path.splitext(file)
                    image_names_column.append(filename + ".jpg")
                    with open(os.path.join(self.labels_path, split, file)) as txt:
                        orig_labels = []
                        for line in txt:
                            words = line.split()
                            orig_labels.append(int(words[0]))
                            total_labels.append(int(words[0]))
                        labels_column.append(orig_labels)

        # Create csv data
        csv_rows = zip(image_names_column, labels_column)

        # Load dataframe and convert to column per label
        df = pd.DataFrame(csv_rows, columns=["images", "labels"])
        labels = df["labels"]
        cs = collections.Counter(total_labels)

        text_to_category = {label: [] for label in cs.keys()}
        for _, item in df.iterrows():
            for label in text_to_category:
                text_to_category[label].append(item["labels"].count(label))

        for label in text_to_category:
            df[label] = text_to_category[label]

        del df["labels"]

        print(df.head(5))

        class_list = list(filter(lambda x: x != "images", df.columns))

        self.show_distribution(self.name, class_list, df)

    def generate_split_df(self, train, val, test, debug=False):

        labels_column = []
        total_labels = []
        image_names_column = []

        # Get the labels from the txt files and make a label column list of all image labels (without duplicates)
        for file in os.listdir(self.labels_path):
            if os.path.isfile(os.path.join(self.labels_path, file)):
                filename, extension = os.path.splitext(file)
                image_names_column.append(filename + ".jpg")
                with open(os.path.join(self.labels_path, file)) as txt:
                    orig_labels = []
                    for line in txt:
                        words = line.split()
                        orig_labels.append(int(words[0]))
                        total_labels.append(int(words[0]))
                    labels_column.append(orig_labels)

        # Create csv data
        csv_rows = zip(image_names_column, labels_column)

        # Load dataframe and convert to column per label
        df = pd.DataFrame(csv_rows, columns=["images", "labels"])
        labels = df["labels"]
        cs = collections.Counter(total_labels)

        text_to_category = {label: [] for label in cs.keys()}
        for _, item in df.iterrows():
            for label in text_to_category:
                text_to_category[label].append(item["labels"].count(label))

        for label in text_to_category:
            df[label] = text_to_category[label]

        del df["labels"]

        if debug:
            print(df.head(5))

        class_list = list(filter(lambda x: x != "images", df.columns))

        if debug:
            self.show_distribution("Before Split", class_list, df)

        X = labels.to_numpy()
        Y = df[class_list].to_numpy(dtype=np.float32)
        msss = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=1 - train, random_state=0
        )

        for train_index, tmp_index in msss.split(X, Y):
            train_list = train_index.tolist()
            tmp_list = tmp_index.tolist()
            for i in range(len(train_list)):
                train_list[i] = image_names_column[train_list[i]]

            for i in range(len(tmp_list)):
                tmp_list[i] = image_names_column[tmp_list[i]]

        train_df = df[df["images"].isin(train_list)]
        tmp_df = df[df["images"].isin(tmp_list)]
        tmp_index = df.index[df["images"].isin(tmp_list)].to_list()

        if test == 0:
            return train_df, tmp_df, pd.DataFrame()

        if val == 0:
            return train_df, pd.DataFrame(), tmp_df

        X = labels[tmp_index].to_numpy()
        Y = tmp_df[class_list].to_numpy(dtype=np.float32)
        msss = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=val / (test + val), random_state=0
        )

        for test_index, val_index in msss.split(X, Y):
            val_list = val_index.tolist()
            test_list = test_index.tolist()
            for i in range(len(val_list)):
                val_list[i] = tmp_list[val_list[i]]

            for i in range(len(test_list)):
                test_list[i] = tmp_list[test_list[i]]

        val_df = df[df["images"].isin(val_list)]
        test_df = df[df["images"].isin(test_list)]

        if debug:
            self.show_distribution("Train Split", class_list, train_df)
            self.show_distribution("Val Split", class_list, val_df)
            self.show_distribution("Test Split", class_list, test_df)

        return train_df, val_df, test_df

    def mv_img_to_split(self, split, df):
        images_path = os.path.join(self.images_path, split)
        labels_path = os.path.join(self.labels_path, split)

        if os.path.exists(images_path):
            shutil.rmtree(images_path)

        if os.path.exists(labels_path):
            shutil.rmtree(labels_path)

        os.mkdir(images_path)
        os.mkdir(labels_path)

        if df.empty:
            return

        for file in df["images"]:
            label = file.replace(".jpg", ".txt")

            og_path = os.path.join(self.images_path, file)
            target_path = os.path.join(images_path, file)
            os.replace(og_path, target_path)

            og_txt_path = os.path.join(self.labels_path, label)
            target_txt_path = os.path.join(labels_path, label)
            os.replace(og_txt_path, target_txt_path)

    def split(self, train=0.70, val=0.10, test=0.20):
        if not self.loaded:
            raise Exception("Dataset is not loaded")

        self.train_df, self.val_df, self.test_df = self.generate_split_df(
            train, val, test, True
        )

        self.mv_img_to_split("train", self.train_df)
        self.mv_img_to_split("val", self.val_df)
        self.mv_img_to_split("test", self.test_df)

    def add_weighted_imgs(self, split, dt, df):
        images_path = os.path.join(self.images_path, split)
        labels_path = os.path.join(self.labels_path, split)

        if df.empty:
            return

        for file in df["images"]:
            label = file.replace(".jpg", ".txt")

            og_path = os.path.join(dt.images_path, split, file)
            target_path = os.path.join(images_path, file)
            os.replace(og_path, target_path)

            og_txt_path = os.path.join(dt.labels_path, split, label)
            target_txt_path = os.path.join(labels_path, label)
            os.replace(og_txt_path, target_txt_path)

    def add_dt_weighted(self, dt, weight):
        train_imgs = int(self.train_df.shape[0] * weight)
        val_imgs = int(self.val_df.shape[0] * weight)
        test_imgs = int(self.test_df.shape[0] * weight)

        if not dt.loaded:
            raise Exception("Dataset is not loaded")

        train_imgs = min(train_imgs, dt.train_df.shape[0])
        val_imgs = min(val_imgs, dt.val_df.shape[0])
        test_imgs = min(test_imgs, dt.test_df.shape[0])

        add_train_df = dt.train_df.sample(n=train_imgs, random_state=1)
        add_val_df = dt.val_df.sample(n=val_imgs, random_state=1)
        add_test_df = dt.test_df.sample(n=test_imgs, random_state=1)

        self.add_weighted_imgs("train", dt, add_train_df)
        self.add_weighted_imgs("val", dt, add_val_df)
        self.add_weighted_imgs("test", dt, add_test_df)

    def train(self, labeled_classes, out, base_model="yolo11s.pt", aug=False):
        yaml_path = os.path.join(self.path, f"{self.name}.yaml")

        # Data to be written to the YAML file
        data = {
            "path": self.path,
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": labeled_classes,
        }

        # Writing the data to a YAML file
        with open(yaml_path, "w") as file:
            yaml.dump(data, file)

        model = YOLO(base_model)
        if not aug:
            model.train(
                data=yaml_path,
                epochs=200,
                patience=100,
                lr0=0.001,
                lrf=0.001,
                batch=8,
                hsv_h=0,
                hsv_s=0,
                hsv_v=0,
                translate=0,
                scale=0,
                fliplr=0,
                mosaic=0,
                erasing=0,
                project=out,
                device=-1,
                multi_scale=True,
                name=f"{self.name}_noAug",
            )
            model.val(
                data=yaml_path, split="test", plots=True, name=f"{self.name}_noAug_Test"
            )
        else:
            model.train(
                data=yaml_path,
                epochs=200,
                patience=100,
                lr0=0.001,
                lrf=0.001,
                batch=8,
                project=out,
                device=-1,
                multi_scale=True,
                name=self.name,
            )
            model.val(
                data=yaml_path, split="test", plots=True, name=f"{self.name}_Test"
            )
        model.export(format="torchscript")

    def train_cnn(self, labeled_classes, out, aug=False):

        class trashDataset(DT):
            def __init__(self, img_path, label_path, classes, transforms=None):
                super().__init__()
                print("Preparing the dataset...")

                self.image_dir = img_path
                self.label_dir = label_path
                self.classes = classes
                self.transforms = transforms

                # Create a list of image file names (in sorted order - this is optional)
                self.image_paths = glob.glob(f"{img_path}/*.jpg")
                all_images = [
                    image_path.split(os.path.sep)[-1] for image_path in self.image_paths
                ]
                self.all_images = sorted(all_images)

                # Create a list of image file names (in sorted order - this is optional)
                self.label_paths = glob.glob(f"{label_path}/*.txt")
                all_labels = [
                    label_path.split(os.path.sep)[-1] for label_path in self.label_paths
                ]
                self.all_labels = sorted(all_labels)

                # Filter the dataset based on given conditions:
                # self.filter_dataset()
                print("Dataset prepared")

            def __getitem__(self, idx):
                target = {}

                def img_transform(img):
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
                    img /= 255.0
                    img = torch.from_numpy(img).permute(2, 0, 1)
                    return img

                # Read input image
                image_name = self.all_images[idx]
                image_path = os.path.join(self.image_dir, image_name)
                image = cv2.imread(image_path)
                height, width = image.shape[:2]
                image = img_transform(image)

                label_name = self.all_labels[idx]
                label_path = os.path.join(self.label_dir, label_name)

                with open(label_path) as f:
                    gt_info = f.readlines()

                classes_list = []
                boxes_list = []
                for line in gt_info:
                    [name, x, y, w, h] = line.rstrip().split(" ")
                    x = int(float(x) * width)
                    y = int(float(y) * height)
                    w = int(float(w) * width)
                    h = int(float(h) * height)

                    xmin = x - w // 2
                    ymin = y - h // 2
                    xmax = x + w // 2
                    ymax = y + h // 2
                    boxes_list.append([xmin, ymin, xmax, ymax])
                    classes_list.append(int(name))

                boxes = torch.Tensor(boxes_list).float()
                labels = torch.LongTensor(classes_list)

                # if self.transforms:
                #     image = self.transforms.random_adjust_contrast(image, enable=True)
                #     image = self.transforms.random_adjust_brightness(image, enable=True)
                #     image, boxes = self.transforms.random_hflip(image, boxes, enable=True)

                target["boxes"] = (
                    boxes  # Hint: Shape -> [N, 4] with N = Number of Boxes
                )
                target["labels"] = labels  # Hint: Shape -> [N] with N = Number of Boxes

                return image, target

            def __len__(self):
                return len(self.all_images)

            """
            Filter the dataset by removing images with no labels and incorrect bounding boxes
            """

            def filter_dataset(self):
                print("Filtering the dataset...")
                remove_images = []

                # There are no labels for some images because they show an 'empty' scene → these images should be filtered out.
                for image_file in self.all_images.copy():
                    if image_file not in self.gt_info["Frame"].values:
                        remove_images.append(image_file)
                        self.all_images.remove(image_file)
                    print("Images removed with no labels: ", len(remove_images))

                # There are incorrect bounding boxes in the dataset (e.g. xmax=xmin).
                valid_box_mask = (self.gt_info["xmax"] - self.gt_info["xmin"] > 0) & (
                    self.gt_info["ymax"] - self.gt_info["ymin"] > 0
                )
                print(
                    "Images removed with incorrect bounding boxes: ",
                    len(self.gt_info) - valid_box_mask.shape[0],
                )
                self.gt_info = self.gt_info[
                    valid_box_mask
                ]  # TODO: correct this masking

        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            min_size=300, max_size=640, pretrained=True
        )
        num_classes = len(labeled_classes)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        model.to(device)

        num_epochs = 100
        BATCH_SIZE = 8
        OUTPUT_DIR = "test"
        loss_dict = {"train_loss": [], "valid_loss": []}

        # construct an optimizer
        params = [p for p in model.parameters() if p.requires_grad]
        # optimizer = torch.optim.SGD(
        #     params, lr=LR, momentum=LR_MOMENTUM, weight_decay=LR_DECAY_RATE
        # )
        optimizer = torch.optim.Adam(params)

        # create a train- and validation-dataset with our vehicleDataset
        dataset = trashDataset(
            "datasets/TACO/images/train",
            "datasets/TACO/labels/train",
            labeled_classes,
            transforms=None,
        )
        dataset_test = trashDataset(
            "datasets/TACO/images/val",
            "datasets/TACO/labels/val",
            labeled_classes,
            transforms=None,
        )

        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=0.1, gamma=0.1
        )

        def collate_fn(batch):
            return tuple(zip(*batch))

        # define training and validation data loaders
        data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            collate_fn=collate_fn,
        )

        data_loader_test = torch.utils.data.DataLoader(
            dataset_test,
            batch_size=1,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn,
        )

        for epoch in range(num_epochs):
            print("----------Epoch {}----------".format(epoch + 1))

            # Train the model for one epoch
            train_loss_list = train_one_epoch(
                model, optimizer, data_loader, device, epoch
            )
            loss_dict["train_loss"].append(train_loss_list)

            lr_scheduler.step()

            # Run evaluation
            valid_loss_list = evaluate(model, data_loader_test, device)
            loss_dict["valid_loss"].append(valid_loss_list)

            # Svae the model ckpt after every epoch
            ckpt_file_name = f"{OUTPUT_DIR}/epoch_{epoch+1}_model.pth"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss_dict": loss_dict,
                },
                ckpt_file_name,
            )

            # NOTE: The losses are accumulated over all iterations
            plot_loss(loss_dict["train_loss"], loss_dict["valid_loss"])

        # Store the losses after the training in a pickle
        with open(f"{OUTPUT_DIR}/loss_dict.pkl", "wb") as file:
            pickle.dump(loss_dict, file)

        print("Training Finished !")


"""
Function to train the model over one epoch.
"""

from tqdm import tqdm


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    train_loss_list = []

    tqdm_bar = tqdm(data_loader, total=len(data_loader))
    for idx, data in enumerate(tqdm_bar):
        optimizer.zero_grad()
        images, targets = data

        images = list(image.to(device) for image in images)
        targets = [
            {k: v.to(device) for k, v in t.items()} for t in targets
        ]  # targets = {'boxes'=tensor, 'labels'=tensor}

        losses = model(images, targets)

        loss = sum(loss for loss in losses.values())
        loss_val = loss.item()
        train_loss_list.append(loss.detach().cpu().numpy())

        loss.backward()
        optimizer.step()

        tqdm_bar.set_description(desc=f"Training Loss: {loss:.3f}")

    return np.mean(train_loss_list)


"""
Function to validate the model
"""


def evaluate(model, data_loader_test, device):
    val_loss_list = []

    tqdm_bar = tqdm(data_loader_test, total=len(data_loader_test))

    for i, data in enumerate(tqdm_bar):
        images, targets = data

        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        with torch.no_grad():
            losses = model(images, targets)

        loss = sum(loss for loss in losses.values())
        loss_val = loss.item()
        val_loss_list.append(loss_val)

        tqdm_bar.set_description(desc=f"Validation Loss: {loss:.4f}")
    return np.mean(val_loss_list)


"""
Function to plot training and valdiation losses and save them in `output_dir'
"""


def plot_loss(train_loss, valid_loss):
    figure_1, train_ax = plt.subplots()
    figure_2, valid_ax = plt.subplots()

    train_ax.plot(train_loss, color="blue")
    train_ax.set_xlabel("Iteration")
    train_ax.set_ylabel("Training Loss")

    valid_ax.plot(valid_loss, color="red")
    valid_ax.set_xlabel("Iteration")
    valid_ax.set_ylabel("Validation loss")

    figure_1.savefig(f"test/train_loss.png")
    figure_2.savefig(f"test/valid_loss.png")
    plt.close()
