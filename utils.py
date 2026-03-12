import os
import sys


class Logger:

    def __init__(self, log_file):

        if sys.stdout.isatty():
            self.file = None
        else:
            self.file = open(log_file, "a")

    def log(self, msg):

        print(msg)

        if self.file:
            self.file.write(msg + "\n")
            self.file.flush()


def get_train_samples(train_dir):

    samples = []
    labels = []

    classes = sorted(os.listdir(train_dir))

    for cls in classes:

        class_path = os.path.join(train_dir, cls)

        if not os.path.isdir(class_path):
            continue

        label = int(cls.split("_")[0])

        for sample in os.listdir(class_path):

            sample_path = os.path.join(class_path, sample)

            if os.path.isdir(sample_path):

                samples.append(sample_path)
                labels.append(label)

    return samples, labels


def get_val_samples(val_dir):

    samples = []

    for sample in os.listdir(val_dir):

        sample_path = os.path.join(val_dir, sample)

        if os.path.isdir(sample_path):
            samples.append(sample_path)

    return samples