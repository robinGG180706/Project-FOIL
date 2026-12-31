import random
import copy
import numpy as np
import torch
import torchvision
from torch.utils.data import random_split

def init(seed):
    """
    sets the seed for the random number generator
    """
        
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.mps.is_available() else 'cpu')
    print('Using device:', device)
    return device

def load_CIFAR(is_train):
    """
    Load the CIFAR10 datasets. Do not apply any transformations to them.
    """
    data = torchvision.datasets.CIFAR10(
        root="CIFAR10",
        train=is_train,
        download=True,
    )
    return data

def pretreatment(data):
    """
    Normalize like in the Annexe A
    """
    data.transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.CenterCrop(28),
        torchvision.transforms.Lambda(per_image_whitening),
    ])
    return data

def per_image_whitening(x):
    """
    Normalize like in the Annexe A
    """
    mean = x.mean()
    std = x.std(unbiased=False)
    adjusted_std = std.clamp(min=1.0 / np.sqrt(x.numel()))
    return (x - mean) / adjusted_std

def randomize_labels(data, ratio=1.0):
    """
    Reassigns the label of a random `ratio` fraction of the images in `data`
    to a random label, independently of their true label. The remaining
    images keep their true label. `ratio` must be between 0 and 1.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1")

    num_classes = len(data.classes)
    n = len(data.targets)
    n_random = int(ratio * n)
    idx = np.random.choice(n, size=n_random, replace=False)

    targets = np.array(data.targets)
    targets[idx] = np.random.randint(0, num_classes, size=n_random)
    data.targets = list(targets)
    return data

def randomize_pixels(data, ratio=1.0):
    """
    Applies an independent random permutation of the pixels to a random
    `ratio` fraction of the images in `data`, keeping the true label
    unchanged. The remaining images keep their original pixels. `ratio`
    must be between 0 and 1.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1")

    n, h, w, c = data.data.shape
    n_random = int(ratio * n)
    idx = np.random.choice(n, size=n_random, replace=False)

    flat = data.data[idx].reshape(n_random, h * w, c)
    perm = np.argsort(np.random.rand(n_random, h * w), axis=1)
    data.data[idx] = np.take_along_axis(flat, perm[:, :, None], axis=1).reshape(n_random, h, w, c)
    return data

def shuffled_pixels(data_train, data_test, ratio=1.0):
    """
    Applies a single random pixel permutation, shared between the train
    and test sets, to a random `ratio` fraction of the images of each
    set, keeping the true label unchanged. The remaining images keep
    their original pixels. `ratio` must be between 0 and 1.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1")

    n_train, h, w, c = data_train.data.shape
    n_test, _, _, _ = data_test.data.shape
    perm = np.random.permutation(h * w)

    n_random_train = int(ratio * n_train)
    idx_train = np.random.choice(n_train, size=n_random_train, replace=False)
    flat = data_train.data[idx_train].reshape(n_random_train, h * w, c)
    data_train.data[idx_train] = flat[:, perm, :].reshape(n_random_train, h, w, c)

    n_random_test = int(ratio * n_test)
    idx_test = np.random.choice(n_test, size=n_random_test, replace=False)
    flat = data_test.data[idx_test].reshape(n_random_test, h * w, c)
    data_test.data[idx_test] = flat[:, perm, :].reshape(n_random_test, h, w, c)

    return data_train, data_test

def gaussian_noise(data, ratio=1.0):
    """
    Replaces the pixels of a random `ratio` fraction of the images in
    `data` with random values drawn from a Gaussian distribution matching
    the mean and standard deviation of the original dataset, keeping the
    true label unchanged. The remaining images keep their original pixels.
    `ratio` must be between 0 and 1.
    """
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1")

    n = len(data.data)
    n_random = int(ratio * n)
    idx = np.random.choice(n, size=n_random, replace=False)

    mean = data.data.mean()
    std = data.data.std()
    noise = np.random.normal(mean, std, size=data.data[idx].shape)
    data.data[idx] = np.clip(noise, 0, 255).astype(data.data.dtype)
    return data

def config(data_train, data_test, configuration=0, ratio=1.0):
    """
    Applies a specific configuration to the train and test data
    0 - True labels
    1 - Random labels
    2 - Shuffled pixels
    3 - Random pixels
    4 - Gaussian noise 
    """
    data_train = copy.deepcopy(data_train)
    data_test = copy.deepcopy(data_test)

    # preprocess the data with the basics transformations
    data_train = pretreatment(data_train)
    data_test = pretreatment(data_test)
    
    match configuration:
        case 0:
            return data_train, data_test
        case 1:
            data_train = randomize_labels(data_train, ratio)
            data_test = randomize_labels(data_test, ratio)
            return data_train, data_test
        case 2:
            data_train, data_test = shuffled_pixels(data_train, data_test)
            return data_train, data_test
        case 3:
            data_train = randomize_pixels(data_train)
            data_test = randomize_pixels(data_test)
            return data_train, data_test
        case 4:
            data_train = gaussian_noise(data_train)
            data_test = gaussian_noise(data_test)
            return data_train, data_test
        case _:
            raise ValueError("number for configuration not in the range")
    
    