"""
This will be used to load and also encode the sequences
"""
import numpy as np
import pandas as pd
import random
import torch
from torch.utils.data import TensorDataset

# (NO AI USED IN THIS FILE)

### Functions for Original CNN (No AI used)

def read_utr_mrl(filename: str) -> dict[str, float]:
    """
    This function will take the lines of sequences from the sequence csv file and return the sequences as well as the MRL values
    """

    raw_lines: list[str] = []

    with open(filename, "r", encoding="utf-8-sig") as file:

        for line in file:

            raw_lines.append(line.rstrip("\n"))

    num_lines = len(raw_lines)

    utr_mrl_dict = {}

    for r in range(1, num_lines):

        split_lines = raw_lines[r].strip().split(",")

        utr = str(split_lines[1])
        mrl = float(split_lines[32])

        utr_mrl_dict[utr] = mrl

        if r == num_lines - 1:
            print(num_lines - 1, "rows read.")

    return utr_mrl_dict

def encode_sequence(utr_mrl_dict: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """
    This function will go through the dictionary, encode each sequence, then return an array for the encoded sequences, and an array for the MRL values for each
    """

    num_seq = len(utr_mrl_dict)

    # maybe add to np.zeros((num_seq, 4, 50), dtype=np.float32), same for mrl_array
    encoded_arrays = np.zeros((num_seq, 4, 50), dtype=np.float32)

    mrl_array = np.zeros((num_seq), dtype=np.float32)

    count = 0

    for seq, mrl in utr_mrl_dict.items():

        seq_array = one_hot_encode(seq)

        encoded_arrays[count] = seq_array

        mrl_array[count] = mrl

        if count == num_seq - 1:
            print(count+1, "sequences encoded.")

        count += 1

    return (encoded_arrays, mrl_array)

def encode_split(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    This function takes a data split from my read_depth_splits function, gets UTR and their paired MRL, then gives it to encode_sequence
    """

    # Ill establish a dictionary to put the data into
    utr_mrl_dict = {}

    # I can loop through all the utr sequences and their rl and add them to the dictionary
    for utr, mrl in zip(table["utr"], table["rl"]):

        utr_mrl_dict[utr] = mrl

    # I can then run this dictionary through the encode_sequence function
    encoded = encode_sequence(utr_mrl_dict)

    # return the new array of encoded sequences
    return encoded

def assign_data(encoded_data: tuple[np.ndarray, np.ndarray]) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    This function will take a seed and get a bunch of indexes at proportions for testing, validating, and training. It will then use the indexes to randomly pull the encoded data and assign it to each group. Then, a tuple of each group will be returned   
    """

    num_seq = len(encoded_data[0])

    index_list = list(range(num_seq))


    training, index_list = assign_training(encoded_data, num_seq)

    validating, index_list = assign_validating(encoded_data, index_list, num_seq)

    testing = assign_testing(encoded_data, index_list)


    print("Data fully split.")

    return (training, validating, testing)

def assign_training(encoded_data: tuple[np.ndarray, np.ndarray], num_seq: int) -> tuple[tuple[np.ndarray, np.ndarray], list[int]]:
    """
    This function assigns the training data set and gives back an index list
    """

    training_fract = 0.8
    training_num = int(num_seq * training_fract)

    seed = 42
    random_num_gen = random.Random(seed)

    training_indexes = []
    index_list = list(range(num_seq))

    training = (np.zeros((training_num, 4, 50)), np.zeros(training_num))

    for i in range(training_num):

        index_list_len = len(index_list)

        random_num = random_num_gen.randint(0, (index_list_len - 1))

        random_index = index_list.pop(random_num)

        training_indexes.append(random_index)

        if i == training_num - 1:
            print(i+1, "Training indexes found.")

        tr_count = 0

    for index in training_indexes:

        data = encoded_data[0][index]
        mrl = encoded_data[1][index]

        training[0][tr_count] = data
        training[1][tr_count] = mrl

        tr_count += 1

    return training, index_list

def assign_validating(encoded_data: tuple[np.ndarray, np.ndarray], index_list: list[float], num_seq: int) -> tuple[tuple[np.ndarray, np.ndarray], list[int]]:
    """
    This function assigns the validating data set and returns an index list
    """

    validating_fract = 0.1
    validating_num = int(num_seq * validating_fract)

    seed = 42
    random_num_gen = random.Random(seed)

    validating_indexes = []

    validating = (np.zeros((validating_num, 4, 50)), np.zeros(validating_num))

    for i in range(validating_num):

        index_list_len = len(index_list)

        random_num = random_num_gen.randint(0, (index_list_len - 1))

        random_index = index_list.pop(random_num)

        validating_indexes.append(random_index)

        if i == validating_num - 1:
            print(i+1, "Validating indexes found.")

        va_count = 0

    for index in validating_indexes:

        data = encoded_data[0][index]
        mrl = encoded_data[1][index]

        validating[0][va_count] = data
        validating[1][va_count] = mrl

        va_count += 1

    return validating, index_list

def assign_testing(encoded_data: tuple[np.ndarray, np.ndarray], index_list: list[float]) -> tuple[tuple[np.ndarray, np.ndarray], list[int]]:
    """
    This function assigns the testing data set
    """

    testing_num = len(index_list)

    print(testing_num, "Testing indexes found.")

    testing = (np.zeros((testing_num, 4, 50)), np.zeros(testing_num))


    va_count = 0

    for index in index_list:

        data = encoded_data[0][index]
        mrl = encoded_data[1][index]

        testing[0][va_count] = data
        testing[1][va_count] = mrl

        va_count += 1

    return testing

def data_to_tensors(data: tuple[np.ndarray, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    This function will transform the numpy array data into pytorch tensors
    """

    sequences = data[0]
    mrls = data[1]

    sequence_tensor = torch.from_numpy(sequences).float()
    mrl_tensor = torch.from_numpy(mrls).float()

    print("Tensors made.")

    return sequence_tensor, mrl_tensor

def make_batches(data: tuple[torch.Tensor, torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    This takes the tensors for utrs and mrls and splits them up into batches of 128
    """

    batch_size = 128

    sequences = data[0]
    mrls = data[1]

    num_sequences = len(sequences)

    index_list = list(range(num_sequences))

    batch_list = []

    for i in range(0, num_sequences, batch_size):

        batch_indexes = index_list[i:(i + batch_size)]

        sequence_batch = sequences[batch_indexes]

        mrl_batch = mrls[batch_indexes]

        batch_list.append((sequence_batch, mrl_batch))

    print("Batches list made.")

    return batch_list

def split_to_tensors(frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """
    This function will take the data splits made from read depth and make it into tensors for the CNN
    """

    # I will establish the shape of the np array
    frame_shape = (len(frame), 4, 50)

    # I will make an np array for the sequences
    sequences = np.zeros(frame_shape, dtype=np.float32)

    # I can then go through each sequence and encode it, then using the index, put it in the np array
    for i, utr in enumerate(frame["utr"]):

        encoded_array = one_hot_encode(utr)
        
        sequences[i] = encoded_array

    # I then need to make this array into tensors
    sequences_torch = torch.from_numpy(sequences)

    # I also need to make the mrls into pytorch tensor
    mrls = frame["rl"]
    mrls_numpy = mrls.to_numpy(dtype=np.float32)
    mrls_torch = torch.from_numpy(mrls_numpy)

    # return the tensors
    return sequences_torch, mrls_torch



### Functions for Original and Optimized CNNs (No AI used)

def read_depth_splits(filename: str) -> dict[str, pd.DataFrame]:
    """
    This will sort and split the sequences based on read depth, also shuffle the middle read sequences for training and validation. Returns all the data splits as a dictionary. This is so I can get similar outcomes as Evan
    """

    # I will establish columns so that I can read the csv
    columns = [
        "utr",
        "rl",
        "total_reads",
        "r0",
        "r1",
        "r2",
        "r3",
        "r4",
        "r5",
        "r6",
        "r7",
        "r8",
        "r9",
        "r10",
        "r11",
        "r12",
        "r13",
    ]

    data_table = pd.read_csv(filename, usecols=columns)

    # I will then sort the sequences from highest to lowest read count, stable so that equal counts stay same order
    data_table = data_table.sort_values("total_reads", ascending=False, kind="stable")

    # I can then split the data for high/middle/low read counts
    high_read = data_table[:20000]
    middle_read = data_table[20000:280000]
    low_read = data_table[280000:]

    # I will make a random number generator using numpy and use 42 as the seed
    range = np.random.default_rng(42)

    # I need a shuffled selection of sequences so I will establish an order to take with
    order = range.permutation(len(middle_read))

    # I can then take out of the middle read data using this order
    middle_shuffled = middle_read.take(order)

    # I will then split the middle sequences into training and validation sets. Keep 240,000 for training, 20,000 for validation
    training = middle_shuffled[:240000]
    validation = middle_shuffled[240000:]

    # I can then include all the data as a dictionary with the split names and their DataFrame
    data_dict = {
        "training": training,
        "validation": validation,
        "high_read_test": high_read,
        "low_read_test": low_read
    }

    # return the data dictionary
    return data_dict

def one_hot_encode(utr: str) -> np.ndarray:
    """
    This function takes a utr string and turns it into a n-dimensional array
    """

    array = np.zeros((4, 50))

    nt_order = "ATGC"

    for i in range(50):

        nt = str(utr[i])

        index = nt_order.index(nt)

        array[index, i] = 1

    return array 

def multiscale_dataset(table: pd.DataFrame, mrl_mean: float, mrl_std: float) -> TensorDataset:

    shape = (len(table), 4, 50)

    sequences = np.zeros(shape, dtype=np.float32)

    for i, utr in enumerate(table["utr"]):

        encoded = one_hot_encode(utr)

        sequences[i] = encoded

    sequences_torch = torch.from_numpy(sequences)

    mrls = table["rl"]
    mrls_numpy = mrls.to_numpy(dtype=np.float32)

    mrls_standardized = (mrls_numpy - mrl_mean) / mrl_std

    mrls_torch = torch.from_numpy(mrls_standardized)

    fraction_columns = [
        "r0", 
        "r1", 
        "r2",
        "r3",
        "r4",
        "r5",
        "r6",
        "r7",
        "r8",
        "r9",
        "r10",
        "r11",
        "r12",
        "r13"
    ]

    fractions = table[fraction_columns]

    fractions_numpy = fractions.to_numpy(dtype=np.float32)
    fractions_torch = torch.from_numpy(fractions_numpy)

    dataset = TensorDataset(sequences_torch, mrls_torch, fractions_torch)

    return dataset

def data_to_tensors(data: tuple[np.ndarray, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    This function will transform the numpy array data into pytorch tensors
    """

    sequences = data[0]
    mrls = data[1]

    sequence_tensor = torch.from_numpy(sequences).float()
    mrl_tensor = torch.from_numpy(mrls).float()

    print("Tensors made.")

    return sequence_tensor, mrl_tensor

def make_batches(data: tuple[torch.Tensor, torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    This takes the tensors for utrs and mrls and splits them up into batches of 128
    """

    batch_size = 128

    sequences = data[0]
    mrls = data[1]

    num_sequences = len(sequences)

    index_list = list(range(num_sequences))

    batch_list = []

    for i in range(0, num_sequences, batch_size):

        batch_indexes = index_list[i:(i + batch_size)]

        sequence_batch = sequences[batch_indexes]

        mrl_batch = mrls[batch_indexes]

        batch_list.append((sequence_batch, mrl_batch))

    print("Batches list made.")

    return batch_list



if __name__ == "__main__":

    pass
