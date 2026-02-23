import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import time
from time import time
import shutil
import argparse
import configparser
import pandas as pd
from scipy.sparse.linalg import eigs
import networkx as nx
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
torch.cuda.empty_cache()

"""# Load Data"""

def load_graphdata_channel1(graph_signal_matrix_filename, num_of_hours, num_of_days, num_of_weeks, DEVICE, batch_size, shuffle=True):

    file = os.path.basename(graph_signal_matrix_filename).split('.')[0]

    dirpath = os.path.dirname(graph_signal_matrix_filename)

    filename = os.path.join('/kaggle/input/pems08preparefile',
                            file + '_r' + str(num_of_hours) + '_d' + str(num_of_days) + '_w' + str(num_of_weeks)) +'_astcgn'


    print('load file:', filename)

    file_data = np.load(filename + '.npz')
    train_x = file_data['train_x']  # (10181, 307, 3, 12)
    train_x = train_x[:, :, 0:1, :]
    train_target = file_data['train_target']  # (10181, 307, 12)

    val_x = file_data['val_x']
    val_x = val_x[:, :, 0:1, :]
    val_target = file_data['val_target']

    test_x = file_data['test_x']
    test_x = test_x[:, :, 0:1, :]
    test_target = file_data['test_target']

    mean = file_data['mean'][:, :, 0:1, :]  # (1, 1, 3, 1)
    std = file_data['std'][:, :, 0:1, :]  # (1, 1, 3, 1)

    # ------- train_loader -------
    train_x_tensor = torch.from_numpy(train_x).type(torch.FloatTensor).to(DEVICE)  # (B, N, F, T)
    train_target_tensor = torch.from_numpy(train_target).type(torch.FloatTensor).to(DEVICE)  # (B, N, T)

    train_dataset = torch.utils.data.TensorDataset(train_x_tensor, train_target_tensor)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # ------- val_loader -------
    val_x_tensor = torch.from_numpy(val_x).type(torch.FloatTensor).to(DEVICE)  # (B, N, F, T)
    val_target_tensor = torch.from_numpy(val_target).type(torch.FloatTensor).to(DEVICE)  # (B, N, T)

    val_dataset = torch.utils.data.TensorDataset(val_x_tensor, val_target_tensor)

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # ------- test_loader -------
    test_x_tensor = torch.from_numpy(test_x).type(torch.FloatTensor).to(DEVICE)  # (B, N, F, T)
    test_target_tensor = torch.from_numpy(test_target).type(torch.FloatTensor).to(DEVICE)  # (B, N, T)

    test_dataset = torch.utils.data.TensorDataset(test_x_tensor, test_target_tensor)

    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # print
    print('train:', train_x_tensor.size(), train_target_tensor.size())
    print('val:', val_x_tensor.size(), val_target_tensor.size())
    print('test:', test_x_tensor.size(), test_target_tensor.size())

    return train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, mean, std

"""# Set Hyperparameters"""

adj_filename = pd.read_csv('/kaggle/input/pems-dataset/data/PEMS08/PEMS08.csv', skiprows=0)
graph_signal_matrix_filename = '/kaggle/input/pems-dataset/data/PEMS08/PEMS08.npz'
num_of_vertices = 170
points_per_hour = 3
num_for_predict = 12
len_input = 12
dataset_name = 'PEMS08'
id_filename = None


ctx = 0
in_channels = 1
nb_block = 3
K = 3
nb_chev_filter = 64
nb_time_filter = 64
batch_size = 64

num_of_weeks = 0
num_of_days = 0
num_of_hours = 1
start_epoch = 0
epochs = 3
learning_rate = 0.001
model_name = 'astgcn_r'
loss_function = 'mse'
metric_method = 'unmask'
missing_value=0.0
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda:0')
print("CUDA:", USE_CUDA, DEVICE)
time_strides = num_of_hours

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda:0' if USE_CUDA else 'cpu')
print("CUDA available:", USE_CUDA, "Using device:", DEVICE)

train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = load_graphdata_channel1(
    graph_signal_matrix_filename, num_of_hours,
    num_of_days, num_of_weeks, DEVICE, batch_size)

"""# Degree centrality matrix"""

adj_filename = adj_filename.apply(pd.to_numeric, errors='coerce')

adj_filename = adj_filename.dropna()

A = np.array(adj_filename)

def calculate_degree_centrality(adjacency_matrix):
        num_nodes = len(adjacency_matrix)
        degree_centrality_matrix = np.zeros((num_nodes, num_nodes))

        for i in range(num_nodes):

            degree_centrality = np.sum(adjacency_matrix[i, :])


            degree_centrality_matrix[i, i] = degree_centrality

        return degree_centrality_matrix

degree_centrality_matrix = calculate_degree_centrality(A)

print(degree_centrality_matrix)

size = 170
d_matrix = [[0] * size for _ in range(size)]

for i in range(size):
    q = degree_centrality_matrix[i][i]
    for j in range(size):
        if i == j:
            d_matrix[i][i] = 1
        else:
            d_matrix[i][j] = degree_centrality_matrix[j][j] / q

type(d_matrix)

adj_mx = np.array(d_matrix)

type(adj_mx)

"""# Making the model"""

def scaled_Laplacian(W):
    assert W.shape[0] == W.shape[1]

    D = np.diag(np.sum(W, axis=1))

    L = D - W

    lambda_max = eigs(L, k=1, which='LR')[0].real

    return (2 * L) / lambda_max - np.identity(W.shape[0])


def cheb_polynomial(L_tilde, K):
    N = L_tilde.shape[0]

    cheb_polynomials = [np.identity(N), L_tilde.copy()]

    for i in range(2, K):
        cheb_polynomials.append(2 * L_tilde * cheb_polynomials[i - 1] - cheb_polynomials[i - 2])

    return cheb_polynomials

class Spatial_Attention_layer(nn.Module):

    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super(Spatial_Attention_layer, self).__init__()
        self.W1 = nn.Parameter(torch.FloatTensor(num_of_timesteps).to(DEVICE))
        self.W2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_timesteps).to(DEVICE))
        self.W3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.bs = nn.Parameter(torch.FloatTensor(1, num_of_vertices, num_of_vertices).to(DEVICE))
        self.Vs = nn.Parameter(torch.FloatTensor(num_of_vertices, num_of_vertices).to(DEVICE))


    def forward(self, x):


        lhs = torch.matmul(torch.matmul(x, self.W1), self.W2)  # (b,N,F,T)(T)->(b,N,F)(F,T)->(b,N,T)

        rhs = torch.matmul(self.W3, x).transpose(-1, -2)  # (F)(b,N,F,T)->(b,N,T)->(b,T,N)

        product = torch.matmul(lhs, rhs)  # (b,N,T)(b,T,N) -> (B, N, N)

        S = torch.matmul(self.Vs, torch.sigmoid(product + self.bs))  # (N,N)(B, N, N)->(B,N,N)

        S_normalized = F.softmax(S, dim=1)

        return S_normalized


class cheb_conv_withSAt(nn.Module):


    def __init__(self, K, cheb_polynomials, in_channels, out_channels):

        super(cheb_conv_withSAt, self).__init__()
        self.K = K
        self.cheb_polynomials = cheb_polynomials
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.DEVICE = cheb_polynomials[0].device
        self.Theta = nn.ParameterList([nn.Parameter(torch.FloatTensor(in_channels, out_channels).to(self.DEVICE)) for _ in range(K)])

    def forward(self, x, spatial_attention):

        batch_size, num_of_vertices, in_channels, num_of_timesteps = x.shape

        outputs = []

        for time_step in range(num_of_timesteps):

            graph_signal = x[:, :, :, time_step]
            output = torch.zeros(batch_size, num_of_vertices, self.out_channels).to(self.DEVICE)

            for k in range(self.K):

                T_k = self.cheb_polynomials[k]
                T_k_with_at = T_k.mul(spatial_attention)
                theta_k = self.Theta[k]

                rhs = T_k_with_at.permute(0, 2, 1).matmul(graph_signal)

                output = output + rhs.matmul(theta_k)

            outputs.append(output.unsqueeze(-1))

        return F.relu(torch.cat(outputs, dim=-1))


class Temporal_Attention_layer(nn.Module):
    def __init__(self, DEVICE, in_channels, num_of_vertices, num_of_timesteps):
        super(Temporal_Attention_layer, self).__init__()
        self.U1 = nn.Parameter(torch.FloatTensor(num_of_vertices).to(DEVICE))
        self.U2 = nn.Parameter(torch.FloatTensor(in_channels, num_of_vertices).to(DEVICE))
        self.U3 = nn.Parameter(torch.FloatTensor(in_channels).to(DEVICE))
        self.be = nn.Parameter(torch.FloatTensor(1, num_of_timesteps, num_of_timesteps).to(DEVICE))
        self.Ve = nn.Parameter(torch.FloatTensor(num_of_timesteps, num_of_timesteps).to(DEVICE))

    def forward(self, x):

        _, num_of_vertices, num_of_features, num_of_timesteps = x.shape

        lhs = torch.matmul(torch.matmul(x.permute(0, 3, 2, 1), self.U1), self.U2)


        rhs = torch.matmul(self.U3, x)

        product = torch.matmul(lhs, rhs)

        E = torch.matmul(self.Ve, torch.sigmoid(product + self.be))

        E_normalized = F.softmax(E, dim=1)

        return E_normalized


class cheb_conv(nn.Module):

    def __init__(self, K, cheb_polynomials, in_channels, out_channels):

        super(cheb_conv, self).__init__()
        self.K = K
        self.cheb_polynomials = cheb_polynomials
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.DEVICE = cheb_polynomials[0].device
        self.Theta = nn.ParameterList([nn.Parameter(torch.FloatTensor(in_channels, out_channels).to(self.DEVICE)) for _ in range(K)])

    def forward(self, x):

        batch_size, num_of_vertices, in_channels, num_of_timesteps = x.shape

        outputs = []

        for time_step in range(num_of_timesteps):

            graph_signal = x[:, :, :, time_step]

            output = torch.zeros(batch_size, num_of_vertices, self.out_channels).to(self.DEVICE)
            for k in range(self.K):

                T_k = self.cheb_polynomials[k]

                theta_k = self.Theta[k]

                rhs = graph_signal.permute(0, 2, 1).matmul(T_k).permute(0, 2, 1)

                output = output + rhs.matmul(theta_k)

            outputs.append(output.unsqueeze(-1))

        return F.relu(torch.cat(outputs, dim=-1))


class ASTGCN_block(nn.Module):

    def __init__(self, DEVICE, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, cheb_polynomials, num_of_vertices, num_of_timesteps):
        super(ASTGCN_block, self).__init__()
        self.TAt = Temporal_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.SAt = Spatial_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.cheb_conv_SAt = cheb_conv_withSAt(K, cheb_polynomials, in_channels, nb_chev_filter)
        self.time_conv = nn.Conv2d(nb_chev_filter, nb_time_filter, kernel_size=(1, 3), stride=(1, time_strides), padding=(0, 1))
        self.residual_conv = nn.Conv2d(in_channels, nb_time_filter, kernel_size=(1, 1), stride=(1, time_strides))
        self.ln = nn.LayerNorm(nb_time_filter)

    def forward(self, x):

        batch_size, num_of_vertices, num_of_features, num_of_timesteps = x.shape

      T
        temporal_At = self.TAt(x)

        x_TAt = torch.matmul(x.reshape(batch_size, -1, num_of_timesteps), temporal_At).reshape(batch_size, num_of_vertices, num_of_features, num_of_timesteps)


        spatial_At = self.SAt(x_TAt)

        spatial_gcn = self.cheb_conv_SAt(x, spatial_At)

        time_conv_output = self.time_conv(spatial_gcn.permute(0, 2, 1, 3))


        x_residual = self.residual_conv(x.permute(0, 2, 1, 3))

        x_residual = self.ln(F.relu(x_residual + time_conv_output).permute(0, 3, 2, 1)).permute(0, 2, 3, 1)


        return x_residual


class ASTGCN_submodule(nn.Module):

    def __init__(self, DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, cheb_polynomials, num_for_predict, len_input, num_of_vertices):

        super(ASTGCN_submodule, self).__init__()

        self.BlockList = nn.ModuleList([ASTGCN_block(DEVICE, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, cheb_polynomials, num_of_vertices, len_input)])

        self.BlockList.extend([ASTGCN_block(DEVICE, nb_time_filter, K, nb_chev_filter, nb_time_filter, 1, cheb_polynomials, num_of_vertices, len_input//time_strides) for _ in range(nb_block-1)])

        self.final_conv = nn.Conv2d(int(len_input/time_strides), num_for_predict, kernel_size=(1, nb_time_filter))

        self.DEVICE = DEVICE

        self.to(DEVICE)

    def forward(self, x):

        for block in self.BlockList:
            x = block(x)

        output = self.final_conv(x.permute(0, 3, 1, 2))[:, :, :, -1].permute(0, 2, 1)

        return output


def make_model(DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, adj_mx, num_for_predict, len_input, num_of_vertices):

    L_tilde = scaled_Laplacian(adj_mx)
    cheb_polynomials = [torch.from_numpy(i).type(torch.FloatTensor).to(DEVICE) for i in cheb_polynomial(L_tilde, K)]
    model = ASTGCN_submodule(DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, cheb_polynomials, num_for_predict, len_input, num_of_vertices)

    print(cheb_polynomials)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)

    return model

net = make_model(DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, adj_mx,  num_for_predict, len_input, num_of_vertices)
net1 = make_model(DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, adj_mx,  num_for_predict, len_input, num_of_vertices)

print('param list:')
print('CUDA\t', DEVICE)
print('in_channels\t', in_channels)
print('nb_block\t', nb_block)
print('nb_chev_filter\t', nb_chev_filter)
print('nb_time_filter\t', nb_time_filter)
print('time_strides\t', time_strides)
print('batch_size\t', batch_size)
print('graph_signal_matrix_filename\t', graph_signal_matrix_filename)
print('start_epoch\t', start_epoch)
print('epochs\t', epochs)

"""# Loss Functions"""

def masked_mae(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels != null_val)
    mask = mask.float()
    mask /= torch.mean((mask))
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds - labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)

masked_flag=0
criterion = nn.L1Loss().to(DEVICE)
criterion_masked = masked_mae

if loss_function=='masked_mse':
    criterion_masked = masked_mse
    masked_flag=1
elif loss_function=='masked_mae':
    criterion_masked = masked_mae
    masked_flag = 1
elif loss_function == 'mae':
    criterion = nn.L1Loss().to(DEVICE)
    masked_flag = 0
elif loss_function == 'rmse':
    criterion = nn.MSELoss().to(DEVICE)
    masked_flag= 0

optimizer = optim.Adam(net.parameters(), lr=learning_rate)

print(net)

print('Net\'s state_dict:')
total_param = 0
for param_tensor in net.state_dict():
    print(param_tensor, '\t', net.state_dict()[param_tensor].size())
    total_param += np.prod(net.state_dict()[param_tensor].size())
print('Net\'s total params:', total_param)

print('Optimizer\'s state_dict:')
for var_name in optimizer.state_dict():
    print(var_name, '\t', optimizer.state_dict()[var_name])

"""# Raw Training"""

def check_for_nans(tensor, name):
    """Check for NaNs in tensors and print an error if found."""
    if torch.isnan(tensor).any():
        print(f"NaN detected in {name}")

def clip_gradients(model, max_norm=1.0):
    """Apply gradient clipping to prevent exploding gradients."""
    for param in model.parameters():
        if param.grad is not None:
            param.grad.data = torch.clamp(param.grad.data, -max_norm, max_norm)

def masked_mae(preds, labels, null_val=np.nan):
    """Mean Absolute Error with masking."""
    mask = torch.where(torch.isnan(labels), torch.zeros_like(labels), torch.ones_like(labels))
    mask_mean = torch.mean(mask)
    mask_mean = torch.clamp(mask_mean, min=1e-6)
    mask /= mask_mean
    loss = torch.abs(preds - labels)
    loss = loss * mask
    return torch.mean(loss)

def compute_val_loss_mstgcn(net, val_loader, criterion, masked_flag, missing_value, sw, epoch, limit=None):
    """Compute validation loss and print key information."""
    net.eval()
    val_losses = []
    first_batch_loss = None
    last_batch_loss = None
    with torch.no_grad():
        for batch_index, batch_data in enumerate(val_loader):
            encoder_inputs, labels = batch_data
            check_for_nans(encoder_inputs, "encoder_inputs")
            check_for_nans(labels, "labels")
            outputs = net(encoder_inputs)
            check_for_nans(outputs, "outputs")
            if masked_flag:
                loss = criterion(outputs, labels, missing_value)
            else:
                loss = criterion(outputs, labels)
            if torch.isnan(loss).any():
                print(f"NaN detected in validation loss at batch {batch_index}")
                return float('nan')
            val_losses.append(loss.item())
            if batch_index == 0:
                first_batch_loss = loss.item()
            if (limit is not None) and batch_index >= limit:
                break
            if batch_index == len(val_loader) - 1:
                last_batch_loss = loss.item()

    validation_loss = sum(val_losses) / len(val_losses) if val_losses else float('nan')
    sw.add_scalar('validation_loss', validation_loss, epoch)

    if first_batch_loss is not None and last_batch_loss is not None:
        print(f'Validation batch 1 / {len(val_loader)}, loss: {first_batch_loss:.2f}')
        print(f'Validation batch {len(val_loader)} / {len(val_loader)}, loss: {last_batch_loss:.2f}')

    return validation_loss

def train_and_validate(net, train_loader, val_loader, optimizer, criterion, criterion_masked, masked_flag, missing_value, sw, epochs, start_epoch=0):
    """Train and validate the model."""
    global_step = 0
    best_epoch = 0
    best_val_loss = float('inf')
    start_time = time.time()

    for epoch in range(start_epoch, epochs):
        params_filename = os.path.join('./', f'epoch_{epoch}.params')

        try:
            val_loss = compute_val_loss_mstgcn(net, val_loader, criterion_masked if masked_flag else criterion, masked_flag, missing_value, sw, epoch)
        except Exception as e:
            print(f"Error during validation: {e}")
            continue

        if torch.isnan(torch.tensor(val_loss)).any():
            print(f"NaN detected in validation loss at epoch {epoch}")
            continue

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(net.state_dict(), params_filename)
            print(f'Saved parameters to file: {params_filename}')


        net.train()
        for batch_index, batch_data in enumerate(train_loader):
            encoder_inputs, labels = batch_data

            check_for_nans(encoder_inputs, "encoder_inputs")
            check_for_nans(labels, "labels")

            optimizer.zero_grad()
            outputs = net(encoder_inputs)

            check_for_nans(outputs, "outputs")

            if masked_flag:
                loss = criterion_masked(outputs, labels, missing_value)
            else:
                loss = criterion(outputs, labels)

            if torch.isnan(loss).any():
                print(f"NaN detected in training loss at epoch {epoch}, batch {batch_index}")
                continue

            loss.backward()
            clip_gradients(net)
            optimizer.step()
            training_loss = loss.item()
            global_step += 1
            sw.add_scalar('training_loss', training_loss, global_step)

            if global_step % 1000 == 0:
                print(f'Global step: {global_step}, training loss: {training_loss:.2f}, time: {time.time() - start_time:.2f}s')


optimizer = optim.Adam(net.parameters(), lr=1e-4)

sw = SummaryWriter(logdir='.', flush_secs=5)

train_and_validate(net, train_loader, val_loader, optimizer, criterion, criterion_masked, masked_flag, missing_value, sw, epochs, start_epoch)

global_step = 0
best_epoch = 0
best_val_loss = np.inf

start_time = time.time()

from tensorboardX import SummaryWriter
sw = SummaryWriter(logdir='.', flush_secs=5)

for epoch in range(start_epoch, epochs):
    params_filename = os.path.join('./', 'epoch_%s.params' % epoch)

    if masked_flag:
        val_loss = compute_val_loss_mstgcn(net, val_loader, criterion_masked, masked_flag,missing_value,sw, epoch)
    else:
        val_loss = compute_val_loss_mstgcn(net, val_loader, criterion, masked_flag, missing_value, sw, epoch)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        torch.save(net.state_dict(), params_filename)
        print('save parameters to file: %s' % params_filename)

    net.train()

    for batch_index, batch_data in enumerate(train_loader):
        encoder_inputs, labels = batch_data
        optimizer.zero_grad()
        outputs = net(encoder_inputs)
        if masked_flag:
            loss = criterion_masked(outputs, labels,missing_value)
        else :
            loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        training_loss = loss.item()
        global_step += 1
        sw.add_scalar('training_loss', training_loss, global_step)

        if global_step % 1000 == 0:
            print('global step: %s, training loss: %.2f, time: %.2fs' % (global_step, training_loss, time.time() - start_time))

#############temporal

class Temporal_ASTGCN_block(nn.Module):
    def __init__(self, DEVICE, in_channels, nb_chev_filter, nb_time_filter, time_strides, num_of_vertices, num_of_timesteps):
        super(Temporal_ASTGCN_block, self).__init__()
        self.TAt = Temporal_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.time_conv = nn.Conv2d(in_channels, nb_time_filter, kernel_size=(1, 3), stride=(1, time_strides), padding=(0, 1))
        self.residual_conv = nn.Conv2d(in_channels, nb_time_filter, kernel_size=(1, 1), stride=(1, time_strides))
        self.ln = nn.LayerNorm(nb_time_filter)

    def forward(self, x):
        batch_size, num_of_vertices, num_of_features, num_of_timesteps = x.shape


        temporal_At = self.TAt(x)
        x_TAt = torch.matmul(x.reshape(batch_size, -1, num_of_timesteps), temporal_At).reshape(batch_size, num_of_vertices, num_of_features, num_of_timesteps)


        time_conv_output = self.time_conv(x_TAt.permute(0, 2, 1, 3))


        x_residual = self.residual_conv(x.permute(0, 2, 1, 3))
        x_residual = self.ln(F.relu(x_residual + time_conv_output).permute(0, 3, 2, 1)).permute(0, 2, 3, 1)

        return x_residual

class Temporal_ASTGCN_submodule(nn.Module):
    def __init__(self, DEVICE, nb_block, in_channels, nb_chev_filter, nb_time_filter, time_strides, num_for_predict, len_input, num_of_vertices):
        super(Temporal_ASTGCN_submodule, self).__init__()

        self.BlockList = nn.ModuleList([Temporal_ASTGCN_block(DEVICE, in_channels, nb_chev_filter, nb_time_filter, time_strides, num_of_vertices, len_input)])

        self.BlockList.extend([Temporal_ASTGCN_block(DEVICE, nb_time_filter, nb_chev_filter, nb_time_filter, 1, num_of_vertices, len_input//time_strides) for _ in range(nb_block-1)])

        self.final_conv = nn.Conv2d(int(len_input/time_strides), num_for_predict, kernel_size=(1, nb_time_filter))

        self.DEVICE = DEVICE
        self.to(DEVICE)

    def forward(self, x):
        for block in self.BlockList:
            x = block(x)

        output = self.final_conv(x.permute(0, 3, 1, 2))[:, :, :, -1].permute(0, 2, 1)

        return output


def make_temporal_model(DEVICE, nb_block, in_channels, nb_chev_filter, nb_time_filter, time_strides, num_for_predict, len_input, num_of_vertices):

    model = Temporal_ASTGCN_submodule(DEVICE, nb_block, in_channels, nb_chev_filter, nb_time_filter, time_strides, num_for_predict, len_input, num_of_vertices)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)

    return model

###########spatial

class Spatial_ASTGCN_block(nn.Module):
    def __init__(self, DEVICE, in_channels, K, nb_chev_filter, cheb_polynomials, num_of_vertices, num_of_timesteps):
        super(Spatial_ASTGCN_block, self).__init__()
        self.SAt = Spatial_Attention_layer(DEVICE, in_channels, num_of_vertices, num_of_timesteps)
        self.cheb_conv_SAt = cheb_conv_withSAt(K, cheb_polynomials, in_channels, nb_chev_filter)
        self.ln = nn.LayerNorm(nb_chev_filter)

    def forward(self, x):
        batch_size, num_of_vertices, num_of_features, num_of_timesteps = x.shape

        spatial_At = self.SAt(x)

        spatial_gcn = self.cheb_conv_SAt(x, spatial_At)

        spatial_gcn = spatial_gcn.permute(0, 1, 3, 2)
        spatial_gcn = self.ln(F.relu(spatial_gcn))
        spatial_gcn = spatial_gcn.permute(0, 1, 3, 2)

        return spatial_gcn

class Spatial_ASTGCN_submodule(nn.Module):
    def __init__(self, DEVICE, nb_block, in_channels, K, nb_chev_filter, cheb_polynomials, num_for_predict, len_input, num_of_vertices):
        super(Spatial_ASTGCN_submodule, self).__init__()

        self.BlockList = nn.ModuleList([Spatial_ASTGCN_block(DEVICE, in_channels, K, nb_chev_filter, cheb_polynomials, num_of_vertices, len_input)])


        self.BlockList.extend([Spatial_ASTGCN_block(DEVICE, nb_chev_filter, K, nb_chev_filter, cheb_polynomials, num_of_vertices, len_input) for _ in range(nb_block-1)])


        self.final_conv = nn.Conv2d(nb_chev_filter, num_for_predict, kernel_size=(1, 1))

        self.DEVICE = DEVICE
        self.to(DEVICE)

    def forward(self, x):
        for block in self.BlockList:
            x = block(x)

        x = x.permute(0, 2, 1, 3)


        output = self.final_conv(x)[:, :, :, -1]

        output = output.permute(0, 2, 1)

        return output



def make_spatial_model(DEVICE, nb_block, in_channels, K, nb_chev_filter, adj_mx, num_for_predict, len_input, num_of_vertices):

    L_tilde = scaled_Laplacian(adj_mx)
    cheb_polynomials = [torch.from_numpy(i).type(torch.FloatTensor).to(DEVICE) for i in cheb_polynomial(L_tilde, K)]

    model = Spatial_ASTGCN_submodule(DEVICE, nb_block, in_channels, K, nb_chev_filter, cheb_polynomials, num_for_predict, len_input, num_of_vertices)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)

    return model

net2 = make_spatial_model(DEVICE, nb_block, in_channels, K, nb_chev_filter, adj_mx,  num_for_predict, len_input, num_of_vertices)

learning_rate = 0.001
optimizer = optim.Adam(net2.parameters(), lr=learning_rate, weight_decay=1e-4)

scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.7)

for epoch in range(start_epoch, epochs):
    params_filename = os.path.join('./', 'epoch_%s.params' % epoch)


    net2.eval()
    with torch.no_grad():
        try:
            val_loss = compute_val_loss_mstgcn(net2, val_loader, criterion_masked if masked_flag else criterion, masked_flag, missing_value, sw, epoch)
        except Exception as e:
            print(f"Error during validation: {e}")
            continue

    if torch.isnan(torch.tensor(val_loss)).any():
        print(f"NaN detected in validation loss at epoch {epoch}")
        continue

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        torch.save(net2.state_dict(), params_filename)
        print('save parameters to file: %s' % params_filename)


    net2.train()
    for batch_index, batch_data in enumerate(train_loader):
        encoder_inputs, labels = batch_data

        check_for_nans(encoder_inputs, "encoder_inputs")
        check_for_nans(labels, "labels")

        optimizer.zero_grad()
        outputs = net2(encoder_inputs)

        check_for_nans(outputs, "outputs")

        if masked_flag:
            loss = criterion_masked(outputs, labels, missing_value)
        else:
            loss = criterion(outputs, labels)

        if torch.isnan(loss).any():
            print(f"NaN detected in loss at epoch {epoch}, batch {batch_index}")
            continue

        loss.backward()


        for name, param in net2.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    print(f"NaN or Inf detected in gradients of {name}")

        optimizer.step()
        training_loss = loss.item()
        global_step += 1
        sw.add_scalar('training_loss', training_loss, global_step)

        if global_step % 1000 == 0:
            print('global step: %s, training loss: %.2f, time: %.2fs' % (global_step, training_loss, time.time() - start_time))

net3 = make_temporal_model(DEVICE, nb_block, in_channels, nb_chev_filter, nb_time_filter, time_strides, num_for_predict, len_input, num_of_vertices)

learning_rate = 0.001
optimizer = optim.Adam(net3.parameters(), lr=learning_rate, weight_decay=1e-4)

scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.7)

# train model
for epoch in range(start_epoch, epochs):
    params_filename = os.path.join('./', 'epoch_%s.params' % epoch)

    # Validation
    net3.eval()
    with torch.no_grad():
        try:
            val_loss = compute_val_loss_mstgcn(net3, val_loader, criterion_masked if masked_flag else criterion, masked_flag, missing_value, sw, epoch)
        except Exception as e:
            print(f"Error during validation: {e}")
            continue

    if torch.isnan(torch.tensor(val_loss)).any():
        print(f"NaN detected in validation loss at epoch {epoch}")
        continue

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        torch.save(net3.state_dict(), params_filename)
        print('save parameters to file: %s' % params_filename)

    net3.train()
    for batch_index, batch_data in enumerate(train_loader):
        encoder_inputs, labels = batch_data

        check_for_nans(encoder_inputs, "encoder_inputs")
        check_for_nans(labels, "labels")

        optimizer.zero_grad()
        outputs = net3(encoder_inputs)

        check_for_nans(outputs, "outputs")

        if masked_flag:
            loss = criterion_masked(outputs, labels, missing_value)
        else:
            loss = criterion(outputs, labels)

        if torch.isnan(loss).any():
            print(f"NaN detected in loss at epoch {epoch}, batch {batch_index}")
            continue

        loss.backward()

        for name, param in net3.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    print(f"NaN or Inf detected in gradients of {name}")

        optimizer.step()
        training_loss = loss.item()
        global_step += 1
        sw.add_scalar('training_loss', training_loss, global_step)

        if global_step % 1000 == 0:
            print('global step: %s, training loss: %.2f, time: %.2fs' % (global_step, training_loss, time.time() - start_time))

"""# STARK"""

# train model
for epoch in range(start_epoch, epochs):
    params_filename = os.path.join('./', 'epoch_%s.params' % epoch)

    if masked_flag:
        val_loss = compute_val_loss_mstgcn(net3, val_loader, criterion_masked, masked_flag,missing_value,sw, epoch)
    else:
        val_loss = compute_val_loss_mstgcn(net3, val_loader, criterion, masked_flag, missing_value, sw, epoch)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        torch.save(net.state_dict(), params_filename)
        print('save parameters to file: %s' % params_filename)

    net.train()

    for batch_index, batch_data in enumerate(train_loader):
        encoder_inputs, labels = batch_data
        optimizer.zero_grad()
        outputs = net3(encoder_inputs)
        if masked_flag:
            loss = criterion_masked(outputs, labels,missing_value)
        else :
            loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        training_loss = loss.item()
        global_step += 1
        sw.add_scalar('training_loss', training_loss, global_step)

        if global_step % 1000 == 0:
            print('global step: %s, training loss: %.2f, time: %.2fs' % (global_step, training_loss, time.time() - start_time))

spatial_net = net2
temporal_net = net3
student_net = net1
optimizer = optim.Adam(student_net.parameters(), lr=learning_rate)

criterion = nn.MSELoss()
criterion_distill = nn.L1Loss()


for epoch in range(start_epoch, epochs):
    params_filename = os.path.join('./', 'epoch_%s.params' % epoch)


    student_net.eval()
    with torch.no_grad():
        val_loss = compute_val_loss_mstgcn(
            student_net, val_loader, criterion_masked if masked_flag else criterion,
            masked_flag, missing_value, sw, epoch
        )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        torch.save(student_net.state_dict(), params_filename)
        print('Saved parameters to file: %s' % params_filename)

    student_net.train()
    spatial_net.eval()
    temporal_net.eval()

    for batch_index, batch_data in enumerate(train_loader):
        encoder_inputs, labels = batch_data

        optimizer.zero_grad()

        student_outputs = student_net(encoder_inputs)

        spatial_outputs = spatial_net(encoder_inputs).detach()
        temporal_outputs = temporal_net(encoder_inputs).detach()

        distillation_loss = criterion_distill(student_outputs, spatial_outputs) + \
                            criterion_distill(student_outputs, temporal_outputs)

        if masked_flag:
            classification_loss = criterion_masked(student_outputs, lab
[ ]
els, missing_value)
        else:
            classification_loss = criterion(student_outputs, labels)
        total_loss = distillation_loss + classification_loss

        total_loss.backward()

        optimizer.step()

        training_loss = total_loss.item()
        global_step += 1
        sw.add_scalar('training_loss', training_loss, global_step)

        if global_step % 1000 == 0:
            print('Global step: %s, training loss: %.2f, time: %.2fs' % (global_step, training_loss, time() - start_time))

print('best epoch:', best_epoch)

params_path = './'

"""# Testing and Validation"""

def re_normalization(x, mean, std):
    x = x * std + mean
    return x

def masked_mape_np(y_true, y_pred, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(y_pred, y_true).astype('float32'),
                      y_true))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape)

def predict_and_save_results_mstgcn(net, data_loader, data_target_tensor, global_step, metric_method,_mean, _std, params_path, type):

    net.train(False)

    with torch.no_grad():

        data_target_tensor = data_target_tensor.cpu().numpy()

        loader_length = len(data_loader)

        prediction = []

        input = []

        for batch_index, batch_data in enumerate(data_loader):

            encoder_inputs, labels = batch_data

            input.append(encoder_inputs[:, :, 0:1].cpu().numpy())

            outputs = net(encoder_inputs)

            prediction.append(outputs.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print('predicting data set batch %s / %s' % (batch_index + 1, loader_length))

        input = np.concatenate(input, 0)

        input = re_normalization(input, _mean, _std)

        prediction = np.concatenate(prediction, 0)

        print('input:', input.shape)
        print('prediction:', prediction.shape)
        print('data_target_tensor:', data_target_tensor.shape)
        output_filename = os.path.join(params_path, 'output_epoch_%s_%s' % (global_step, type))
        np.savez(output_filename, input=input, prediction=prediction, data_target_tensor=data_target_tensor)
        excel_list = []
        prediction_length = prediction.shape[2]

        for i in range(prediction_length):
            assert data_target_tensor.shape[0] == prediction.shape[0]
            print('current epoch: %s, predict %s points' % (global_step, i))
            if metric_method == 'mask':
                mae = masked_mae_test(data_target_tensor[:, :, i], prediction[:, :, i],0.0)
                rmse = masked_rmse_test(data_target_tensor[:, :, i], prediction[:, :, i],0.0)
                mape = masked_mape_np(data_target_tensor[:, :, i], prediction[:, :, i], 0)
            else :
                mae = mean_absolute_error(data_target_tensor[:, :, i], prediction[:, :, i])
                rmse = mean_squared_error(data_target_tensor[:, :, i], prediction[:, :, i]) ** 0.5
                mape = masked_mape_np(data_target_tensor[:, :, i], prediction[:, :, i], 0)
            print('MAE: %.2f' % (mae))
            print('RMSE: %.2f' % (rmse))
            print('MAPE: %.2f' % (mape))
            excel_list.extend([mae, rmse, mape])

        if metric_method == 'mask':
            mae = masked_mae_test(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0.0)
            rmse = masked_rmse_test(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0.0)
            mape = masked_mape_np(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0)
        else :
            mae = mean_absolute_error(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1))
            rmse = mean_squared_error(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1)) ** 0.5
            mape = masked_mape_np(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0)
        print('all MAE: %.2f' % (mae))
        print('all RMSE: %.2f' % (rmse))
        print('all MAPE: %.2f' % (mape))
        excel_list.extend([mae, rmse, mape])
        print(excel_list)

def predict_main(global_step, data_loader, data_target_tensor,metric_method, _mean, _std, type):

    params_filename = os.path.join('./', 'epoch_%s.params' % global_step)
    print('load weight from:', params_filename)

    net.load_state_dict(torch.load(params_filename))

    predict_and_save_results_mstgcn(net1, data_loader, data_target_tensor, global_step, metric_method,_mean, _std, params_path, type)
