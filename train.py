# train.py
import datetime,torch
import numpy as np
from Util import *
import heapq
from numba import jit
from tqdm import tqdm

@jit
def find_k_largest(K, candidates):
    n_candidates = []
    for iid, score in enumerate(candidates[:K]):
        n_candidates.append((score, iid))
    heapq.heapify(n_candidates)
    for iid, score in enumerate(candidates[K:]):
        if score > n_candidates[0][0]:
            heapq.heapreplace(n_candidates, (score, iid + K))
    n_candidates.sort(key=lambda d: d[0], reverse=True)
    ids = [item[1] for item in n_candidates]
    # k_largest_scores = [item[0] for item in n_candidates]
    return ids#, k_largest_scores

def _float_tensor(value):
    return trans_to_cuda(torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=torch.float32))

def _long_tensor(value):
    return trans_to_cuda(torch.as_tensor(np.asarray(value, dtype=np.int64), dtype=torch.long))

def train_batch(model, i, data):
    full_items, unique_items, alias_inputs, session_len, interval_full, A_item, A_interval, interval_unique, mask, tar, session_stamp = data.get_slice(i)
    full_items = np.asarray(full_items, dtype=np.int64)
    session_len = np.asarray(session_len, dtype=np.int64)
    session_stamp = np.asarray(session_stamp, dtype=np.float32)
    overlap_type, matrix = data.get_overlap(full_items, session_len, session_stamp)
    matrix = _float_tensor(matrix)
    overlap_type = _float_tensor(overlap_type)

    session_len = _float_tensor(session_len)
    interval_full = _float_tensor(interval_full)
    A_item = _float_tensor(A_item)
    A_interval = _float_tensor(A_interval)
    interval_unique = _float_tensor(interval_unique)
    
    # print("Before CUDA:", torch.Tensor(sessions).shape)
    full_items = _long_tensor(full_items) # [batch, max_seq]
    unique_items = _long_tensor(unique_items)
    alias_inputs = _long_tensor(alias_inputs)
    session_stamp = _float_tensor(session_stamp)
    mask = _long_tensor(mask)
    
    ssl_loss, scores = model(full_items, unique_items, alias_inputs, interval_full, session_len, overlap_type,matrix,
                             mask, A_item, A_interval, interval_unique, session_stamp)
    return ssl_loss, tar, scores 

def train_test(model, train_data, test_data):
    model.scheduler.step()
    print('start training: ', datetime.datetime.now())
    model.train()
    total_loss = 0.0
    total_ssl_loss = 0.0
    slices = train_data.generate_batch(model.batch_size)
    for index, i in tqdm(enumerate(slices),total=len(slices)):
        model.optimizer.zero_grad()
        ssl_loss, targets, scores  = train_batch(model, i, train_data)
        targets = trans_to_cuda(torch.Tensor(targets).long())
        loss = model.loss_function(scores, targets - 1)
        loss = loss + ssl_loss
        loss.backward()
        model.optimizer.step()
        total_ssl_loss += float(ssl_loss.detach().cpu().item())
        total_loss += float(loss.detach().cpu().item())
        if index % int(len(slices) / 5 + 1) == 0:
            print('[%d/%d] Loss: %.4f' % (index, len(slices), loss.item()))
    print('\tLoss:\t%.3f' % total_loss)
    top_K = [5, 10, 20]
    metrics = {}
    for K in top_K:
        metrics['hit%d' % K] = []
        metrics['mrr%d' % K] = []
    print('start predicting: ', datetime.datetime.now())

    
    model.eval()

    slices = test_data.generate_batch(model.batch_size)
    with torch.no_grad():
        for i in slices:
            ssl_loss, targets, scores = train_batch(model, i, test_data)
            scores = trans_to_cpu(scores).detach().numpy()
            index = []
            for idd in range(model.batch_size):
                index.append(find_k_largest(20, scores[idd]))
            index = np.array(index)
            # targets = trans_to_cpu(targets).detach().numpy()
            for K in top_K:
                for prediction, target in zip(index[:, :K], targets):
                    metrics['hit%d' %K].append(np.isin(target-1, prediction))
                    if len(np.where(prediction == target - 1)[0]) == 0:
                        metrics['mrr%d' %K].append(0)
                    else:
                        metrics['mrr%d' %K].append(1 / (np.where(prediction == target - 1)[0][0]+1))
    return metrics, total_loss, total_ssl_loss

def export_topk_predictions(model, data, topk):
    if topk <= 0:
        raise ValueError("topk must be positive.")
    model.eval()
    rankings = []
    scores_out = []
    batch_size = model.batch_size
    with torch.no_grad():
        for start in range(0, data.length, batch_size):
            real_indices = np.arange(start, min(start + batch_size, data.length))
            if len(real_indices) == 0:
                continue
            if len(real_indices) < batch_size:
                pad_count = batch_size - len(real_indices)
                padded_indices = np.concatenate(
                    [real_indices, np.repeat(real_indices[-1], pad_count)]
                )
            else:
                padded_indices = real_indices
            _, _, scores = train_batch(model, padded_indices, data)
            scores = trans_to_cpu(scores).detach()
            values, indices = torch.topk(scores, k=topk, dim=1)
            values = values[: len(real_indices)].cpu().numpy().tolist()
            indices = indices[: len(real_indices)].cpu().numpy().tolist()
            rankings.extend([[int(index) + 1 for index in row] for row in indices])
            scores_out.extend([[float(value) for value in row] for row in values])
    if len(rankings) != data.length:
        raise RuntimeError(
            "Prediction export row count mismatch: %d vs %d."
            % (len(rankings), data.length)
        )
    return rankings, scores_out
