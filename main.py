# main.py
import argparse
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from model import *
from train import *
from Util import *


script_dir = os.path.dirname(os.path.realpath(__file__))
os.chdir(script_dir)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("boolean value expected")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='diginetica', help='dataset name: diginetica/Retailrocket/Yoochoose64')
    parser.add_argument('--epoch', type=int, default=30, help='number of epochs to train for')
    parser.add_argument('--batchSize', type=int, default=100, help='input batch size')
    parser.add_argument('--seq_len', type=int, default=100, help='sequence length for GRU input')

    parser.add_argument('--embSize', type=int, default=100, help='embedding size of item & session')
    parser.add_argument('--time_dims', type=int, default=100, help='embedding size of time')

    parser.add_argument('--l2', type=float, default=1e-4, help='l2 penalty')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--lr_dc', type=float, default=0.1, help='learning rate decay rate')
    parser.add_argument('--lr_dc_step', type=int, default=10, help='the number of steps after which the learning rate decay')
    parser.add_argument('--layer', type=float, default=1, help='the number of layer used')
    parser.add_argument('--beta', type=float, default=0.005, help='ssl task maginitude')
    parser.add_argument('--filter', type=bool, default=False, help='filter incidence matrix')
    parser.add_argument('--cuda', type=str2bool, nargs='?', const=True, default=True, help='use GPU for acceleration')
    parser.add_argument('--gpu', type=int, default=0, help='legacy GPU device index')
    parser.add_argument('--intent_num', type=int, default=4, help='number of intents')

    parser.add_argument('--random_seed', type=int, default=0, help='random seed')
    parser.add_argument('--seed', type=int, default=None, help='project-facing random seed; overrides --random_seed')
    parser.add_argument('--dropout', type=float, default=0, help='dropout')

    parser.add_argument('--data_dir', default=None, help='dataset root containing processed_data/*.txt')
    parser.add_argument('--n_node', type=int, default=None, help='number of real one-based item IDs')
    parser.add_argument('--gpu_id', default=None, help='project-facing physical GPU id')
    parser.add_argument('--topk', type=int, default=50, help='prediction export ranking length')
    parser.add_argument('--prediction_output_path', default=None, help='top-k prediction JSON path')
    parser.add_argument('--metrics_output_path', default=None, help='optional aggregate metrics JSON path')
    parser.add_argument('--resolved_config_output_path', default=None, help='optional resolved runtime config JSON path')
    parser.add_argument('--per_epoch_prediction_dir', default=None, help='optional per-epoch top-k prediction JSON directory')
    return parser


def resolve_seed(args):
    return int(args.seed if args.seed is not None else args.random_seed)


def configure_device(args):
    gpu_id = str(args.gpu_id if args.gpu_id is not None else args.gpu)
    cuda_enabled = bool(args.cuda) and torch.cuda.is_available()
    if bool(args.cuda) and not torch.cuda.is_available():
        print("CUDA requested but unavailable; running on CPU.")
    if cuda_enabled:
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
        torch.cuda.set_device(0)
    set_cuda_enabled(cuda_enabled)
    return cuda_enabled, gpu_id


def original_n_items(dataset):
    if dataset == 'diginetica':
        return 43098
    if dataset == 'Retailrocket':
        return 50020
    if dataset == 'Nowplaying':
        return 60418
    if dataset == 'Yoochoose64':
        return 37485
    if dataset == 'Yoochoose' or dataset == 'Yoochoose4':
        return 37485
    raise ValueError(
        "Unknown dataset %r. Provide --data_dir and --n_node for project data." % dataset
    )


def load_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def data_paths(args):
    if args.data_dir is not None:
        root = Path(args.data_dir)
        processed = root / "processed_data"
        return {
            "train": processed / "train.txt",
            "test": processed / "test.txt",
            "all_train_seq": processed / "all_train_seq.txt",
        }
    return {
        "train": Path("datasets") / args.dataset / "processed_data" / "train.txt",
        "test": Path("datasets") / args.dataset / "processed_data" / "test.txt",
        "all_train_seq": Path("datasets") / args.dataset / "processed_data" / "all_train_seq.txt",
    }


def load_data(args, n_items):
    paths = data_paths(args)
    for label, path in paths.items():
        if not path.exists():
            raise FileNotFoundError("DT-GAT %s data file not found: %s" % (label, path))
    train_seqs = load_pickle(paths["train"])
    test_seqs = load_pickle(paths["test"])
    all_train = load_pickle(paths["all_train_seq"])
    validate_project_data(train_seqs, test_seqs, all_train, n_items)
    return train_seqs, test_seqs, all_train, paths


def validate_project_data(train_seqs, test_seqs, all_train, n_node):
    validate_split_payload(train_seqs, "train", n_node)
    validate_split_payload(test_seqs, "test", n_node)
    if not isinstance(all_train, list) or not all_train:
        raise ValueError("DT-GAT all_train_seq.txt must be a non-empty list.")
    max_all_train_len = 0
    for row_index, session in enumerate(all_train):
        if not isinstance(session, list) or not session:
            raise ValueError("DT-GAT all_train_seq[%d] must be a non-empty list." % row_index)
        for item in session:
            validate_item_id(item, n_node, "all_train_seq[%d]" % row_index)
        max_all_train_len = max(max_all_train_len, len(session))
    max_prefix_len = max(
        max((len(prefix) for prefix in train_seqs[0]), default=0),
        max((len(prefix) for prefix in test_seqs[0]), default=0),
    )
    if max_all_train_len < max_prefix_len:
        raise ValueError(
            "DT-GAT all_train_seq max length %d is shorter than max prefix length %d."
            % (max_all_train_len, max_prefix_len)
        )


def validate_split_payload(payload, split, n_node):
    if not isinstance(payload, (list, tuple)) or len(payload) != 4:
        raise ValueError("DT-GAT %s.txt must contain [prefixes, intervals, labels, session_stamps]." % split)
    prefixes, intervals, labels, session_stamps = payload
    if not all(isinstance(value, list) for value in (prefixes, intervals, labels, session_stamps)):
        raise ValueError("DT-GAT %s payload entries must all be lists." % split)
    lengths = {len(prefixes), len(intervals), len(labels), len(session_stamps)}
    if len(lengths) != 1:
        raise ValueError("DT-GAT %s top-level lists must have equal length." % split)
    if not prefixes:
        raise ValueError("DT-GAT %s split must not be empty." % split)
    for row_index, (prefix, interval_row, label) in enumerate(zip(prefixes, intervals, labels)):
        if not isinstance(prefix, list) or not prefix:
            raise ValueError("DT-GAT %s prefix[%d] must be a non-empty list." % (split, row_index))
        if not isinstance(interval_row, list):
            raise ValueError("DT-GAT %s interval[%d] must be a list." % (split, row_index))
        if len(interval_row) != len(prefix):
            raise ValueError(
                "DT-GAT %s interval[%d] length %d does not match prefix length %d."
                % (split, row_index, len(interval_row), len(prefix))
            )
        for item in prefix:
            validate_item_id(item, n_node, "%s prefix[%d]" % (split, row_index))
        validate_item_id(label, n_node, "%s label[%d]" % (split, row_index))


def validate_item_id(value, n_node, field):
    if type(value) is not int:
        raise TypeError("DT-GAT %s item id must be an integer." % field)
    if value < 1 or value > n_node:
        raise ValueError(
            "DT-GAT %s item id %d is outside valid range 1..%d; 0 is padding only."
            % (field, value, n_node)
        )


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def export_prediction_json(path, model, data, args, n_items, effective_topk, epoch=None):
    rankings, scores = export_topk_predictions(model, data, effective_topk)
    prediction_payload = {
        "topk": int(effective_topk),
        "requested_topk": int(args.topk),
        "n_node": int(n_items),
        "num_examples": len(rankings),
        "rankings": rankings,
    }
    if epoch is not None:
        prediction_payload["epoch"] = int(epoch)
    write_json(path, prediction_payload)
    return prediction_payload


def write_resolved_config(args, n_items, effective_topk, seed, gpu_id, cuda_enabled):
    if args.resolved_config_output_path is None:
        return
    write_json(
        args.resolved_config_output_path,
        {
            "data_dir": args.data_dir,
            "n_node": n_items,
            "topk": int(args.topk),
            "effective_topk": int(effective_topk),
            "seed": args.seed,
            "random_seed": args.random_seed,
            "effective_seed": seed,
            "cuda": bool(args.cuda),
            "cuda_enabled": bool(cuda_enabled),
            "gpu_id": gpu_id,
            "epoch": int(args.epoch),
            "batchSize": int(args.batchSize),
            "embSize": int(args.embSize),
            "intent_num": int(args.intent_num),
            "dataset": args.dataset,
            "prediction_output_path": args.prediction_output_path,
            "per_epoch_prediction_dir": args.per_epoch_prediction_dir,
        },
    )


def write_metrics(path, metrics, total_loss, total_ssl_loss):
    if path is None:
        return
    payload = {
        "metrics": {key: float(value) for key, value in metrics.items()},
        "total_loss": float(total_loss.detach().cpu().item() if hasattr(total_loss, "detach") else total_loss),
        "total_ssl_loss": float(total_ssl_loss.detach().cpu().item() if hasattr(total_ssl_loss, "detach") else total_ssl_loss),
    }
    write_json(path, payload)


def main():
    parser = build_parser()
    args = parser.parse_args()
    print(args)

    if args.data_dir is not None and args.n_node is None:
        raise ValueError("--n_node is required when --data_dir is provided.")
    if args.data_dir is not None and args.prediction_output_path is None:
        raise ValueError("--prediction_output_path is required when --data_dir is provided.")
    if args.topk <= 0:
        raise ValueError("--topk must be positive.")

    seed = resolve_seed(args)
    cuda_enabled, gpu_id = configure_device(args)
    setup_seed(seed)

    n_items = int(args.n_node) if args.n_node is not None else original_n_items(args.dataset)
    effective_topk = min(int(args.topk), n_items)
    train_seqs, test_seqs, all_train, paths = load_data(args, n_items)

    n_sess = len(train_seqs[1]) + len(test_seqs[1])
    print(len(train_seqs[0]))
    print(len(test_seqs[0]))
    print("DT-GAT data paths:", {key: str(path) for key, path in paths.items()})

    train_data = Data(train_seqs, "train", all_train, args, shuffle=True, n_node=n_items)
    metric_test_data = Data(test_seqs, "test", all_train, args, shuffle=True, n_node=n_items)
    export_test_data = Data(test_seqs, "test", all_train, args, shuffle=False, n_node=n_items)
    per_epoch_prediction_dir = None
    if args.per_epoch_prediction_dir is not None:
        per_epoch_prediction_dir = Path(args.per_epoch_prediction_dir)
        per_epoch_prediction_dir.mkdir(parents=True, exist_ok=True)
    model = trans_to_cuda(EnHSG(n_items, n_sess, args))
    start = time.time()
    top_K = [5, 10, 20]
    best_results = {}
    for K in top_K:
        best_results['epoch%d' % K] = [0, 0]
        best_results['metric%d' % K] = [0, 0]

    last_metrics = None
    last_total_loss = 0.0
    last_total_ssl_loss = 0.0
    for epoch in range(args.epoch):
        print('-------------------------------------------------------')
        print('epoch: ', epoch)

        metrics, total_loss, total_ssl_loss = train_test(model, train_data, metric_test_data)
        for K in top_K:
            metrics['hit%d' % K] = np.mean(metrics['hit%d' % K]) * 100
            metrics['mrr%d' % K] = np.mean(metrics['mrr%d' % K]) * 100
            if best_results['metric%d' % K][0] < metrics['hit%d' % K]:
                best_results['metric%d' % K][0] = metrics['hit%d' % K]
                best_results['epoch%d' % K][0] = epoch
            if best_results['metric%d' % K][1] < metrics['mrr%d' % K]:
                best_results['metric%d' % K][1] = metrics['mrr%d' % K]
                best_results['epoch%d' % K][1] = epoch
        print(metrics)
        last_metrics = metrics
        last_total_loss = total_loss
        last_total_ssl_loss = total_ssl_loss

        for K in top_K:
            print('train_s:\t%.4f\tlossHit@%d: %.4f\tMRR%d: %.4f\tEpoch: %d,  %d' %
                  (total_loss, K, best_results['metric%d' % K][0], K, best_results['metric%d' % K][1],
                   best_results['epoch%d' % K][0], best_results['epoch%d' % K][1]))

        if per_epoch_prediction_dir is not None:
            epoch_number = epoch + 1
            epoch_path = per_epoch_prediction_dir / ("epoch_%03d.json" % epoch_number)
            export_prediction_json(
                epoch_path,
                model,
                export_test_data,
                args,
                n_items,
                effective_topk,
                epoch=epoch_number,
            )
            print("wrote DT-GAT per-epoch predictions:", epoch_path)

    if args.prediction_output_path is not None:
        export_prediction_json(
            args.prediction_output_path,
            model,
            export_test_data,
            args,
            n_items,
            effective_topk,
        )
        print("wrote DT-GAT predictions:", args.prediction_output_path)

    if last_metrics is not None:
        write_metrics(args.metrics_output_path, last_metrics, last_total_loss, last_total_ssl_loss)
    write_resolved_config(args, n_items, effective_topk, seed, gpu_id, cuda_enabled)
    print("total_time_seconds:", time.time() - start)


if __name__ == '__main__':
    main()
