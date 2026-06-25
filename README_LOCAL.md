# DT-GAT Local Integration Notes

This fork can run against an exporter-created project dataset directory without
using the original `datasets/<dataset>/processed_data` path.

Expected input layout:

```text
<exported_dataset_dir>/processed_data/train.txt
<exported_dataset_dir>/processed_data/test.txt
<exported_dataset_dir>/processed_data/all_train_seq.txt
```

Manual Windows smoke command:

```powershell
python main.py --data_dir <exported_dataset_dir> --n_node <item_count> --epoch 1 --batchSize 100 --topk 50 --prediction_output_path <output_predictions_json> --seed 0 --gpu_id 0
```

CPU smoke variant:

```powershell
python main.py --data_dir <exported_dataset_dir> --n_node <item_count> --epoch 1 --batchSize 100 --topk 50 --prediction_output_path <output_predictions_json> --seed 0 --cuda false
```

The prediction JSON contains `topk`, `requested_topk`, `n_node`,
`num_examples`, and `rankings`. Ranking item IDs are one-based; score column
`0` is exported as item ID `1`.
