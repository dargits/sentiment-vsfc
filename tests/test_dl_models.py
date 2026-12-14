"""Kiểm thử trên CPU cho BiLSTM, PhoBERT (cấu trúc/tensor/collator) và ghi/đọc log.json."""
from pathlib import Path

import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from src.models_bilstm import (
    PAD_ID,
    UNK_ID,
    BiLSTMClassifier,
    BiLSTMDataset,
    Vocab,
    collate_bilstm_batch,
    compute_class_weights,
    load_bilstm_checkpoint,
    save_bilstm_checkpoint,
)
from src.models_phobert import make_phobert_collator
from src.utils import read_json, set_seed, write_log


def test_vocab_build_and_encode_no_leakage():
    train_texts = ["giảng_viên dạy hay", "giảng_viên nhiệt_tình", "phòng_học nóng"]
    vocab = Vocab.build(train_texts, min_freq=2)
    assert vocab.stoi["<pad>"] == PAD_ID
    assert vocab.stoi["<unk>"] == UNK_ID
    assert "giảng_viên" in vocab.stoi
    # Từ tần suất 1 hoặc chưa thấy trong train phải thành <unk>
    ids = vocab.encode("giảng_viên từ_mới_test", max_len=10)
    assert ids[0] == vocab.stoi["giảng_viên"]
    assert ids[1] == UNK_ID
    # Câu rỗng vẫn trả về 1 token <unk> để không lỗi pack_padded_sequence
    assert vocab.encode("", max_len=10) == [UNK_ID]


def test_bilstm_forward_shape_and_checkpoint_roundtrip(tmp_path: Path):
    set_seed(42)
    texts = ["giảng_viên hay", "phòng_học nóng quá trời", "ổn"]
    labels = [2, 0, 1]
    vocab = Vocab.build(texts, min_freq=1)
    ds = BiLSTMDataset(texts, labels, vocab, max_len=16)
    input_ids, lengths, batch_y = collate_bilstm_batch([ds[0], ds[1], ds[2]])
    assert input_ids.shape == (3, 4)  # padding động theo câu dài nhất (4 token)
    assert lengths.tolist() == [2, 4, 1]
    assert batch_y.tolist() == labels

    model = BiLSTMClassifier(
        vocab_size=len(vocab), num_classes=3, embed_dim=16, hidden_dim=12, num_layers=1, dropout=0.1
    )
    model.eval()
    logits = model(input_ids, lengths)
    assert logits.shape == (3, 3)

    ckpt_path = save_bilstm_checkpoint(
        tmp_path / "bilstm.pt",
        model,
        vocab,
        {"num_classes": 3, "embed_dim": 16, "hidden_dim": 12, "num_layers": 1, "dropout": 0.1},
    )
    loaded_model, loaded_vocab, _ = load_bilstm_checkpoint(ckpt_path, device="cpu")
    assert len(loaded_vocab) == len(vocab)
    assert torch.allclose(loaded_model(input_ids, lengths), logits)


def test_compute_class_weights_inversely_proportional():
    weights = compute_class_weights([0, 0, 0, 1], num_classes=2, device=torch.device("cpu"))
    assert weights[1] > weights[0]
    assert torch.isclose(weights[1] / weights[0], torch.tensor(3.0))


def test_phobert_collator_dynamic_padding_and_tiny_roberta_forward():
    collator = make_phobert_collator(pad_token_id=1)
    batch = [
        {"input_ids": [0, 10, 20, 2], "attention_mask": [1, 1, 1, 1], "labels": 2},
        {"input_ids": [0, 15, 2], "attention_mask": [1, 1, 1], "labels": 0},
    ]
    out = collator(batch)
    assert out["input_ids"].shape == (2, 4)
    assert out["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
    assert out["input_ids"][1, 3].item() == 1  # pad_token_id

    # Kiểm tra chiều logits bằng cấu hình Roberta nhỏ trên CPU (không cần tải mạng)
    tiny_cfg = RobertaConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=32, num_labels=4,
    )
    model = RobertaForSequenceClassification(tiny_cfg)
    logits = model(input_ids=out["input_ids"], attention_mask=out["attention_mask"]).logits
    assert logits.shape == (2, 4)


def test_write_and_read_log_json(tmp_path: Path):
    log_path = write_log(
        tmp_path,
        seed=42,
        hparams={"lr": 2e-5, "epochs": 4},
        metrics={"val_macro_f1": 0.78},
        train_time_s=12.34,
    )
    loaded = read_json(log_path)
    assert loaded["seed"] == 42
    assert loaded["hparams"]["lr"] == 2e-5
    assert loaded["metrics"]["val_macro_f1"] == 0.78
    assert loaded["train_time_s"] == 12.34
    assert "python" in loaded["versions"]
