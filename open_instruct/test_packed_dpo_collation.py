import torch

from open_instruct import padding_free_collator


def test_concatenated_dpo_padding_stays_outside_real_documents():
    collator = padding_free_collator.TensorDataCollatorWithFlatteningDPO(max_seq_length=5)
    batch = collator(
        [
            {
                "index": 0,
                "chosen_input_ids": torch.tensor([11, 12]),
                "chosen_labels": torch.tensor([-100, 12]),
                "rejected_input_ids": torch.tensor([21, 22, 23]),
                "rejected_labels": torch.tensor([-100, 22, 23]),
            }
        ]
    )

    packed, num_pairs = padding_free_collator.concatenated_inputs(batch)

    assert num_pairs == 1
    assert packed["concatenated_cu_seq_lens_k"].tolist() == [0, 2, 5]
    assert packed["concatenated_cu_seq_lens_q"].tolist() == [0, 2, 5]
    assert packed["concatenated_max_length_k"] == packed["concatenated_max_length_q"] == 3
    assert packed["concatenated_input_ids"].tolist() == [[11, 12, 21, 22, 23, 0, 0, 0, 0, 0]]
    assert packed["concatenated_labels"].tolist() == [[-100, 12, -100, 22, 23, -100, -100, -100, -100, -100]]
    assert packed["concatenated_position_ids"].tolist() == [[0, 1, 0, 1, 2, 0, 0, 0, 0, 0]]
    assert packed["concatenated_seq_idx"].tolist() == [[0, 0, 1, 1, 1, -1, -1, -1, -1, -1]]
