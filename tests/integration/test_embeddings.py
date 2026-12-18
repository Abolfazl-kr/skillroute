from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from skillroute.embeddings import EncoderUnavailable, LocalE5


def test_masked_pooling_and_batching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "<pad>": 1, "a": 2}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "model_int8.onnx").touch()
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name=name)
        for name in ("input_ids", "attention_mask", "token_type_ids")
    ]
    hidden = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [100.0, 100.0]]])
    session.run.return_value = [hidden]
    factory = Mock(return_value=session)
    monkeypatch.setattr("skillroute.embeddings._session", factory)
    model = LocalE5(tmp_path)
    assert model.encode(["a a", "a"]) == [[2.0, 3.0], [5.0, 6.0]]
    feed = session.run.call_args.args[1]
    assert feed["input_ids"].tolist() == [[2, 2], [2, 1]]
    assert feed["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert not feed["token_type_ids"].any()
    session.run.return_value = [np.ones((1, 512, 2))]
    model.encode(["a " * 900])
    assert session.run.call_args.args[1]["input_ids"].shape == (1, 512)
    factory.assert_called_once()
    session.run.side_effect = RuntimeError
    with pytest.raises(EncoderUnavailable, match="inference"):
        model.encode(["a"])


def test_corrupt_tokenizer(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model_int8.onnx").touch()
    with pytest.raises(EncoderUnavailable, match="Cannot load"):
        LocalE5(tmp_path)
